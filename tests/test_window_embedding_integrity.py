"""Token boundaries and embedding cache invalidation preserve inference inputs."""

import copy
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from tokenizers import Tokenizer as Backend
from tokenizers import decoders, models, normalizers

from laya_coreml.agent import Agent
from laya_coreml.common import _state_token_ids, state_room
from laya_coreml.shortlist import cached_embed_fn
from laya_coreml.tokenizer import Tokenizer

MAX_LEN = 128


@pytest.fixture
def scan_agent(tmp_path):
    """Host-only agent whose tokenizer does not round-trip a decoded window.

    The normalizer prepends "x" to every encoded text, so re-encoding a decoded window that was
    cut from the middle of a document yields one token more than the window held.
    """
    vocab = {
        token: i
        for i, token in enumerate(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "x", "a", "b", " ", "🙂"]
        )
    }
    backend = Backend(models.BPE(vocab, [], unk_token="[UNK]"))
    backend.normalizer = normalizers.Prepend("x")
    backend.decoder = decoders.Fuse()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "cls_token": "[CLS]",
                "sep_token": "[SEP]",
                "mask_token": "[MASK]",
                "pad_token": "[PAD]",
            }
        )
    )
    agent = Agent.__new__(Agent)
    agent.cfg = {"max_len": MAX_LEN, "head_max_len": 32}
    agent.tok = Tokenizer(tmp_path)
    agent.shape = {"max_length": MAX_LEN}
    agent.temperature_raw = [1.0, 1.0, 1.0]
    agent._init_host()
    agent._forward = lambda batch: (
        np.zeros((len(batch["input_ids"]), 2)),
        np.full((len(batch["input_ids"]), 2), 0.5),
    )
    agent._decode_answers = lambda logits, act, items, ids, internal, row, **kw: {
        qid: {"type": "noul", "noul": 0.9, "confidence": 0.9, "answer_confidence": 0.9}
        for qid in ids
    }
    return agent


@pytest.mark.parametrize("stride_fraction", [1, 2])
def test_scan_preserves_original_tokens_and_attribution(scan_agent, stride_fraction):
    agent = scan_agent
    questions = {"q": {"type": "noul", "instructions": "a"}}
    room = state_room(agent.tok, agent._to_internal(questions["q"]), MAX_LEN, 32)
    step = room // stride_fraction
    text = "a🙂b " * 90
    source = _state_token_ids(agent.tok, text)
    seen = []
    head_length = MAX_LEN - room - 1
    forward = agent._forward

    def capture(batch):
        for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
            seen.append(ids[head_length : int(mask.sum()) - 1].tolist())
        return forward(batch)

    agent._forward = capture
    result = agent.predict_long(text, questions, window=room, stride=step)
    starts = []
    start = 0
    while True:
        starts.append(start)
        if start + room >= len(source):
            break
        start += step
    assert seen == [source[start : start + room] for start in starts]
    assert result["usage"]["state_tokens_dropped"] == 0
    evidence = result["answers"]["q"]["window"]
    i = evidence["index"]
    assert evidence["token_start"] == starts[i]
    assert evidence["token_end"] == min(starts[i] + room, len(source))


@pytest.mark.parametrize("transform", ["copy", "str", "json", "pickle", "changed"])
def test_scan_hooks_copy_or_replace_window_text(scan_agent, transform):
    seen = []
    convert = {
        "copy": copy.deepcopy,
        "str": str,
        "json": lambda s: json.loads(json.dumps(s)),
        "pickle": lambda s: pickle.loads(pickle.dumps(s)),
        "changed": lambda s: str(s) + "a",
    }[transform]

    def start(ctx):
        original = list(ctx.states)
        ctx.states = [convert(s) for s in original]
        for old, new in zip(original, ctx.states):
            seen.append(_state_token_ids(scan_agent.tok, new))
            if transform != "copy":
                assert seen[-1] == scan_agent.tok(str(new))["input_ids"]
            else:
                assert seen[-1] == list(old.token_ids)

    result = scan_agent.predict_long(
        "a🙂b " * 90,
        {"q": {"type": "noul", "instructions": "a"}},
        window=40,
        stride=40,
        on_predict_start=start,
    )
    assert seen
    assert ("window" not in result["answers"]["q"]) == (transform == "changed")


@pytest.mark.parametrize("new_dimension", [2, 3])
def test_clearing_cache_rejects_old_inflight_writes(new_dimension):
    entered, release = Event(), Event()
    state = {"version": 1}

    def embed(texts):
        version = state["version"]
        if version == 1:
            entered.set()
            assert release.wait(5)
        width = 2 if version == 1 else new_dimension
        return [[float(version)] * width for _ in texts]

    cached = cached_embed_fn(embed)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(cached, ["option"])
        try:
            assert entered.wait(5)
            state["version"] = 2
            cached.cache_clear()
            assert cached(["option"]).tolist() == [[2.0] * new_dimension]
        finally:
            release.set()
        assert pending.result(5).tolist() == [[1.0, 1.0]]
    assert cached(["option"]).tolist() == [[2.0] * new_dimension]
    assert cached.cache_info()["size"] == 1

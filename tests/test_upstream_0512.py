"""v0.5.10 to v0.5.12 boundary regressions that run without native Core ML or model weights.

Upstream 0.5.11 caps `warmup` rows at `max_len`, reads checkpoint configs and calibration files
with `utf-8-sig`, omits structured answers that carry no usable value, decodes RFC 6901 escapes in
local `$ref`s, passes `lang`/`sort_by_length` to an agent only when its signature takes them
instead of retrying on a `TypeError`'s text, reports vega's repo for an explicit `model="vega"`,
counts `--image`/`--audio`/`--video` as answering modes in the routing CLI, and adds `lang` and
`min_confidence` to `LayaDecision`. The upstream `cli`, `router`, `router_vega`, `structured`,
`langchain`, `evals` and `hooks_api` suites run unchanged through
`tests/test_official_contract.py`; these checks pin the same host behavior in the portable suite.
"""

import json

import pytest

from laya_coreml.router import Router
from laya_coreml.runtime import RuntimeMixin
from laya_coreml.structured import SchemaError, answers_to_json, questions_from_json_schema


def _warmup_shapes(max_len, shapes):
    agent = RuntimeMixin.__new__(RuntimeMixin)
    agent.cfg = {"max_len": max_len}
    agent.tok = type("Tokenizer", (), {"cls_token_id": 1})()
    seen = []

    def record(batch):
        ids = batch["input_ids"]
        assert batch["attention_mask"].shape == ids.shape
        seen.append(
            (
                ids.shape[0],
                ids.shape[1],
                int(batch["marker_pos"].max()),
                batch["marker_mask"].shape[1],
            )
        )

    agent._forward = record
    assert agent.warmup(shapes) >= 0.0
    return seen


def test_warmup_never_submits_a_row_wider_than_max_len():
    assert _warmup_shapes(64, [(1, 64, 64)]) == [(1, 64, 62, 62)]
    for max_len in (8, 64, 512):
        for shape in [(1, 1, 1), (2, 4, 400), (1, 10_000, 3), (3, 64, 62), (1, 7, max_len + 10)]:
            rows, tokens, markers, mask = _warmup_shapes(max_len, [shape])[0]
            assert rows == shape[0]
            assert tokens <= max_len
            assert markers < tokens
            assert mask >= 1


def test_warmup_default_shapes_are_unchanged():
    assert _warmup_shapes(512, None) == [(1, 64, 3, 3), (4, 128, 5, 5)]
    assert _warmup_shapes(64, None) == [(1, 64, 3, 3), (4, 64, 5, 5)]


def test_bom_prefixed_calibration_loads(tmp_path):
    from laya_coreml.agent import Agent
    from tests.test_official_contract import make_agent

    agent = make_agent(Agent)
    path = tmp_path / "calibration.json"
    payload = {"version": 1, "temperature": [1.5, 1.5, 1.5]}
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))
    agent.load_calibration(str(path))
    assert agent.temperature == [1.5, 1.5, 1.5]


def test_bom_prefixed_checkpoint_config_is_read():
    import inspect

    from laya_coreml import agent, ane

    for module in (agent, ane):
        assert '"rl_agent_config.json").read_text(encoding="utf-8-sig")' in inspect.getsource(
            module
        )


SCORE = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}}}
FLAG = {"type": "object", "properties": {"ok": {"type": "boolean"}}}


def test_answers_without_a_value_are_omitted():
    assert answers_to_json({"ok": {"type": "noul"}}, FLAG) == {}
    assert answers_to_json({"ok": {"type": "noul", "noul": 0.9}}, FLAG) == {"ok": True}
    assert answers_to_json({"n": {"type": "score"}}, SCORE) == {}
    assert answers_to_json({"n": {"type": "score", "score": 99}}, SCORE) == {}
    assert answers_to_json({"n": {"type": "score", "score": 1}}, SCORE) == {"n": 2}


def test_ref_pointer_tokens_are_unescaped():
    schema = {
        "type": "object",
        "$defs": {"a/b~c": {"enum": ["x", "y"]}},
        "properties": {"v": {"$ref": "#/$defs/a~1b~0c"}},
    }
    assert set(questions_from_json_schema(schema)["v"]["criteria"]) == {"x", "y"}


def test_boolean_enum_duplicate_labels_are_checked_first():
    with pytest.raises(SchemaError, match="duplicate"):
        questions_from_json_schema(
            {"type": "object", "properties": {"x": {"enum": [True, False, True]}}}
        )


def test_union_of_non_schemas_is_unsupported_by_path():
    with pytest.raises(SchemaError, match="x"):
        questions_from_json_schema({"type": "object", "properties": {"x": {"anyOf": [1, 2]}}})


class _NoLang:
    def __init__(self, fail_inner=False):
        self.calls = []
        self.fail_inner = fail_inner

    def system_one(self, state, questions, max_len=None, head_max_len=None):
        self.calls.append("one")
        if self.fail_inner:
            raise TypeError("_inner() got an unexpected keyword argument 'lang'")
        return {"answers": {}, "usage": {}}

    def predict_batch(self, states, questions, batch_size=None):
        self.calls.append("batch")
        if self.fail_inner:
            raise TypeError("_inner() got an unexpected keyword argument 'lang'")
        return [{"answers": {}, "usage": {}} for _ in states]


QUESTION = {"q": {"type": "noul", "instructions": "Yes?"}}


def test_lang_is_passed_only_when_the_signature_takes_it():
    agent = _NoLang()
    router = Router()
    router.attach("english", agent)
    router.predict("hello there", QUESTION, model="english", lang="en")
    request = {"state": "hello there", "questions": QUESTION, "model": "english", "lang": "en"}
    router.predict_batch([request], sort_by_length=True)
    assert agent.calls == ["one", "batch"]


def test_an_inner_type_error_is_not_retried():
    agent = _NoLang(fail_inner=True)
    router = Router()
    router.attach("english", agent)
    with pytest.raises(TypeError, match="_inner"):
        router.predict("hello there", QUESTION, model="english", lang="en")
    with pytest.raises(TypeError, match="_inner"):
        router.predict_batch(
            [{"state": "hello there", "questions": QUESTION, "model": "english", "lang": "en"}]
        )
    assert agent.calls == ["one", "batch"]


def test_explicit_vega_model_reports_the_reader_repo():
    router = Router(vega="acme/reader")
    assert router.route("hi", QUESTION, model="vega")["repo"] == "acme/reader"
    assert router.route("hi", QUESTION, task="vega")["repo"] == "acme/reader"
    assert router.route("hi", QUESTION, model="english")["repo"] == "convaiinnovations/laya"


@pytest.mark.parametrize("flag", ["--image", "--audio", "--video"])
def test_cli_media_counts_as_answering(flag, capsys):
    from laya_coreml.router_cli import main

    assert main(["--explain", flag, "x.bin", "hello"]) == 2
    assert "--explain is for routing only" in capsys.readouterr().err

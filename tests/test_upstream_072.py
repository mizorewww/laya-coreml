"""v0.7.1 to v0.7.2 boundary regressions that run without native Core ML or model weights.

Upstream 0.7.2 records temperature-fitting logits in the caller's option order when a question
carries `option_order` (#1812). Upstream pins that in `test_calibrate.py`, which is not run whole
here because it mixes host assertions with PyTorch fitting; its new assertions are repeated on
the Core ML `records_from_labeled` with the same stand-in agent.

The email, evals and router_batch suites, which cover 0.7.2's forwarded-message cleaning, label
warnings, distinct evaluation tags, choice-key fingerprints and batch key types, run unchanged
through `tests/test_official_contract.py`.
"""

import numpy as np

from laya_coreml.calibrate import records_from_labeled
from laya_coreml.common import QTYPES
from laya_coreml.runtime import RuntimeMixin


class _RecAgent:
    """Upstream's stand-in encoder: real question checks and a fake forward."""

    temperature = [9.0, 9.0, 9.0]
    temperature_by_options = {"choice:2": 9.0}
    tok = type("Tok", (), {"pad_token_id": 0})()

    def _check_question(self, qid, qdef):
        RuntimeMixin._check_question(qid, qdef)

    def _to_internal(self, qdef):
        return RuntimeMixin._to_internal(qdef)

    def _encode_state(self, state, ids, internal):
        items = []
        for qid in ids:
            q = internal[qid]
            k = 2 if q["t"] == "noul" else len(q["crit"])
            items.append({"ids": [4, 5, 6], "markers": list(range(k)), "qtype": QTYPES[q["t"]]})
        return items


class _SlotAgent(_RecAgent):
    """Slot `s` always scores `s`, so a record shows which option each slot was read as."""

    def _forward(self, batch):
        n, kmax = batch["marker_pos"].shape
        logits = np.tile(np.arange(kmax, dtype=np.float32), (n, 1))
        return logits, np.zeros((n, 2), dtype=np.float32)


def test_temperature_records_follow_option_order():
    questions = {
        "c": {
            "type": "choice",
            "instructions": "pick",
            "criteria": ["a", "b", "c"],
            "option_order": [2, 0, 1],
        },
        "s": {
            "type": "score",
            "instructions": "rate",
            "criteria": ["lo", "mid", "hi"],
            "option_order": [1, 2, 0],
        },
        "n": {"type": "noul", "instructions": "yes?", "option_order": [1, 0]},
    }
    targets = {"c": [0.0, 1.0, 0.0], "s": [1.0, 0.0, 0.0], "n": [1.0, 0.0]}
    ordered = records_from_labeled(_SlotAgent(), [("hello", questions, targets)])

    assert ordered[0][1].tolist() == [1.0, 2.0, 0.0]
    assert ordered[1][1].tolist() == [2.0, 0.0, 1.0]
    assert ordered[2][1].tolist() == [1.0, 0.0]
    assert [r[2].tolist() for r in ordered] == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0]]


def test_temperature_records_without_option_order_are_unchanged():
    questions = {"c": {"type": "choice", "instructions": "pick", "criteria": ["a", "b", "c"]}}
    records = records_from_labeled(_SlotAgent(), [("hello", questions, {"c": [1.0, 0.0, 0.0]})])
    assert records[0][1].tolist() == [0.0, 1.0, 2.0]

"""v0.5.12 to v0.5.13 boundary regressions that run without native Core ML or model weights.

Upstream 0.5.13 refuses `--batch` combined with `--image`, `--audio` or `--video` in the routing
CLI, which used to drop the media flags silently, and lets `OptionStabilityHook` read a single
answer dict in `ctx.results`, the shape `VegaAgent.predict` hands its end hooks. The upstream `cli`
suite runs unchanged through `tests/test_official_contract.py`; these checks pin the same host
behavior in the portable suite. Its `laya.policy`, `laya.vega` and `verify/` changes are vegaml
and tooling modules that are not shipped.
"""

import io
from contextlib import redirect_stderr, redirect_stdout

import pytest

from laya_coreml import router_cli
from laya_coreml.hooks import OptionStabilityHook, PredictContext


class _BatchRouter:
    def __init__(self):
        self.calls = []

    def predict_batch(self, requests, batch_size=None, **extra):
        self.calls.append(("predict_batch", requests))
        return [{"answers": {}, "usage": {}} for _ in requests]

    def route_batch(self, requests):
        self.calls.append(("route_batch", requests))
        return []

    def route(self, state, **kwargs):
        raise AssertionError("route() called")

    def predict(self, state, questions, **kwargs):
        raise AssertionError("predict() called")


@pytest.mark.parametrize("flag", ["--image", "--audio", "--video"])
@pytest.mark.parametrize("extra", [[], ["--min-confidence", "0.5"], ["--predict"]])
def test_batch_with_media_is_refused(tmp_path, monkeypatch, flag, extra):
    path = tmp_path / "requests.txt"
    path.write_text("first ticket\nsecond ticket\n", encoding="utf-8")
    stub = _BatchRouter()
    monkeypatch.setattr(router_cli, "make_router", lambda args: stub)
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = router_cli.main(["--batch", str(path), flag, "sample.bin"] + extra)
    assert code == 2
    assert "--batch" in err.getvalue() and flag in err.getvalue()
    assert stub.calls == []


def test_option_stability_hook_reads_a_single_answer():
    hook = OptionStabilityHook(accept=0.85, escalate=0.60, n_shuffles=0, relabel=False)
    questions = {
        "dept": {"type": "choice", "instructions": "x", "criteria": ["billing", "technical"]}
    }
    ctx = PredictContext(states=["s"], questions=dict(questions))
    hook.on_predict_start(ctx)
    answers = {}
    for qid, q in ctx.questions.items():
        probs = {label: 0.9 if label == "billing" else 0.1 for label in q["criteria"]}
        answers[qid] = {"type": "choice", "choice": "billing", "probabilities": probs}
    ctx.results = {"answers": answers, "usage": {"input_tokens": 3, "output_tokens": 0}}
    hook.on_predict_end(ctx)
    assert list(ctx.results["answers"]) == ["dept"], "probe answers must not reach the caller"
    reliability = ctx.results["answers"]["dept"]["reliability"]
    assert reliability["n_variants"] == 2
    assert reliability["distinct_choices"] == ["billing"]

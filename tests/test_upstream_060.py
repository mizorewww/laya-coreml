"""v0.5.13 to v0.6.0 boundary regressions that run without native Core ML or model weights.

Upstream 0.6.0 makes the English encoder the default of `laya.Agent()` / `laya.load()` again,
ships `laya.fitted` (heads fitted on vega's default reader, the index that says what each one
asks, and the matching that routes a question to one), and lets `laya.Router` send a call to its
vega lane when it asks a question of a workflow whose shipped heads beat the encoder
(`fitted.sends_to_vega`). `vega_default` / `LAYA_VEGA_DEFAULT` sends all text to vega or keeps it
all on the encoders, and `preload` and the MCP server build what that routing will use.

The `router_vega` suite runs unchanged through `tests/test_official_contract.py`. Upstream's
`test_fitted.py` imports `laya.vega` and needs vegaml, so its host assertions (the catalogue, the
matching and the Router decisions on an attached agent) are pinned here. The heads themselves are
read by vegaml's engine, which this distribution does not ship.
"""

import ast
import copy
import json
import warnings
from pathlib import Path

import pytest

import laya_coreml
from laya_coreml import fitted as lf
from laya_coreml.agent import wants_vega
from laya_coreml.router import VEGA_MODEL, Router

UPSTREAM = Path(__file__).resolve().parents[1] / ".upstream"
NAMES = lf.names()
IDX = lf._index()
SENT = ("ai-ops-triage", "model-routing", "tool-calling")
PLAIN = {"q": {"type": "noul", "instructions": "Is this about money?"}}
ENCODERS = ("english", "multilingual")


def _a_policy_with(kind):
    for name in NAMES:
        p = IDX["policies"][name]
        for qid, q in p["questions"].items():
            if q["type"] == kind and qid in p["heads"]:
                return name, qid
    raise AssertionError("no shipped %s question" % kind)


class _Attached:
    """An already built vega agent on the default reader: `fitted_routes` as `VegaAgent` says it."""

    model_id = "attached"

    def __init__(self, routes=None):
        self.vega = type("E", (), {"heads": {}})()
        self._routes = routes

    def predict(self, *a, **k):
        raise AssertionError("not reached")

    def fitted_routes(self, questions):
        if self._routes is None:
            return lf.match(questions)
        return {q: hit for q, hit in self._routes.items() if q in questions}


# ----------------------------------------------------------------------------- the module
def test_fitted_is_upstreams_module_and_data_unchanged():
    if not (UPSTREAM / "laya" / "fitted").is_dir():
        pytest.skip("checkout pinned upstream into .upstream")
    ours = Path(lf.__file__).parent
    theirs = UPSTREAM / "laya" / "fitted"
    files = sorted(p.relative_to(theirs) for p in theirs.rglob("*") if p.is_file())
    assert files and "__pycache__" not in {f.parts[0] for f in files}
    for rel in files:
        if rel.suffix == ".py":
            # ruff-formatted like every ported module; the code itself is upstream's
            tree = [
                ast.dump(ast.parse((d / rel).read_text(encoding="utf-8"))) for d in (ours, theirs)
            ]
            assert tree[0] == tree[1], rel
        else:
            assert (ours / rel).read_bytes() == (theirs / rel).read_bytes(), rel


def test_fitted_is_a_lazy_module_attribute():
    assert laya_coreml.fitted is lf
    assert "fitted" in dir(laya_coreml)


def test_every_shipped_policy_has_its_sheet_heads_and_numbers():
    assert len(NAMES) == 13
    for name in NAMES:
        p = IDX["policies"][name]
        qs = lf.questions(name)
        assert qs and set(p["heads"]) <= set(qs), name
        assert all(q["type"] in ("noul", "choice", "score") for q in qs.values())
        d = lf.describe(name)
        assert d["reader"] == IDX["reader"] and d["measured"]
        assert isinstance(d["router_sends_to_vega"], bool)
        z = lf._arrays(name)
        for qid, h in p["heads"].items():
            A, a0 = z["%s::A" % qid], z["%s::a0" % qid]
            assert A.shape == (6144, len(h["labels"])) and a0.shape == (len(h["labels"]),)


def test_questions_returns_a_copy_and_unknown_names_say_what_ships():
    qs = lf.questions(NAMES[0])
    qid = next(iter(qs))
    qs[qid]["instructions"] = "changed"
    assert lf.questions(NAMES[0])[qid]["instructions"] != "changed"
    with pytest.raises(KeyError, match="no fitted policy named 'nope'"):
        lf.questions("nope")


def test_match_is_by_content_not_by_id_case_spacing_or_option_order():
    name, qid = _a_policy_with("choice")
    q = lf.questions(name)[qid]
    renamed = copy.deepcopy(q)
    renamed["instructions"] = "  " + q["instructions"].upper().replace(" ", "   ") + " "
    renamed["criteria"] = dict(reversed(list(q["criteria"].items())))
    assert lf.match({"mine": renamed}) == {"mine": {"policy": name, "question": qid}}
    worded = dict(q, instructions=q["instructions"] + " Answer carefully.")
    assert lf.match({"a": worded}) == {}


def test_a_built_head_needs_vegaml():
    name, qid = _a_policy_with("choice")
    labels = list(lf.questions(name)[qid]["criteria"])
    fq = lf.FittedQuestion(name, qid, list(reversed(labels)))
    assert fq.A.shape[1] == len(labels)
    with pytest.raises(ImportError, match="vegaml"):
        fq.head()


def test_the_router_flag_is_the_ten_point_rule():
    for name in NAMES:
        v = lf.describe(name)["versus_encoder"]
        want = v["vega_correct"] - v["encoder_correct"] >= 0.10 * v["answers"]
        assert lf.sends_to_vega(name) == want, name
    assert tuple(n for n in NAMES if lf.sends_to_vega(n)) == SENT


# ----------------------------------------------------------------------------- the Router
def test_an_attached_agent_sends_the_three_workflows_to_vega(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    r = Router(vega=_Attached())
    assert r.route("Where is my refund?", PLAIN).model in ENCODERS
    for name in NAMES:
        d = r.route("Where is my refund?", lf.questions(name))
        if name in SENT:
            assert d.model == VEGA_MODEL and "fitted heads" in d.reason, name
        else:
            assert d.model in ENCODERS, name
    mixed = dict(lf.questions("email-triage"), tool=lf.questions("tool-calling")["tool"])
    assert r.route("Where is my refund?", mixed).model == VEGA_MODEL
    assert r.route("x", lf.questions("tool-calling"), model="english").model == "english"


def test_an_attached_agent_answers_for_itself(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    sent = _Attached({"tool": {"policy": "tool-calling", "question": "tool"}})
    kept = _Attached({"bucket": {"policy": "email-triage", "question": "bucket"}})
    assert Router(vega=sent).route("x", {"tool": {}}).model == VEGA_MODEL
    assert Router(vega=kept).route("x", {"bucket": {}}).model in ENCODERS

    class Broken(_Attached):
        def fitted_routes(self, questions):
            raise RuntimeError("cannot say")

    assert Router(vega=Broken()).route("x", lf.questions("tool-calling")).model in ENCODERS


def test_a_reader_name_lane_routes_no_shipped_workflow(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    r = Router(vega="4b")
    assert r.route("Where is my refund?", lf.questions("tool-calling")).model in ENCODERS
    # without a lane the shipped heads route nothing
    assert Router().route("x", lf.questions("tool-calling")).model in ENCODERS


def test_vega_default_false_keeps_the_workflows_on_the_encoders_and_true_sends_all(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    off = Router(vega=_Attached(), vega_default=False)
    assert off.route("Where is my refund?", lf.questions("tool-calling")).model in ENCODERS
    on = Router(vega=_Attached(), vega_default=True)
    assert on.route("Where is my refund?", PLAIN).model == VEGA_MODEL
    assert on.route("Where is my refund?", lf.questions("email-triage")).model == VEGA_MODEL


def test_the_router_batch_sends_a_request_where_it_would_go_alone(monkeypatch):
    monkeypatch.delenv("LAYA_VEGA_DEFAULT", raising=False)
    tc, et = lf.questions("tool-calling"), lf.questions("email-triage")
    state = "Please refund the duplicate charge on invoice 4411 today."
    reqs = [
        {"state": state, "questions": tc},
        {"state": state, "questions": PLAIN},
        {"state": state, "questions": et},
        {"state": state, "questions": tc, "model": "english"},
    ]
    r = Router(vega=_Attached())
    batched = [d["model"] for d in r.route_batch(reqs)]
    alone = [r.route(q["state"], q["questions"], model=q.get("model")).model for q in reqs]
    assert batched == alone
    assert batched[0] == VEGA_MODEL and VEGA_MODEL not in batched[1:] and batched[3] == "english"
    off = Router(vega=_Attached(), vega_default=False)
    assert VEGA_MODEL not in [d["model"] for d in off.route_batch(reqs)]
    on = Router(vega=_Attached(), vega_default=True)
    assert [d["model"] for d in on.route_batch(reqs)] == [VEGA_MODEL] * 3 + ["english"]


def test_a_server_router_has_no_lane_so_vega_default_changes_nothing(monkeypatch):
    monkeypatch.setenv("LAYA_VEGA_DEFAULT", "1")
    r = Router()
    assert r.vega_default is True and not r.vega_enabled
    assert r.route("Where is my refund?", lf.questions("tool-calling")).model in ENCODERS
    built = []
    r.load = built.append
    r.preload()
    assert sorted(built) == ["english", "multilingual", "typed-decisions"]


# ----------------------------------------------------------------------------- the default
def test_only_an_explicit_vegaml_asks_for_vega_and_nothing_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wants_vega((), {}) is False
        assert wants_vega((), {"device": "cpu", "hooks": []}) is False
    assert wants_vega((), {"vegaml": True}) is True
    assert wants_vega((), {"vegaml": "4b"}) is True
    assert wants_vega((), {"vegaml": None}) is False
    assert wants_vega((), {"vegaml": False}) is False
    assert wants_vega((), {"backend": "onnx"}) is False
    with pytest.raises(ValueError, match="official laya"):
        laya_coreml.Agent(vegaml=True)


def test_index_is_the_shipped_json():
    path = Path(lf.__file__).parent / "data" / "index.json"
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "laya-fitted/1"

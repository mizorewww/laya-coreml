"""v0.6.0 to v0.7.1 boundary regressions that run without native Core ML or model weights.

Upstream 0.7.x names `temperature_by_options` keys that no question can ask for (#1622), lets a
restyled choice label (letter case, spacing) find its shipped `laya.fitted` head, keeps an
attached vega agent's fitted routes after it is evicted, and retires an in-flight build when its
registration is replaced. The router, router_vega, structured, hooks, option_stability, evals,
agno, tools and mcp_remote suites run unchanged through `tests/test_official_contract.py`.

Upstream pins the bucket warning and the label matching in `test_audit_regressions.py` and
`test_calibration_persistence.py`, which build PyTorch checkpoints or import `laya.vega`; their
host assertions are repeated here on the Core ML loader's own temperature reader.
"""

import copy
import warnings
from types import SimpleNamespace

import pytest

from laya_coreml import common
from laya_coreml import fitted as lf
from laya_coreml.calibrate import apply_calibration_payload


def _runtime_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn()
    return value, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def test_a_temperature_bucket_no_question_can_ask_for_is_reported():
    reachable = {
        common.temp_bucket(qtype, k)
        for qtype in common.QTYPES.values()
        for k in (1, 2, 3, 5, 6, 10, 11, 20)
    }
    assert len(reachable) == 12
    assert reachable == common.TEMP_BUCKETS

    typo = {"en": {"temperature_by_options": {"choise:3-5": 2.5, "choice:3-5": 1.75}}}
    with pytest.warns(RuntimeWarning, match="choise:3-5"):
        resolved = common.resolve_lang_temperatures(typo, [1.0, 1.0, 1.0])
    assert resolved["en"]["temperature_by_options"] == {"choise:3-5": 2.5, "choice:3-5": 1.75}

    payload = {
        "temperature": [1.0, 1.0, 1.0],
        "temperature_by_options": {"score:3_5": 2.0, "score:3-5": 1.5},
    }
    with pytest.warns(RuntimeWarning, match="score:3_5"):
        apply_calibration_payload(
            SimpleNamespace(model_id_or_path=None, subfolder=None, cfg=None), payload
        )

    _, messages = _runtime_warnings(
        lambda: common.resolve_lang_temperatures(
            {"en": {"temperature_by_options": {"choice:3-5": 1.75}}}, [1.0, 1.0, 1.0]
        )
    )
    assert messages == []


def test_a_checkpoint_bucket_no_question_can_ask_for_is_reported_at_load():
    # Upstream `test_calibration_persistence`: the Core ML loaders read the checkpoint's
    # temperatures through `read_temperatures`, which is where the load reports it.
    cfg = {"temperature_by_options": {"choice:2": 1.5, "choise:3-5": 1.5}}
    (temperature, by_options, _, raw_by), messages = _runtime_warnings(
        lambda: common.read_temperatures(cfg)
    )
    assert any("choise:3-5" in message for message in messages), messages
    assert by_options["choice:2"] == 1.5
    assert raw_by["choise:3-5"] == 1.5

    _, messages = _runtime_warnings(
        lambda: common.read_temperatures({"temperature_by_options": {"choice:2": 1.5}})
    )
    assert messages == []


def test_unreachable_buckets_ignore_non_mappings_and_sort_names():
    assert common.unreachable_temperature_buckets(None) == []
    assert common.unreachable_temperature_buckets(["choice:2"]) == []
    assert common.unreachable_temperature_buckets({"z": 1, "": 1, "noul:2": 1}) == ["", "z"]


def test_fitted_head_matches_option_labels_with_case_and_spacing_changed():
    name = qid = None
    for candidate in lf.names():
        for question_id, question in lf.questions(candidate).items():
            if (
                question.get("type") == "choice"
                and question_id in lf._index()["policies"][candidate]["heads"]
            ):
                name, qid = candidate, question_id
                break
        if name:
            break
    assert name, "upstream ships fitted choice heads"

    original = lf.questions(name)[qid]
    restyled = copy.deepcopy(original)
    restyled["criteria"] = {"  %s  " % k.upper(): v for k, v in original["criteria"].items()}

    assert lf.fingerprint(restyled) == lf.fingerprint(original)
    assert lf.match({qid: restyled}) == {qid: {"policy": name, "question": qid}}

    want = lf.FittedQuestion(name, qid, list(original["criteria"]))
    got = lf.FittedQuestion(name, qid, list(restyled["criteria"]))
    assert got.labels == list(restyled["criteria"])
    assert got.A.tolist() == want.A.tolist()
    assert got.a0.tolist() == want.a0.tolist()
    if got.calibration is not None and "labels" in got.calibration:
        assert got.calibration["labels"] == list(restyled["criteria"])
    with pytest.raises(ValueError, match="is not one of"):
        lf.FittedQuestion(name, qid, ["no such option"])

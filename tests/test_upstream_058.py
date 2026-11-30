"""v0.5.6 to v0.5.8 boundary regressions that run without native Core ML or model weights.

Upstream 0.5.6 labels boolean choice options with their JSON spelling ("true"/"false"), omits a
structured choice answer that names none of the field's options instead of passing the raw label
through, and warns at startup when `laya-serve` binds a non-loopback address without
`LAYA_API_KEY`. Upstream 0.5.7 removes the `laya.Learner`, `laya.Escalator` and `laya.vllm_teacher`
re-exports, which were never shipped here. The upstream `structured` and `serve` suites run
unchanged through `tests/test_official_contract.py`; these checks pin the same host behavior in
the portable suite.
"""

import logging

import pytest

import laya_coreml
from laya_coreml.structured import answers_to_json, questions_from_json_schema


def test_boolean_options_use_their_json_spelling():
    for value, label in ((True, "true"), (False, "false")):
        schema = {"type": "object", "properties": {"flag": {"const": value}}}
        assert questions_from_json_schema(schema)["flag"]["criteria"] == {label: None}
        projected = answers_to_json({"flag": {"type": "choice", "choice": label}}, schema)
        assert projected["flag"] is value


def test_true_and_its_json_spelling_collide():
    from laya_coreml.structured import SchemaError

    with pytest.raises(SchemaError):
        questions_from_json_schema(
            {"type": "object", "properties": {"x": {"enum": [True, "true"]}}}
        )


def test_off_option_choice_is_omitted():
    schema = {"type": "object", "properties": {"flag": {"const": False}}}
    assert answers_to_json({"flag": {"type": "choice", "choice": "true"}}, schema) == {}
    assert answers_to_json({"flag": {"type": "choice"}}, schema) == {}
    nullable = {"type": "object", "properties": {"x": {"enum": ["a", None]}}}
    assert answers_to_json({"x": {"type": "choice"}}, nullable) == {}
    assert answers_to_json({"x": {"type": "choice", "choice": None}}, nullable)["x"] is None


def _warnings(caplog):
    return [r for r in caplog.records if r.name == "laya.serve" and r.levelno == logging.WARNING]


@pytest.mark.parametrize("host", ["0.0.0.0", "laya-host", "::"])
def test_open_bind_without_a_key_warns(monkeypatch, caplog, host):
    from laya_coreml import serve

    monkeypatch.setenv("LAYA_API_KEY", "")
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve._warn_if_open_bind(host)
    logs = _warnings(caplog)
    assert len(logs) == 1 and host in logs[0].getMessage()


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "LOCALHOST"])
def test_loopback_bind_does_not_warn(monkeypatch, caplog, host):
    from laya_coreml import serve

    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve._warn_if_open_bind(host)
    assert _warnings(caplog) == []


def test_main_warns_before_binding(monkeypatch, caplog):
    uvicorn = pytest.importorskip("uvicorn")
    from laya_coreml import serve

    captured = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(serve, "create_app", lambda: None)
    monkeypatch.delenv("LAYA_HOST", raising=False)
    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="laya.serve"):
        serve.main()
    assert captured["host"] == "0.0.0.0"
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("name", ["Learner", "Escalator", "vllm_teacher"])
def test_continuous_learner_stays_unexported(name):
    assert name not in laya_coreml.__all__
    assert not hasattr(laya_coreml, name)

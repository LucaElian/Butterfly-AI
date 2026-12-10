import json
import pytest

from butterfly.learning.groq_judge import GroqJudge, ENDPOINT
from butterfly.learning.independent_evaluation import DIMENSIONS, attach_remote_runtime


def rating(score=0):
    return {key: {"score": score, "reason": "Evidence"} for key in DIMENSIONS}


class Response:
    def __init__(self, *, code=200, model="openai/gpt-oss-120b", score=0, fp="a"):
        self.status_code = code
        self.headers = {}
        self.payload = {"model": model, "system_fingerprint": fp,
                        "choices": [{"finish_reason": "stop", "message": {
                            "content": json.dumps(rating(score))}}]}
    def json(self):
        return self.payload


class Session:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []
    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def judge(monkeypatch, session, budget=3):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    return GroqJudge("openai/gpt-oss-120b", "qwen2.5:3b", 10,
                     max_requests=budget, min_interval=0, session=session)


def test_remote_schema_and_minimized_payload(monkeypatch):
    session = Session(Response())
    j = judge(monkeypatch, session)
    assert j.evaluate({"answer": "", "question": "Pregunta", "slot": "lab",
                       "secret": "not included"}) == rating()
    url, request = session.calls[0]
    assert url == ENDPOINT and request["allow_redirects"] is False
    body = request["json"]
    assert body["response_format"]["json_schema"]["strict"] is True
    data = json.loads(body["messages"][1]["content"])
    assert "slot" not in data and "secret" not in data
    assert data["candidate_answer"]["is_blank"]
    assert "tools" not in body
    assert j.runtime_metadata()["requests_sent"] == 1
    assert "test-only" not in json.dumps(j.identity())


def test_valid_low_score_not_retried(monkeypatch):
    session = Session(Response(score=0))
    j = judge(monkeypatch, session)
    j.evaluate({"answer": "Incorrecto"})
    assert len(session.calls) == 1


def test_budget_is_hard_limit(monkeypatch):
    session = Session(Response())
    j = judge(monkeypatch, session, budget=1)
    j.evaluate({"answer": ""})
    with pytest.raises(RuntimeError, match="budget"):
        j.evaluate({"answer": ""})
    assert len(session.calls) == 1


def test_rejects_wrong_returned_model(monkeypatch):
    session = Session(Response(model="other"))
    with pytest.raises(RuntimeError, match="different model"):
        judge(monkeypatch, session).evaluate({"answer": ""})


def test_http_error_not_leaked(monkeypatch):
    session = Session(Response(code=401))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        judge(monkeypatch, session).evaluate({"answer": ""})
    assert len(session.calls) == 1


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        GroqJudge("openai/gpt-oss-120b", "qwen2.5:3b", 10, max_requests=1)


def test_provider_fingerprint_change_is_recorded(monkeypatch):
    session = Session(Response(fp="a"), Response(fp="b"))
    j = judge(monkeypatch, session)
    j.evaluate({"answer": ""})
    assert j.rating_metadata()["provider_fingerprint"] == "a"
    j.evaluate({"answer": ""})
    assert j.rating_metadata()["provider_fingerprint"] == "b"
    j.assert_unchanged()
    runtime = j.runtime_metadata()
    assert runtime["provider_fingerprints"] == ["a", "b"]
    assert runtime["backend_consistency"] == "mixed_backend"
    assert not runtime["weights_pinned"]


def test_missing_provider_fingerprint(monkeypatch):
    j = judge(monkeypatch, Session(Response(fp=None)))
    j.evaluate({"answer": ""})
    assert j.rating_metadata()["provider_fingerprint"] is None
    assert j.runtime_metadata()["backend_consistency"] == "unknown_backend"


@pytest.mark.parametrize("status,expected", [
    ("complete", "complete_with_provider_variation"),
    ("calibration_failed", "calibration_failed"),
    ("evaluation_incomplete", "evaluation_incomplete"),
])
def test_mixed_backend_never_upgrades_report_status(status, expected):
    report = {"status": status, "advisory_only": True}
    attach_remote_runtime(report, {"backend_consistency": "mixed_backend"})
    assert report["status"] == expected
    assert report["reproducibility_warning"]
    assert report["advisory_only"]


def test_single_backend_does_not_change_report():
    report = {"status": "complete"}
    attach_remote_runtime(report, {"backend_consistency": "single_reported_backend"})
    assert report["status"] == "complete"
    assert "reproducibility_warning" not in report

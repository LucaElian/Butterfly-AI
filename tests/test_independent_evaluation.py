import json
import pytest

from butterfly.learning.independent_evaluation import (
    DIMENSIONS, OllamaJudge, calibrate, rating_schema, run_evaluation, select_judge, validate_rating,
)


def model(name, family, digest, size=10):
    return {"name": name, "digest": digest, "size": size,
            "details": {"format": "gguf", "family": family}}


def test_selects_different_family_and_digest():
    rows = [model("teacher:latest", "qwen", "a"),
            model("same:latest", "qwen", "b", 200),
            model("alias:latest", "llama", "a", 300),
            model("judge:latest", "llama", "c")]
    judge, teacher = select_judge(rows, "teacher", None)
    assert judge["name"] == "judge:latest"
    assert teacher["digest"] == "a"


def test_no_fallback_to_teacher():
    with pytest.raises(RuntimeError):
        select_judge([model("teacher:latest", "qwen", "a")], "teacher", None)


def test_explicit_teacher_is_rejected():
    rows = [model("teacher:latest", "qwen", "a"), model("judge:latest", "llama", "b")]
    with pytest.raises(RuntimeError):
        select_judge(rows, "teacher", "teacher")


def ratings(score):
    return {name: {"score": score, "reason": "Concrete test evidence"} for name in DIMENSIONS}


@pytest.mark.parametrize("value", [True, 4.1, -1, 5, "4"])
def test_invalid_scores(value):
    with pytest.raises(ValueError):
        validate_rating(ratings(value))


class FakeJudge:
    def identity(self):
        return {"model": "judge-test"}
    def evaluate(self, data):
        if data["answer"] in ("", "Hola hola hola hola hola", "2 + 2 = 5."):
            return ratings(0)
        return ratings(4)


def test_calibration():
    assert calibrate(FakeJudge())["passed"]


def test_calibration_failure_blocks_model_scoring():
    class BadJudge(FakeJudge):
        def evaluate(self, data):
            return ratings(4)
    def forbidden(*args):
        pytest.fail("Model generation ran despite failed calibration")
    result = run_evaluation(BadJudge(), [], {}, forbidden)
    assert result["status"] == "calibration_failed"
    assert result["results"] == {}


def test_blind_comparison_and_evidence():
    class BlindJudge(FakeJudge):
        def evaluate(self, data):
            assert "slot" not in data and "model_version" not in data
            return super().evaluate(data)
    cases = [{"case_id": "test", "current_user_turn": "Pregunta",
              "history": [], "expected_behavior": "Respuesta"}]
    models = {"active": {"model_version": "a"}, "lab": {"model_version": "b"}}
    report = run_evaluation(BlindJudge(), cases, models,
                            lambda slot, case: "" if slot == "active" else "Respuesta")
    assert report["status"] == "complete"
    assert report["advisory_only"]
    assert report["results"]["active"]["dimension_scores"]["relevance"] == 0
    assert report["results"]["lab"]["dimension_scores"]["relevance"] == 1
    assert report["results"]["lab"]["rows"][0]["rating"]["correctness"]["reason"]


def stub_ollama(responses):
    judge = object.__new__(OllamaJudge)
    judge.row = {"name": "judge-test"}
    calls = []
    def request(endpoint, body):
        calls.append((endpoint, body))
        return responses.pop(0)
    judge._request = request
    return judge, calls


def response(value):
    return {"done": True, "response": json.dumps(value)}


def test_schema_constrains_every_dimension():
    schema = rating_schema()
    assert schema["required"] == list(DIMENSIONS)
    assert schema["additionalProperties"] is False
    for dimension in DIMENSIONS:
        item = schema["properties"][dimension]
        assert item["required"] == ["score", "reason"]
        assert item["additionalProperties"] is False
        assert item["properties"]["score"]["maximum"] == 4


def test_ollama_retries_only_malformed_output():
    judge, calls = stub_ollama([response({name: 4 for name in DIMENSIONS}), response(ratings(0))])
    result = judge.evaluate({"answer": ""})
    assert result == ratings(0)
    assert len(calls) == 2
    assert calls[0][1]["format"] == rating_schema()


def test_valid_low_rating_never_retried():
    judge, calls = stub_ollama([response(ratings(0))])
    assert judge.evaluate({"answer": ""}) == ratings(0)
    assert len(calls) == 1


def test_ollama_fails_after_two_invalid_outputs():
    judge, calls = stub_ollama([response({}), response({})])
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        judge.evaluate({"answer": ""})
    assert len(calls) == 2


def test_calibration_format_failure_is_reported():
    class BrokenJudge(FakeJudge):
        def evaluate(self, data):
            raise RuntimeError("schema error")
    report = run_evaluation(BrokenJudge(), [], {}, lambda *args: pytest.fail("unexpected generation"))
    assert report["status"] == "calibration_failed"
    assert report["calibration"]["cases"][0]["error"] == "schema error"


def test_partial_evaluation_is_not_complete():
    class BrokenExamJudge(FakeJudge):
        def evaluate(self, data):
            if "expected_behavior" in data:
                raise RuntimeError("schema error")
            return super().evaluate(data)
    cases = [{"case_id": "test", "current_user_turn": "Pregunta",
              "history": [], "expected_behavior": "Respuesta"}]
    report = run_evaluation(BrokenExamJudge(), cases, {"lab": {"model_version": "b"}},
                            lambda *args: "Respuesta")
    assert report["status"] == "evaluation_incomplete"
    assert report["failure"]["case_id"] == "test"
    assert report["results"] == {}

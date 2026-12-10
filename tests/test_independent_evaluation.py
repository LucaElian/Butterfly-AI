import pytest

from butterfly.learning.independent_evaluation import (
    DIMENSIONS, calibrate, run_evaluation, select_judge, validate_rating,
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

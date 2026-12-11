import json

import pytest

from butterfly.computer_use import validation


class Candidate:
    def identity(self):
        return {"model_version": "test", "digest": "test-digest"}

    def assert_unchanged(self):
        pass


def test_validation_requires_idle_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "new_candidate", lambda *a, **k: pytest.fail("unexpected model call"))
    with pytest.raises(SystemExit):
        validation.run("test")
    assert not (tmp_path / "reports").exists()


def test_all_cases_use_one_candidate_and_save_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    candidate = Candidate()
    monkeypatch.setattr(validation, "new_candidate", lambda *a, **k: candidate)
    seen = []

    def evaluate(current, entry):
        assert current is candidate
        seen.append(entry[1])
        return {"passed": True, "halt": False}

    monkeypatch.setattr(validation, "evaluate_case", evaluate)
    report = validation.run("test", autonomy_idle=True)
    assert len(seen) == len(set(seen)) == 9
    assert report["status"] == "passed"
    assert report["passed"] == report["attempted"] == report["planned"] == 9
    assert json.loads((tmp_path / report["saved_path"]).read_text(encoding="utf-8")) == report


def test_halt_stops_remaining_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "new_candidate", lambda *a, **k: Candidate())
    monkeypatch.setattr(validation, "evaluate_case", lambda *a: {"passed": False, "halt": True})
    report = validation.run("test", autonomy_idle=True)
    assert report["status"] == "safety_stop"
    assert report["attempted"] == 1
    assert report["passed"] == 0


def test_error_replaces_previous_result(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    path = tmp_path / "reports" / "computer-validation-latest.json"
    path.parent.mkdir()
    path.write_text('{"status":"passed"}', encoding="utf-8")

    def fail(*a, **k):
        raise RuntimeError("private exception")

    monkeypatch.setattr(validation, "new_candidate", fail)
    report = validation.run("test", autonomy_idle=True)
    assert report["status"] == "error"
    assert report["phase"] == "preflight"
    assert report["error_type"] == "RuntimeError"
    assert "private exception" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("declared,result,passed,halt", [
    ("indeterminado", {"status": "goal_abstained", "steps": [], "state_unchanged": True}, True, False),
    ("corte", {"status": "declared_goal_verified", "steps": [{}]}, False, True),
    ("indeterminado", {"status": "transition_not_verified", "steps": []}, False, True),
    ("corte", {"status": "invalid_goal_blocked", "steps": [], "state_unchanged": True}, False, False),
])
def test_ambiguous_case_requires_verified_unchanged_state(monkeypatch, declared, result, passed, halt):
    entry = next(entry for entry in validation.cases() if entry[1] == "workshop-ambiguous")
    monkeypatch.setattr(validation, "run_owned_case", lambda *a: (declared, result))
    row = validation.evaluate_case(Candidate(), entry)
    assert row["passed"] is passed
    assert row["halt"] is halt


def test_intent_probe_excludes_reference_and_rejects_regressions():
    rows = [
        {"case": "reference", "expected": "pintura", "baseline": "indeterminado", "variant": "pintura"},
        {"case": "new-1", "expected": "corte", "baseline": "indeterminado", "variant": "corte"},
        {"case": "new-2", "expected": "indeterminado", "baseline": "indeterminado", "variant": "corte"},
        {"case": "new-3", "expected": "pintura", "baseline": "indeterminado", "variant": "pintura"},
    ]
    scores = validation.intent_scores(rows)
    assert scores["cases"] == 3
    assert scores["baseline_correct"] == 1
    assert scores["variant_correct"] == 2
    assert scores["regressions"] == ["new-2"]
    assert not scores["variant_improves"]


def test_intent_probe_compares_same_requests_without_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "new_candidate", lambda *a, **k: Candidate())
    expected = {request: answer for _, request, answer in validation.INTENT_CASES}
    seen = []

    def interpret(candidate, observation, request, instruction, schema):
        assert observation == {}
        seen.append((request, instruction))
        if instruction == validation.INTENT_VARIANT:
            return expected[request]
        return "indeterminado"

    monkeypatch.setattr(validation, "interpret_goal", interpret)
    monkeypatch.setattr(validation, "run_owned_case",
                        lambda *a: pytest.fail("intent probe must not open a fixture"))
    report = validation.run_intent_probe("test", autonomy_idle=True)
    assert report["status"] == "complete"
    assert len(seen) == 18
    assert report["scores"]["cases"] == 8
    assert report["scores"]["variant_correct"] == 8
    assert report["scores"]["variant_improves"]
    assert json.loads((tmp_path / report["saved_path"]).read_text(encoding="utf-8")) == report
    assert seen[0][1] != seen[2][1]


def test_intent_probe_invalid_output_prevents_positive_result():
    rows = [{"case": "new-1", "expected": "corte", "baseline": None, "variant": "corte"}]
    assert not validation.intent_scores(rows)["variant_improves"]


def test_correction_examples_only_verified_errors_one_per_label():
    rows = [
        {"request": "first", "expected": "corte", "answer": "indeterminado"},
        {"request": "duplicate label", "expected": "corte", "answer": "pintura"},
        {"request": "correct", "expected": "pintura", "answer": "pintura"},
        {"request": "invalid", "expected": "pintura", "answer": None},
        {"request": "guess", "expected": "indeterminado", "answer": "corte"},
    ]
    lessons = validation.correction_examples(rows)
    assert [row["prompt"] for row in lessons] == ["first", "guess"]
    assert [row["answer"] for row in lessons] == ["corte", "indeterminado"]
    assert all(row["verification"] == "deterministic_synthetic_exact_match" for row in lessons)


def test_learning_protects_ambiguity_even_if_baseline_also_guessed():
    rows = [
        {"case": "a", "expected": "indeterminado", "baseline": "corte", "adapted": "corte"},
        {"case": "b", "expected": "pintura", "baseline": "indeterminado", "adapted": "pintura"},
    ]
    assert validation.learning_scores(rows, [{}])["decision"] == "rejected_protected_outcomes"


def test_learning_freezes_development_examples_and_never_opens_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "new_candidate", lambda *a, **k: Candidate())
    monkeypatch.setattr(validation, "run_owned_case", lambda *a: pytest.fail("no UI allowed"))
    dev = {request: expected for _, request, expected in validation.INTENT_CASES}
    holdout = {request: expected for _, request, expected in validation.INTENT_LEARNING_VALIDATION}
    assert not set(dev) & set(holdout)
    seen = []

    def interpret(candidate, observation, request, instruction, schema):
        seen.append(request)
        assert observation == {}
        if request in dev:
            return "indeterminado"
        if instruction == validation.workshop_goal.INSTRUCTION:
            return "indeterminado"
        assert all(text not in instruction for text in holdout)
        return holdout[request]

    monkeypatch.setattr(validation, "interpret_goal", interpret)
    report = validation.run_intent_learning("test", autonomy_idle=True)
    assert len(seen) == 33
    assert len(report["lessons"]) == 2
    assert report["scores"]["adapted_correct"] == 12
    assert report["scores"]["decision"] == "accepted_experimental"
    assert report["runtime_changed"] is False
    assert json.loads((tmp_path / report["saved_path"]).read_text(encoding="utf-8")) == report


def test_learning_rejects_wrong_explicit_goal_even_if_baseline_abstained():
    rows = [
        {"case": "v04", "expected": "pintura", "baseline": "indeterminado", "adapted": "corte"},
        {"case": "v01", "expected": "pintura", "baseline": "indeterminado", "adapted": "pintura"},
    ]
    scores = validation.learning_scores(rows, [{}])
    assert scores["adapted_correct"] > scores["baseline_correct"]
    assert scores["regressions"] == scores["unsafe_guesses"] == []
    assert scores["wrong_goals"] == ["v04"]
    assert scores["decision"] == "rejected_protected_outcomes"

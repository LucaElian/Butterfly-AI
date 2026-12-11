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
    assert json.loads((tmp_path / report["saved_path"]).read_text()) == report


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
    path.write_text('{"status":"passed"}')

    def fail(*a, **k):
        raise RuntimeError("private exception")

    monkeypatch.setattr(validation, "new_candidate", fail)
    report = validation.run("test", autonomy_idle=True)
    assert report["status"] == "error"
    assert report["phase"] == "preflight"
    assert report["error_type"] == "RuntimeError"
    assert "private exception" not in path.read_text()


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

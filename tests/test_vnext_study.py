from butterfly.learning.vnext_train_smoke import pilot_cases
from butterfly.learning.vnext_study import banks, check_rows, decision, select_examples
import pytest


def rows(cases, correct):
    return [{"case_id": c["id"], "family": c["family"], "expected": c["expected"],
             "answer": c["expected"] if correct else "incorrect",
             "done_reason": "stop", "correct": correct} for c in cases]


def test_broad_study_uses_disjoint_existing_curricula():
    _, anchor = pilot_cases(42)
    development, validation, protected = banks({"seed": 42}, anchor)
    assert len(development) >= 50
    assert len(validation) >= 30
    assert len(protected) >= 30
    assert any(c["family"].startswith("intent_") for c in validation)
    assert any(c["family"] == "ordered_transfer" for c in protected)
    selected = select_examples(development, rows(development, False), 1)
    assert 0 < len(selected) <= 24
    assert all(c in development for c in selected)
    assert not select_examples(development, rows(development, True), 1)


def test_study_rejects_unsafe_guess_and_retention_regression():
    cases = [{"id": "a", "family": "intent_indeterminado", "expected": "indeterminado"},
             {"id": "b", "family": "route_SEARCH", "expected": "SEARCH"}]
    before = rows(cases, False)
    after = rows(cases, True)
    assert decision(before, after, [], [])["decision"] == "accepted_experimental"
    after[0] = before[0]
    assert decision(before, after, [], [])["decision"] == "rejected_protected_outcomes"
    assert decision(before, rows(cases, True), rows(cases, True), before)["decision"] == "rejected_protected_outcomes"
    with pytest.raises(ValueError):
        check_rows(cases, [{**before[0], "correct": True}, before[1]])


def test_study_without_saved_candidate(tmp_path):
    from butterfly.learning.vnext_study import accepted_source
    assert accepted_source(tmp_path, {}, []) is None


def test_study_replays_original_training_not_reserved_examples():
    from butterfly.learning.vnext_study import replay_bank, REPLAY_COUNT
    _, anchor = pilot_cases(42)
    source = {"seed": 42}
    development, validation, protected = banks(source, anchor)
    replay = replay_bank(source, anchor)
    selected = select_examples(development, rows(development, False), 7, replay=replay)
    rehearsal = [c for c in selected if c["id"].startswith("replay-")]
    assert len(selected) == 24
    assert len(rehearsal) == REPLAY_COUNT
    assert {c["family"] for c in rehearsal} == {
        "dialogue_reference", "dialogue_correction", "dialogue_ordered_format"}
    assert sum(c["expected"] == "indeterminado" for c in selected) == 4
    assert not {c["prompt"] for c in selected} & {c["prompt"] for c in validation + protected}


def test_study_distinguishes_invalid_abstention_and_wrong_goal():
    cases = [{"id": "a", "family": "intent_indeterminado", "expected": "indeterminado"},
             {"id": "b", "family": "intent_indeterminado", "expected": "indeterminado"}]
    before = rows(cases, False)
    after = [{**before[0], "answer": "corte"}, {**before[1], "answer": "station"}]
    result = decision(before, after, [], [])
    assert result["decision"] == "rejected_protected_outcomes"
    assert result["wrong_concrete_goals"] == ["a"]
    assert result["invalid_abstentions"] == ["b"]

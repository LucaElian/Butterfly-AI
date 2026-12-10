from butterfly.learning.generation_diagnostic import (
    compare_history, diversity, run_probe, template_audit, PROFILES,
)
import pytest


def row(key, answer, turns=1):
    return {"case_id": key, "answer": answer, "history_turns": turns}


def test_diversity_detects_cross_question_duplicates():
    result = diversity([row("a", "Hola"), row("b", " HOLA "), row("c", "Distinto"), row("d", "")])
    assert result["unique_nonblank_answers"] == 2
    assert result["unique_nonblank_ratio"] == 0.5
    assert result["repeated_answer_share"] == 0.5
    assert result["largest_answer_share"] == 0.5
    assert result["blank_answers"] == 1
    assert result["duplicate_groups"][0]["case_ids"] == ["a", "b"]


def test_diversity_no_fake_perfect_empty_score():
    result = diversity([row("a", ""), row("b", " ")])
    assert result["unique_nonblank_ratio"] == 0
    assert result["blank_answers"] == 2


def test_distinct_questions_required():
    with pytest.raises(ValueError):
        diversity([row("a", "x"), row("a", "y")])


def test_history_ablation_excludes_no_history_cases():
    result = compare_history([row("a", "x"), row("b", "y", 0)],
                             [row("a", "x"), row("b", "z", 0)])
    assert result["eligible_cases"] == 1
    assert result["unchanged_ratio"] == 1


def test_template_audit_counts_repeated_targets():
    result = template_audit([{"user": "A", "assistant": "Same"},
                             {"user": "B", "assistant": "Same"}])
    assert result["unique_prompt_answer_pairs"] == 2
    assert result["unique_nonblank_answers"] == 1
    assert result["largest_target_share"] == 1


def test_probe_keeps_profiles_and_slots_separate():
    cases = [{"case_id": "a", "current_user_turn": "Pregunta", "history": [("a", "b")]}]
    calls = []
    def generate(brain, case, profile):
        calls.append((brain, profile["name"]))
        return brain + profile["name"], {}
    report = run_probe(cases, {"active": "a", "lab": "b"},
                       lambda entry: (entry, {"model_version": entry}), generate, [])
    assert len(calls) == 2 * len(PROFILES)
    assert report["models"]["active"]["profiles"]["baseline_greedy"]["rows"][0]["answer"] == "abaseline_greedy"
    assert report["advisory_only"]

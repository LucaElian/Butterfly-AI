import json
from butterfly.learning.vnext_learning import build_cases, run_cycle, is_correct, decide, score
from butterfly.memory import MemoryStore


def test_disjoint_and_reproducible_cases():
    cases = build_cases(123)
    assert cases == build_cases(123)
    assert cases != build_cases(124)
    assert len(cases["development"]) == 6
    assert len(cases["validation"]) == 9
    dev = json.dumps(cases["development"])
    assert all(case["expected"] not in dev for case in cases["validation"])


def test_exact_check_rejects_extra_text():
    case = build_cases(123)["development"][0]
    assert is_correct(case["expected"], case)
    assert not is_correct("Resultado: " + case["expected"], case)


def test_learns_only_from_development_and_checks_new_tasks():
    def answer(case, examples):
        assert all(example["answer"] != case["expected"] for example in examples)
        return (case["expected"] if examples else "incorrecto", "stop")
    result = run_cycle(123, answer)
    assert result["status"] == "accepted_experimental"
    assert result["validation_baseline"]["metrics"]["correct"] == 0
    assert result["validation_adapted"]["metrics"]["correct"] == 9
    assert not result["weights_changed"]


def test_no_failure_does_not_manufacture_lessons():
    result = run_cycle(123, lambda case, examples: (case["expected"], "stop"))
    assert result["status"] == "no_development_failures"
    assert result["lessons"] == {}
    assert result["validation_adapted"]["metrics"] is None


def test_no_improvement_not_accepted():
    result = run_cycle(123, lambda case, examples: ("incorrecto", "stop"))
    assert result["status"] == "rejected_no_improvement"


def test_regression_rejected_even_with_total_gain():
    from butterfly.learning.vnext_learning import FAMILIES
    base = score([{"family": family, "correct": family == FAMILIES[0]} for family in FAMILIES])
    better_total = score([{"family": family, "correct": family != FAMILIES[0]} for family in FAMILIES])
    assert decide(base, better_total) == "rejected_regression"


def test_staged_memory_is_idempotent_and_not_legacy_training(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.stage_vnext_learning_packet("test", "digest", {"lessons": []})
    store.stage_vnext_learning_packet("test", "digest", {"lessons": []})
    with store.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM vnext_learning_packets").fetchone()[0] == 1
    assert store.approved_experiences() == []

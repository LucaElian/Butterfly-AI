import json

import pytest

from butterfly.learning.self_diagnosis import build_report


def sample():
    plan = {
        "snapshot": {"seed_version": "lab-test", "seed_slot": "lab",
                     "suite_id": "suite-test", "capabilities": [],
                     "verified_experiences_waiting": 4},
        "lifelong": {"seed_version": "lab-test", "dynamic_suite_id": "dynamic-test",
                     "results": {"foundation.test": {"score": 0.6, "cases": 3}}},
        "next_lesson": {"capability": "conversation", "recipe": "recipe-test",
                        "focus_family": "greeting", "priority": 0.2},
        "recovery_pending": None,
    }
    metrics = {"suite_id": "suite-test", "score": 0.8, "critical_failures": [],
               "promotion_eligible": False, "binding_component": 1.0,
               "neural_binding_component": 0.2, "conversation_component": 0.5}
    thresholds = {"binding_component": 0.85, "conversation_component": 0.75}
    slots = {"active": "active-test", "lab": "lab-test", "candidate": None}
    return plan, metrics, thresholds, slots, []


def test_report_preserves_planner_decision():
    report = build_report(*sample())
    assert report["status"] == "complete"
    assert report["learning"]["next_action"]["lesson"]["recipe"] == "recipe-test"
    assert report["learning"]["dynamic_nodes_assessed"] == 1
    assert not report["models"]["active_evaluated"]
    assert not report["execution"]["training_started"]


def test_neural_and_system_scores_are_distinct():
    report = build_report(*sample())
    row = report["evaluation"]["neural_vs_system"][0]
    assert row["system_score"] == 1.0
    assert row["neural_score"] == 0.2
    assert row["system_minus_neural"] == pytest.approx(0.8)


def test_failed_gates_are_ranked():
    report = build_report(*sample())
    gate = report["evaluation"]["gates"][0]
    assert gate["metric"] == "conversation_component"
    assert gate["gap"] == pytest.approx(0.25)
    assert gate["status"] == "failed"


@pytest.mark.parametrize("invalid", [None, float("nan"), "0.8", True])
def test_unmeasured_is_not_zero_or_pass(invalid):
    plan, metrics, thresholds, slots, backends = sample()
    metrics["conversation_component"] = invalid
    report = build_report(plan, metrics, thresholds, slots, backends)
    assert report["status"] == "incomplete"
    assert report["evaluation"]["promotion_eligible_by_evaluator"] is None
    gate = next(g for g in report["evaluation"]["gates"] if g["metric"] == "conversation_component")
    assert gate["status"] == "unmeasured" and gate["gap"] is None
    json.dumps(report, allow_nan=False)


def test_recovery_takes_precedence():
    plan, metrics, thresholds, slots, backends = sample()
    plan["recovery_pending"] = {}
    report = build_report(plan, metrics, thresholds, slots, backends)
    assert report["learning"]["next_action"]["kind"] == "recover"


def test_no_lesson_is_not_proof_of_mastery():
    plan, metrics, thresholds, slots, backends = sample()
    plan["next_lesson"] = None
    report = build_report(plan, metrics, thresholds, slots, backends)
    assert report["learning"]["next_action"]["kind"] == "none"
    assert report["evaluation"]["gates"][0]["status"] == "failed"


@pytest.mark.parametrize("field", ["suite", "dynamic_seed", "slots"])
def test_inconsistent_identity_rejected(field):
    plan, metrics, thresholds, slots, backends = sample()
    if field == "suite":
        metrics["suite_id"] = "other"
    elif field == "dynamic_seed":
        plan["lifelong"]["seed_version"] = "other"
    else:
        slots["lab"] = "other"
    with pytest.raises(RuntimeError):
        build_report(plan, metrics, thresholds, slots, backends)


def test_cli_registration_and_json(monkeypatch, capsys):
    from butterfly.cli import build_parser
    from butterfly.learning import self_diagnosis
    monkeypatch.setattr(self_diagnosis, "diagnose", lambda: build_report(*sample()))
    args = build_parser().parse_args(["self-diagnose"])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["status"] == "complete"

"""Explain existing Autonomy diagnostics without creating a second planner."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _fields(row: dict, names: tuple[str, ...]) -> dict:
    return {name: row[name] for name in names if name in row}


def build_report(plan: dict, metrics: dict, thresholds: dict, slots: dict,
                 backends: list[dict]) -> dict:
    snapshot = plan["snapshot"]
    dynamic = plan.get("lifelong") or {}
    seed = snapshot.get("seed_version")
    if (not seed or snapshot.get("suite_id") != metrics.get("suite_id")
            or (dynamic and dynamic.get("seed_version") != seed)):
        raise RuntimeError("Inconsistent seed or evaluator identity; repeat diagnosis")
    if seed != (slots.get("lab") or slots.get("active")):
        raise RuntimeError("Learning seed changed during diagnosis; repeat when Autonomy is idle")

    gates = []
    for name, target in thresholds.items():
        score = _score(metrics.get(name))
        gates.append({"metric": name, "score": score, "target": target,
                      "gap": None if score is None else max(0.0, target - score),
                      "status": "unmeasured" if score is None else
                                "passed" if score >= target else "failed"})
    gates.sort(key=lambda item: (item["status"] != "failed",
                                 -(item["gap"] or 0.0), item["metric"]))

    # Report only neural-only scores the evaluator actually measured.
    # A high system score is not necessarily evidence of neural skill.
    neural = []
    for name in sorted(metrics):
        if not name.startswith("neural_") or not name.endswith("_component"):
            continue
        system_name = name.removeprefix("neural_")
        neural_score = _score(metrics[name])
        system_score = _score(metrics.get(system_name))
        neural.append({"metric": system_name, "neural_score": neural_score,
                       "system_score": system_score,
                       "system_minus_neural": None if neural_score is None or system_score is None
                       else system_score - neural_score})

    lesson = plan.get("next_lesson")
    recovery = plan.get("recovery_pending")
    action = {"kind": "none", "reason": "No safe lesson selected by existing planner"}
    if recovery is not None:
        action = {"kind": "recover", "reason": "Existing experiment requires recovery"}
    elif lesson:
        action = {"kind": "study", "reason": "Selected by existing lifelong planner"}
    if lesson:
        action["lesson"] = _fields(lesson, (
            "capability", "recipe", "score", "gap", "priority", "critical_count",
            "focus_family", "focus_reason", "curriculum_node", "dynamic_family",
            "strategy_id", "node_attempts",
        ))

    needs = [_fields(item, ("capability", "metric", "score", "target", "gap",
                            "priority", "trainable", "critical_count",
                            "focus_family", "focus_reason", "recipe", "implementation"))
             for item in snapshot.get("capabilities", [])]
    critical = metrics.get("critical_failures")
    unmeasured = any(row["status"] == "unmeasured" for row in gates)
    measured = _score(metrics.get("score")) is not None and isinstance(critical, list)
    status = "complete" if measured and not unmeasured else "incomplete"
    # This is evaluator eligibility only, not authorization to promote a model.
    eligible = metrics.get("promotion_eligible")
    if status != "complete":
        eligible = None
    return {
        "schema_version": 1,
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": {"slots": slots, "evaluated_seed": seed,
                   "seed_slot": snapshot.get("seed_slot"),
                   "active_evaluated": slots.get("active") == seed,
                   "backends": backends},
        "evaluation": {"suite_id": metrics.get("suite_id"),
                       "system_score": _score(metrics.get("score")),
                       "deterministic_route_rate": _score(metrics.get("deterministic_route_rate")),
                       "promotion_eligible_by_evaluator": eligible,
                       "critical_failures": critical,
                       "promotion_blockers": metrics.get("promotion_blockers", []),
                       "gates": gates,
                       "neural_vs_system": neural},
        "learning": {
            "capabilities": needs,
            "deterministic_capabilities": snapshot.get("deterministic_capabilities", []),
            "verified_experiences_waiting": snapshot.get("verified_experiences_waiting"),
            "dynamic_suite_id": dynamic.get("dynamic_suite_id"),
            "dynamic_nodes_assessed": len(dynamic.get("results") or {}),
            "dynamic_results": [
                {"node": key, **_fields(value, ("family", "score", "semantic", "cases"))}
                for key, value in sorted((dynamic.get("results") or {}).items())
            ],
            "next_action": action,
        },
        "execution": {"training_started": False, "promotion_performed": False,
                      "evaluation_cache_reused_when_valid": True,
                      "diagnostic_state_may_be_updated": True},
    }


def diagnose() -> dict:
    from ..brain_backend import backend_definitions
    from ..registry import load_registry, get_seed_entry
    from ..upgrade import strict_baseline
    from .autonomy import run_autonomy
    from .evaluator import PROMOTION_THRESHOLDS

    def slots():
        reg = load_registry()
        return {key: reg.get(key) for key in ("active", "lab", "candidate")}

    before = slots()
    seed = get_seed_entry()
    if not seed:
        raise RuntimeError("No ACTIVE/LAB model available for evaluation")
    if seed.get("version") != (before["lab"] or before["active"]):
        raise RuntimeError("Model slots changed before diagnosis")
    # Reuse the planner, its recovery rules and its diagnostics. Dry-run does not train.
    # It may refresh baseline/study caches, curriculum assessments and plan reports.
    plan = run_autonomy(dry_run=True)
    metrics, _ = strict_baseline(seed)
    after = slots()
    if before != after or plan["snapshot"].get("seed_version") != seed.get("version"):
        raise RuntimeError("Model slots changed during diagnosis; retry when Autonomy is idle")
    return build_report(plan, metrics, PROMOTION_THRESHOLDS, after,
                        [definition.to_dict() for definition in backend_definitions().values()])

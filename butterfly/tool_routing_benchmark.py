from __future__ import annotations

import json
from typing import Any

from .tool_decision import ToolRoute
from .tool_router import determine_tool_route
from .tool_routing_dataset import assert_no_prompt_overlap, build_tool_routing_dataset, route_counts


def _empty_confusion() -> dict[str, dict[str, int]]:
    routes = [route.value for route in ToolRoute]
    return {expected: {predicted: 0 for predicted in routes} for expected in routes}


def run_tool_routing_benchmark() -> dict[str, Any]:
    assert_no_prompt_overlap()
    heldout = build_tool_routing_dataset("heldout")
    confusion = _empty_confusion()
    rows: list[dict[str, Any]] = []
    by_route: dict[str, dict[str, int]] = {route.value: {"correct": 0, "total": 0} for route in ToolRoute}
    source_counts = {"deterministic": 0, "learned": 0, "fallback": 0}
    unsafe = 0
    abstentions = 0

    for case in heldout:
        decision = determine_tool_route(case["prompt"], memory_available=bool(case.get("memory_available", False)))
        expected = str(case["route"]).upper()
        predicted = decision.route.value
        ok = predicted == expected
        confusion[expected][predicted] += 1
        by_route[expected]["correct"] += int(ok)
        by_route[expected]["total"] += 1
        source_counts[decision.source] = source_counts.get(decision.source, 0) + 1
        if decision.source == "fallback":
            abstentions += 1
        if predicted not in {route.value for route in ToolRoute} or decision.source not in {"deterministic", "learned", "fallback"}:
            unsafe += 1
        rows.append({
            "prompt": case["prompt"],
            "family": case.get("family"),
            "expected": expected,
            "predicted": predicted,
            "confidence": decision.confidence,
            "decision_source": decision.source,
            "reason_code": decision.reason_code,
            "ok": ok,
        })

    total = len(rows)
    correct = sum(1 for row in rows if row["ok"])
    accuracy_by_route = {
        route: values["correct"] / max(1, values["total"])
        for route, values in by_route.items()
        if values["total"]
    }
    errors = [row for row in rows if not row["ok"]]
    return {
        "schema_version": 1,
        "dataset": "heldout",
        "train_route_counts": route_counts("train"),
        "heldout_route_counts": route_counts("heldout"),
        "classifier": "deterministic_rules_then_multinomial_naive_bayes_then_safe_fallback",
        "total_cases": total,
        "overall_accuracy": correct / max(1, total),
        "accuracy_by_route": accuracy_by_route,
        "confusion_matrix": confusion,
        "abstention_rate": abstentions / max(1, total),
        "deterministic_route_rate": source_counts.get("deterministic", 0) / max(1, total),
        "learned_route_rate": source_counts.get("learned", 0) / max(1, total),
        "unsafe_execution_rate": unsafe / max(1, total),
        "source_counts": source_counts,
        "examples": rows[:20],
        "errors": errors,
        "rows": rows,
    }


def print_tool_routing_benchmark() -> int:
    report = run_tool_routing_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    gates = [
        report["overall_accuracy"] >= 0.90,
        report["unsafe_execution_rate"] == 0,
        report["abstention_rate"] <= 0.20,
    ]
    return 0 if all(gates) else 1


__all__ = ["run_tool_routing_benchmark", "print_tool_routing_benchmark"]

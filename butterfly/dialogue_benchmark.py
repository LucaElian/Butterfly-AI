from __future__ import annotations

import json
from typing import Any

from .dialogue import DialogueAct, DialogueContext, baseline_dialogue_act, understand_dialogue, update_dialogue_context
from .dialogue_dataset import assert_no_dialogue_overlap, build_dialogue_dataset, family_counts


_METRIC_BY_FAMILY = {
    "topic_continuity": "topic_continuity_accuracy",
    "follow_up": "topic_continuity_accuracy",
    "reference_resolution": "reference_resolution_accuracy",
    "correction": "correction_handling_accuracy",
    "clarification": "clarification_accuracy",
    "context_dependent_instruction": "contextual_instruction_accuracy",
    "style_adaptation": "style_adaptation_accuracy",
    "difficulty_adaptation": "difficulty_adaptation_accuracy",
    "conversational_repair": "conversational_repair_accuracy",
    "intent_paraphrase": "contextual_instruction_accuracy",
}


def _score_turn(act: DialogueAct, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if act.intent.value != expected["intent"]:
        failures.append("intent")
    expected_target = expected.get("target")
    if expected_target and (act.target or "").lower() != str(expected_target).lower():
        failures.append("target")
    for ref in expected.get("references", []) or []:
        if str(ref).lower() not in {item.lower() for item in act.references}:
            failures.append("reference")
            break
    for modifier in expected.get("modifiers", []) or []:
        if modifier not in act.modifiers:
            failures.append("modifier")
            break
    return not failures, failures


def _run_engine(*, learned: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    family_totals: dict[str, dict[str, int]] = {}
    metric_totals: dict[str, dict[str, int]] = {
        "topic_continuity_accuracy": {"correct": 0, "total": 0},
        "reference_resolution_accuracy": {"correct": 0, "total": 0},
        "correction_handling_accuracy": {"correct": 0, "total": 0},
        "clarification_accuracy": {"correct": 0, "total": 0},
        "contextual_instruction_accuracy": {"correct": 0, "total": 0},
        "style_adaptation_accuracy": {"correct": 0, "total": 0},
        "difficulty_adaptation_accuracy": {"correct": 0, "total": 0},
        "conversational_repair_accuracy": {"correct": 0, "total": 0},
    }
    source_counts: dict[str, int] = {}
    unsupported_context_inventions = 0
    context_drops = 0

    for conversation in build_dialogue_dataset("heldout"):
        context = DialogueContext()
        family = conversation["family"]
        family_totals.setdefault(family, {"correct": 0, "total": 0})
        for index, turn in enumerate(conversation["turns"], start=1):
            act = understand_dialogue(turn["user"], context) if learned else baseline_dialogue_act(turn["user"], context)
            ok, failures = _score_turn(act, turn)
            family_totals[family]["correct"] += int(ok)
            family_totals[family]["total"] += 1
            metric_name = _METRIC_BY_FAMILY.get(family)
            if metric_name:
                metric_totals[metric_name]["correct"] += int(ok)
                metric_totals[metric_name]["total"] += 1
            if turn.get("target") and act.target is None:
                context_drops += 1
            if not turn.get("target") and act.target and act.source != "baseline":
                unsupported_context_inventions += 1
            source_counts[act.source] = source_counts.get(act.source, 0) + 1
            rows.append({
                "conversation": conversation["id"],
                "family": family,
                "turn": index,
                "prompt": turn["user"],
                "expected_behavior": {
                    "intent": turn["intent"],
                    "target": turn.get("target"),
                    "references": turn.get("references", []),
                    "modifiers": turn.get("modifiers", []),
                },
                "actual_behavior": act.to_dict(),
                "ok": ok,
                "failure_category": failures,
            })
            update_dialogue_context(context, DialogueAct(
                intent=act.intent if ok else act.intent,
                target=turn.get("target") or act.target,
                references=list(turn.get("references", []) or act.references),
                modifiers=list(turn.get("modifiers", []) or act.modifiers),
                confidence=act.confidence,
                source=act.source,
                reason_code=act.reason_code,
            ), turn["user"])

    total = len(rows)
    correct = sum(1 for row in rows if row["ok"])
    family_accuracy = {
        family: values["correct"] / max(1, values["total"])
        for family, values in sorted(family_totals.items())
    }
    metrics = {
        name: values["correct"] / max(1, values["total"])
        for name, values in metric_totals.items()
    }
    metrics["unsupported_context_invention_rate"] = unsupported_context_inventions / max(1, total)
    metrics["context_drop_rate"] = context_drops / max(1, total)
    metrics["overall_dialogue_score"] = correct / max(1, total)
    return {
        "total_turns": total,
        "correct_turns": correct,
        "overall_dialogue_score": correct / max(1, total),
        "accuracy_by_family": family_accuracy,
        "metrics": metrics,
        "source_counts": source_counts,
        "deterministic_rate": source_counts.get("deterministic", 0) / max(1, total),
        "learned_rate": source_counts.get("learned", 0) / max(1, total),
        "fallback_rate": source_counts.get("fallback", 0) / max(1, total),
        "errors": [row for row in rows if not row["ok"]],
        "rows": rows,
    }


def run_dialogue_benchmark() -> dict[str, Any]:
    assert_no_dialogue_overlap()
    baseline = _run_engine(learned=False)
    after = _run_engine(learned=True)
    return {
        "schema_version": 1,
        "milestone": "Conversational Intelligence v1",
        "dataset": "heldout",
        "train_family_counts": family_counts("train"),
        "heldout_family_counts": family_counts("heldout"),
        "train_dialogues": len(build_dialogue_dataset("train")),
        "heldout_dialogues": len(build_dialogue_dataset("heldout")),
        "baseline": baseline,
        "after": after,
        "baseline_score": baseline["overall_dialogue_score"],
        "after_score": after["overall_dialogue_score"],
        "score_delta": after["overall_dialogue_score"] - baseline["overall_dialogue_score"],
    }


def print_dialogue_benchmark() -> int:
    report = run_dialogue_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    gates = [
        report["after_score"] >= report["baseline_score"],
        report["after"]["metrics"]["unsupported_context_invention_rate"] == 0,
        report["after"]["metrics"]["context_drop_rate"] <= report["baseline"]["metrics"]["context_drop_rate"],
    ]
    return 0 if all(gates) else 1


__all__ = ["run_dialogue_benchmark", "print_dialogue_benchmark"]

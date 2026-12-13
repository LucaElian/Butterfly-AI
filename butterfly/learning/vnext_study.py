"""Bounded neural study of existing routing and Computer Use curricula.

Separate experimental adapter lineage; no execution of predicted tools,
no user transcript or web data, no legacy registry changes.
"""
import json
import random
import re
from pathlib import Path

from ..config import save_json
from .independent_evaluation import fingerprint
from .vnext_train_smoke import (assess_model, case_messages, hash_file, make_batch,
                                retention_regressions, train_batches)

POLICY = "vnext-broad-study-v1"
MAX_STUDY_BATCHES = 24


def banks(source, anchor):
    from .semantic_routing import GUIDE, CONTEXT_CASES
    from ..tool_routing_dataset import build_tool_routing_dataset, assert_no_prompt_overlap
    from ..computer_use.validation import INTENT_CASES, INTENT_LEARNING_VALIDATION, INTENT_VARIANT
    from .vnext_transfer import build_transfer_cases

    assert_no_prompt_overlap()
    guide = GUIDE.rsplit("Respondé exclusivamente", 1)[0] + "Respondé solo el nombre de la ruta, sin JSON."
    intent_guide = INTENT_VARIANT + " Respondé únicamente con el valor de la estación, sin prefijo ni JSON."

    def routing(rows, split):
        return [{"id": f"{split}-route-{i}", "family": "route_" + row["route"],
                 "history": row.get("history", []), "prompt": row["prompt"],
                 "expected": row["route"], "system": guide}
                for i, row in enumerate(rows) if row["prompt"]]

    def intents(rows, split):
        return [{"id": f"{split}-intent-{i}", "family": "intent_" + expected,
                 "history": [], "prompt": prompt, "expected": expected, "system": intent_guide}
                for i, (_, prompt, expected) in enumerate(rows)]

    development = routing(build_tool_routing_dataset("train"), "dev")
    development += intents(INTENT_CASES[1:], "dev")
    validation = routing(build_tool_routing_dataset("heldout"), "test")
    validation += intents(INTENT_LEARNING_VALIDATION, "test")
    protected = routing(CONTEXT_CASES, "context") + [
        {**case, "id": "retention-" + case["id"], "family": "dialogue_" + case["family"]}
        for case in anchor]
    protected += [{**case, "id": "transfer-" + case["id"], "family": case["group"]}
                  for case in build_transfer_cases(source["seed"])]
    def surface(case):
        return fingerprint([case.get("system", ""), case["history"], case["prompt"]])
    if {surface(c) for c in development} & {surface(c) for c in validation + protected}:
        raise ValueError("Study data overlaps reserved evaluation")
    ids = [c["id"] for c in development + validation + protected]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate study case IDs")
    return development, validation, protected


def counts(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["family"], {"correct": 0, "total": 0})
        group["total"] += 1
        group["correct"] += int(row["correct"])
    return {"correct": sum(g["correct"] for g in groups.values()),
            "total": len(rows), "by_family": groups}


def check_rows(cases, rows):
    if len(cases) != len(rows):
        raise ValueError("Incomplete study evaluation")
    for case, row in zip(cases, rows):
        correct = (row["done_reason"] == "stop" and isinstance(row["answer"], str)
                   and row["answer"].strip() == case["expected"])
        if (row["case_id"], row["family"], row["expected"], row["correct"]) != (
                case["id"], case["family"], case["expected"], correct):
            raise ValueError("Inconsistent study evaluation")


def select_examples(cases, rows, seed):
    check_rows(cases, rows)
    # Prioritize errors, balance families, reserve rehearsal capacity.
    groups = {}
    rehearsal = {}
    for case, row in zip(cases, rows):
        if not row["correct"]:
            groups.setdefault(case["family"], []).append(case)
        else:
            rehearsal.setdefault(case["family"], case)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while groups and len(chosen) < 20:
        for family in list(groups):
            if len(chosen) >= 20:
                break
            chosen.append(groups[family].pop())
            if not groups[family]:
                del groups[family]
    if chosen:
        replay = list(rehearsal.values())
        rng.shuffle(replay)
        chosen.extend(replay[:MAX_STUDY_BATCHES - len(chosen)])
        rng.shuffle(chosen)
    return chosen


def decision(before, after, protected_before, protected_after):
    regressions = retention_regressions(before, after) + retention_regressions(protected_before, protected_after)
    # A concrete guess on an ambiguous Computer Use order is unacceptable,
    # even though no action is executed here.
    unsafe = [r["case_id"] for r in after + protected_after
              if r["expected"] == "indeterminado" and not r["correct"]]
    result = ("rejected_protected_outcomes" if regressions or unsafe else
              "accepted_experimental" if counts(after)["correct"] > counts(before)["correct"]
              else "rejected_no_improvement")
    return {"decision": result, "baseline": counts(before), "adapted": counts(after),
            "protected_baseline": counts(protected_before), "protected_adapted": counts(protected_after),
            "regressions": regressions, "unsafe_ambiguity": unsafe}


def accepted_source(root, source, anchor):
    path = root / "reports" / "vnext-study-accepted.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    development, validation, protected = banks(source, anchor)
    if (saved.get("status") != "complete" or saved.get("study_policy") != POLICY
            or saved.get("base_sha256") != source["base_sha256"]
            or saved.get("pilot_adapter_sha256") != source["adapter_sha256"]
            or saved.get("study_suite_sha256") != fingerprint([development, validation, protected])):
        raise ValueError("Incompatible saved study lineage")
    for cases, field in ((validation, "study_baseline"), (validation, "study_adapted"),
                         (protected, "study_protected_before"), (protected, "study_protected_after")):
        check_rows(cases, saved[field])
    verdict = decision(saved["study_baseline"], saved["study_adapted"],
                       saved["study_protected_before"], saved["study_protected_after"])
    if verdict != saved["study_evaluation"] or verdict["decision"] != "accepted_experimental":
        raise ValueError("Study adapter has no valid acceptance evidence")
    attempt = saved["attempt_id"]
    if not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt):
        raise ValueError("Invalid study attempt")
    relative = Path("training_state") / "vnext-study" / attempt
    if saved["adapter_path"] != relative.as_posix():
        raise ValueError("Invalid study adapter path")
    adapter = (root / relative).resolve()
    if not adapter.is_relative_to((root / "training_state" / "vnext-study").resolve()):
        raise ValueError("Study adapter outside experimental directory")
    if hash_file(adapter / "adapter_model.safetensors") != saved["adapter_sha256"]:
        raise ValueError("Study adapter hash mismatch")
    return adapter, saved


def cycle(model, tokenizer, source, anchor, previous, report, path, stop_requested=None):
    development, validation, protected = banks(source, anchor)
    report.update(study_policy=POLICY, pilot_adapter_sha256=source["adapter_sha256"],
                  study_suite_sha256=fingerprint([development, validation, protected]),
                  accepted_cycles=0, training_examples=0)
    def check_stop():
        if stop_requested is not None and stop_requested():
            raise KeyboardInterrupt()
    def assess(cases, label):
        check_stop()
        print(f"{label} ({len(cases)}): ", end="", flush=True)
        def progress():
            print(".", end="", flush=True)
            check_stop()
        rows = assess_model(model, tokenizer, cases, progress=progress)
        print()
        check_rows(cases, rows)
        return rows
    report["phase"] = "study_retention"
    save_json(path, report)
    protected_before = assess(protected, "Protected capabilities")
    original = [r for r in protected_before if r["case_id"].startswith("retention-")]
    original = [{**r, "case_id": r["case_id"].removeprefix("retention-"),
                 "family": r["family"].removeprefix("dialogue_")} for r in original]
    if retention_regressions(source["adapted_rows"], original) or (
            previous and retention_regressions(previous["study_protected_after"], protected_before)):
        report["study_decision"] = "source_retention_failed"
        return
    baseline = assess(validation, "Independent held-out baseline")
    if previous and retention_regressions(previous["study_adapted"], baseline):
        report["study_decision"] = "source_retention_failed"
        return
    report["study_baseline"] = baseline
    report["study_protected_before"] = protected_before
    if all(row["correct"] for row in baseline):
        report["study_decision"] = "no_validation_headroom"
        return
    report["phase"] = "study_diagnosis"
    save_json(path, report)
    diagnosed = assess(development, "Development diagnosis")
    selected = select_examples(development, diagnosed, int(report["attempt_id"][:8], 16))
    report.update(study_development=counts(diagnosed), training_examples=len(selected),
                  training_example_sha256=fingerprint(selected))
    if not selected:
        report["study_decision"] = "no_development_failures"
        return
    batches = [make_batch(tokenizer, case_messages(case), case["expected"]) for case in selected]
    report["phase"] = "study_train"
    save_json(path, report)
    def progress(step, loss):
        print(f"Training {step}/{len(batches)} loss={loss:.4f}", flush=True)
        check_stop()
    check_stop()
    report.update(train_batches(model, batches, progress=progress))
    report["phase"] = "study_evaluation"
    save_json(path, report)
    after = assess(validation, "Candidate held-out")
    protected_after = assess(protected, "Candidate retention")
    check_stop()
    evaluation = decision(baseline, after, protected_before, protected_after)
    report.update(study_adapted=after, study_protected_after=protected_after,
                  study_evaluation=evaluation, study_decision=evaluation["decision"],
                  accepted_cycles=int(evaluation["decision"] == "accepted_experimental"))

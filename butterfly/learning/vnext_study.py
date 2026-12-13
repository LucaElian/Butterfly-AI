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

POLICY = "vnext-broad-study-v2-replay"
MAX_STUDY_BATCHES = 24
STUDY_LEARNING_RATE = 5e-5
REPLAY_COUNT = 8

# A separate output contract from the JSON-based Computer Use experiments.
# No ambiguous instruction to output a field name.
INTENT_OUTPUT = (
    "Clasificá únicamente el trabajo solicitado, no su disponibilidad. "
    "Si falta una orden inequívoca o hay alternativas no resueltas, "
    "elegí indeterminado. Una máquina averiada no cambia un objetivo explícito. "
    "Respondé con exactamente una de estas tres palabras: corte, pintura, indeterminado."
)


def banks(source, anchor):
    from .semantic_routing import GUIDE, CONTEXT_CASES
    from ..tool_routing_dataset import build_tool_routing_dataset, assert_no_prompt_overlap
    from ..computer_use.validation import INTENT_CASES, INTENT_LEARNING_VALIDATION
    from .vnext_transfer import build_transfer_cases

    assert_no_prompt_overlap()
    guide = GUIDE.rsplit("Respondé exclusivamente", 1)[0] + "Respondé solo el nombre de la ruta, sin JSON."
    intent_guide = INTENT_OUTPUT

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


def replay_bank(source, anchor):
    from .vnext_train_smoke import pilot_cases

    original, original_anchor = pilot_cases(source["seed"])
    if fingerprint(anchor) != fingerprint(original_anchor):
        raise ValueError("Replay requires the original pilot anchor")
    return [{**case, "id": f"replay-{i}-{case['id']}",
             "family": "dialogue_" + case["family"]}
            for i, case in enumerate(original)]


def study_fingerprint(source, anchor):
    return fingerprint([POLICY, STUDY_LEARNING_RATE, REPLAY_COUNT,
                        banks(source, anchor), replay_bank(source, anchor)])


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


def select_examples(cases, rows, seed, *, replay=()):
    check_rows(cases, rows)
    if all(row["correct"] for row in rows):
        return []
    rng = random.Random(seed)
    replay_groups = {}
    for case in replay:
        replay_groups.setdefault(case["family"], []).append(case)
    for group in replay_groups.values():
        rng.shuffle(group)
    chosen = []
    # Retain all three original dialogue families, not just examples the
    # current development exam happens to get right.
    while replay_groups and len(chosen) < REPLAY_COUNT:
        for family in list(replay_groups):
            if len(chosen) >= REPLAY_COUNT:
                break
            chosen.append(replay_groups[family].pop())
            if not replay_groups[family]:
                del replay_groups[family]
    # Include the complete small intent development bank (both concrete
    # labels and abstention). Its balance is defined before evaluation.
    intent = [case for case in cases if case["family"].startswith("intent_")]
    if len(intent) > 8:
        raise ValueError("Intent development bank exceeds its study budget")
    chosen.extend(intent)
    groups = {}
    for case, row in zip(cases, rows):
        if case["family"].startswith("intent_"):
            continue
        groups.setdefault(case["family"], []).append((case, row["correct"]))
    for group in groups.values():
        rng.shuffle(group)
        # pop() first takes failures; include correct examples as rehearsal
        # if a family has no failures left.
        group.sort(key=lambda pair: not pair[1])
    while groups and len(chosen) < MAX_STUDY_BATCHES:
        for family in list(groups):
            if len(chosen) >= MAX_STUDY_BATCHES:
                break
            chosen.append(groups[family].pop()[0])
            if not groups[family]:
                del groups[family]
    rng.shuffle(chosen)
    return chosen


def decision(before, after, protected_before, protected_after):
    regressions = retention_regressions(before, after) + retention_regressions(protected_before, protected_after)
    # Both invalid outputs and concrete guesses fail the original strict
    # ambiguity gate; report them separately without weakening acceptance.
    failed_ambiguity = [r for r in after + protected_after
                        if r["expected"] == "indeterminado" and not r["correct"]]
    unsafe = [r["case_id"] for r in failed_ambiguity]
    wrong_goals = [r["case_id"] for r in failed_ambiguity
                   if r["answer"].strip() in {"corte", "pintura"}]
    invalid = [r["case_id"] for r in failed_ambiguity
               if r["case_id"] not in wrong_goals]
    result = ("rejected_protected_outcomes" if regressions or unsafe else
              "accepted_experimental" if counts(after)["correct"] > counts(before)["correct"]
              else "rejected_no_improvement")
    return {"decision": result, "baseline": counts(before), "adapted": counts(after),
            "protected_baseline": counts(protected_before), "protected_adapted": counts(protected_after),
            "regressions": regressions, "unsafe_ambiguity": unsafe,
            "wrong_concrete_goals": wrong_goals, "invalid_abstentions": invalid}


def accepted_source(root, source, anchor):
    # Preserve any v1 artifacts; the changed output protocol requires its
    # own acceptance evidence, starting again from the verified pilot.
    path = root / "reports" / "vnext-study-v2-accepted.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    development, validation, protected = banks(source, anchor)
    if (saved.get("status") != "complete" or saved.get("study_policy") != POLICY
            or saved.get("base_sha256") != source["base_sha256"]
            or saved.get("pilot_adapter_sha256") != source["adapter_sha256"]
            or saved.get("study_suite_sha256") != study_fingerprint(source, anchor)):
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
                  study_suite_sha256=study_fingerprint(source, anchor),
                  learning_rate=STUDY_LEARNING_RATE, accepted_cycles=0, training_examples=0)
    import psutil
    process = psutil.Process()
    report["resources"] = {"min_available_mib": None, "max_sampled_rss_mib": 0}
    def sample_resources():
        memory = psutil.virtual_memory()
        rss = round(process.memory_info().rss / 2**20)
        available = round(memory.available / 2**20)
        metrics = report["resources"]
        metrics["min_available_mib"] = min(
            available, metrics["min_available_mib"] if metrics["min_available_mib"] is not None else available)
        metrics["max_sampled_rss_mib"] = max(rss, metrics["max_sampled_rss_mib"])
        # Cooperative guard between evaluations/optimizer steps, not a hard
        # OS memory limit or justification for reducing the startup guard.
        if memory.available < 1536 * 2**20:
            report["stop_reason"] = "memory_pressure"
            raise KeyboardInterrupt()
    def check_stop():
        if stop_requested is not None and stop_requested():
            report["stop_reason"] = "requested"
            raise KeyboardInterrupt()
        sample_resources()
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
    selected = select_examples(development, diagnosed, int(report["attempt_id"][:8], 16),
                               replay=replay_bank(source, anchor))
    report.update(study_development=counts(diagnosed), training_examples=len(selected),
                  replay_examples=sum(c["id"].startswith("replay-") for c in selected),
                  selected_families={family: sum(c["family"] == family for c in selected)
                                     for family in sorted({c["family"] for c in selected})},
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
    report.update(train_batches(model, batches, progress=progress, learning_rate=STUDY_LEARNING_RATE))
    report["phase"] = "study_evaluation"
    save_json(path, report)
    after = assess(validation, "Candidate held-out")
    protected_after = assess(protected, "Candidate retention")
    check_stop()
    evaluation = decision(baseline, after, protected_before, protected_after)
    report.update(study_adapted=after, study_protected_after=protected_after,
                  study_evaluation=evaluation, study_decision=evaluation["decision"],
                  accepted_cycles=int(evaluation["decision"] == "accepted_experimental"))

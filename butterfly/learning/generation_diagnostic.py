"""Read-only diagnostic of decoding sensitivity and cross-question repetition."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
import re
import unicodedata

from ..config import ROOT, save_json
from .independent_evaluation import fingerprint

# Fixed experimental controls, not new runtime defaults or promotion thresholds.
PROFILES = (
    {"name": "baseline_greedy", "temperature": 0.15, "top_k": 1, "seed": 41, "history": True},
    {"name": "sampled_a", "temperature": 0.7, "top_k": 20, "seed": 41, "history": True},
    {"name": "sampled_b", "temperature": 0.7, "top_k": 20, "seed": 42, "history": True},
    {"name": "greedy_without_history", "temperature": 0.15, "top_k": 1, "seed": 41, "history": False},
)
MAX_NEW_TOKENS = 90


def normalize_answer(answer: str) -> str:
    # Preserve words, punctuation, and digits; only normalize case and whitespace.
    return " ".join(unicodedata.normalize("NFKC", answer).casefold().split())


def diversity(rows: list[dict]) -> dict:
    """One answer per distinct prompt. Blank answers are counted separately."""
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Diversity requires distinct case IDs")
    normalized = [normalize_answer(row["answer"]) for row in rows]
    nonblank = [value for value in normalized if value]
    counts = Counter(nonblank)
    total = len(rows)
    repeated = sum(count for count in counts.values() if count > 1)
    pairs = 0
    near = 0
    for i, left in enumerate(nonblank):
        for right in nonblank[i + 1:]:
            pairs += 1
            if left != right and SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.85:
                near += 1
    return {
        "cases": total, "blank_answers": total - len(nonblank),
        "unique_nonblank_answers": len(counts),
        "unique_nonblank_ratio": len(counts) / total if total else None,
        "repeated_answer_share": repeated / total if total else None,
        "largest_answer_share": max(counts.values(), default=0) / total if total else None,
        "near_duplicate_nonidentical_pairs": near, "nonblank_pairs": pairs,
        "duplicate_groups": [
            {"case_ids": [row["case_id"] for row, value in zip(rows, normalized) if value == answer],
             "count": count}
            for answer, count in counts.most_common() if count > 1
        ],
    }


def compare_history(with_history: list[dict], without_history: list[dict]) -> dict:
    baseline = {row["case_id"]: row for row in with_history}
    ablated = {row["case_id"]: row for row in without_history}
    if baseline.keys() != ablated.keys():
        raise ValueError("History comparison requires identical cases")
    eligible = [key for key, row in baseline.items() if row["history_turns"] > 0]
    unchanged = [key for key in eligible if normalize_answer(baseline[key]["answer"])
                 == normalize_answer(ablated[key]["answer"])]
    return {"eligible_cases": len(eligible), "unchanged_answers": len(unchanged),
            "unchanged_case_ids": unchanged,
            "unchanged_ratio": len(unchanged) / len(eligible) if eligible else None}


def template_audit(rows: list[dict]) -> dict:
    """Audit the generated curriculum template, not historical checkpoint training data."""
    pairs = {(normalize_answer(row["user"]), normalize_answer(row["assistant"])) for row in rows}
    answers = Counter(normalize_answer(row["assistant"]) for row in rows)
    nonblank = {answer: count for answer, count in answers.items() if answer}
    return {"rows": len(rows), "unique_prompt_answer_pairs": len(pairs),
            "unique_nonblank_answers": len(nonblank),
            "blank_targets": answers.get("", 0),
            "largest_target_share": max(nonblank.values(), default=0) / len(rows) if rows else None,
            "top_target_counts": sorted(nonblank.values(), reverse=True)[:10]}


def run_probe(cases, entries, load, generate, curriculum_rows):
    report = {"schema_version": 1, "status": "complete", "advisory_only": True,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "exam_sha256": fingerprint(cases), "exam_kind": "existing_dialogue_diagnostic_not_sealed",
              "profiles": list(PROFILES), "max_new_tokens": MAX_NEW_TOKENS,
              "curriculum_template": template_audit(curriculum_rows),
              "curriculum_scope": "current_generated_template_not_checkpoint_training_history",
              "models": {}}
    if not cases:
        raise ValueError("No diagnostic cases")
    for slot, entry in entries.items():
        brain, metadata = load(entry)
        groups = {}
        for profile in PROFILES:
            rows = []
            for case in cases:
                answer, prompt_info = generate(brain, case, profile)
                rows.append({"case_id": case["case_id"], "question": case["current_user_turn"],
                             "history_turns": len(case["history"]), "answer": answer, **prompt_info})
            groups[profile["name"]] = {"metrics": diversity(rows), "rows": rows}
        report["models"][slot] = {"model": metadata, "profiles": groups,
            "history_ablation": compare_history(groups["baseline_greedy"]["rows"],
                                               groups["greedy_without_history"]["rows"])}
        del brain
    return report


def diagnose():
    import torch
    from ..brain_backend import load_brain_backend
    from ..brain_dialogue_benchmark import build_brain_dialogue_cases, _direct_prompt
    from ..dialogue_curriculum import dialogue_training_rows
    from ..registry import get_active_entry, get_lab_entry
    from ..runtime import _extract_neural_answer

    entries = {"active": get_active_entry(), "lab": get_lab_entry()}
    if not all(entries.values()):
        raise RuntimeError("Both ACTIVE and LAB are required")
    cases = [case.to_dict() for case in build_brain_dialogue_cases()]

    def load(entry):
        # CPU-only to isolate RNG state and avoid changing GPU usage.
        brain = load_brain_backend(entry=entry, device="cpu")
        meta = brain.model_metadata()
        return brain, {key: meta.get(key) for key in
                       ("backend_id", "model_version", "device", "context_limit", "parameter_count")}

    def generate(brain, case, profile):
        history = list(case["history"]) if profile["history"] else []
        shaped = _direct_prompt(history, case["current_user_turn"])
        tokens = brain.count_tokens(shaped, add_bos=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(profile["seed"])
            output = brain.generate(shaped, max_new_tokens=MAX_NEW_TOKENS,
                                    temperature=profile["temperature"], top_k=profile["top_k"],
                                    repetition_penalty=1.18, min_new_tokens=1)
        return _extract_neural_answer(output, shaped), {
            "prompt_tokens": tokens, "context_limit": brain.context_limit,
            "prompt_exceeds_context": tokens > brain.context_limit,
            "may_roll_context_during_generation": tokens + MAX_NEW_TOKENS > brain.context_limit,
            "decoded_prefix_matches_prompt": output.startswith(shaped),
        }

    report = run_probe(cases, entries, load, generate, dialogue_training_rows())
    current = {"active": get_active_entry(), "lab": get_lab_entry()}
    if any(not current[slot] or current[slot]["version"] != entries[slot]["version"]
           for slot in entries):
        raise RuntimeError("Model slots changed during diagnostic; run with Autonomy idle")
    path = ROOT / "reports" / "generation-diagnostic-latest.json"
    save_json(path, report)
    report["saved_path"] = path.relative_to(ROOT).as_posix()
    return report


def summarize(report):
    return {**report, "models": {
        slot: {**item, "profiles": {
            name: {**group["metrics"],
                   "prefix_mismatches": sum(not row["decoded_prefix_matches_prompt"] for row in group["rows"]),
                   "prompts_exceeding_context": sum(row["prompt_exceeds_context"] for row in group["rows"])}
            for name, group in item["profiles"].items()}}
        for slot, item in report["models"].items()}}

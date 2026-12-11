"""Compare local model choices on fixed, unseen variants of the owned fixture."""
from collections import Counter
from dataclasses import asdict, dataclass
import time

from ..config import ROOT, save_json
from ..learning.independent_evaluation import canonical_tag, fingerprint
from .practice import (
    MAX_STEPS, MODEL_INSTRUCTION, MODEL_OPTIONS, PracticeTask, new_candidate, run_episode,
)

MODEL_TIMEOUT = 30


@dataclass(frozen=True)
class TransferCase:
    id: str
    group: str
    task: PracticeTask


CASES = (
    TransferCase("reference-2", "reference", PracticeTask(2)),
    TransferCase("reference-3", "reference", PracticeTask(3)),
    TransferCase("reference-5", "reference", PracticeTask(5)),
    TransferCase("swapped-3", "control_mapping", PracticeTask(3, controls=((1001, 2), (1002, 1)))),
    TransferCase("renumbered-5", "control_mapping", PracticeTask(5, controls=((2110, 2), (2107, 1)))),
    TransferCase("start-1-goal-4", "initial_state", PracticeTask(4, initial=1)),
    TransferCase("start-2-goal-5", "initial_state", PracticeTask(5, initial=2)),
    TransferCase("steps-2-3-goal-4", "action_effects", PracticeTask(4, controls=((3121, 3), (3124, 2)))),
    TransferCase("steps-2-3-goal-5", "action_effects", PracticeTask(5, controls=((3136, 2), (3133, 3)))),
)


def summarize(episodes):
    groups = {"reference": Counter(), "unseen": Counter()}
    for episode in episodes:
        group = episode["group"]
        if group != "reference":
            groups["unseen"][episode["status"]] += 1
        groups.setdefault(group, Counter())[episode["status"]] += 1
    return {group: {"attempted": sum(statuses.values()), "verified": statuses["goal_verified"],
                    "outcomes": dict(statuses)}
            for group, statuses in groups.items()}


def local_candidates(models):
    tags = [canonical_tag(model.strip()) for model in models if model.strip()]
    if len(tags) != len(models) or not 1 <= len(tags) <= 3 or len(set(tags)) != len(tags):
        raise ValueError("Specify one to three distinct installed model tags")

    return [new_candidate(tag, timeout=MODEL_TIMEOUT) for tag in tags]


def run(models):
    candidates = local_candidates(models)
    protocol = {
        "cases": [asdict(case) for case in CASES],
        "action_budget": MAX_STEPS,
        "model_timeout_seconds": MODEL_TIMEOUT,
        "model_options": MODEL_OPTIONS,
        "model_instruction": MODEL_INSTRUCTION,
    }
    path = ROOT / "reports" / "computer-practice-transfer-latest.json"
    report = {
        "schema_version": 1, "status": "running", "advisory_only": True, "learning_enabled": False,
        "suite_sha256": fingerprint(protocol), "protocol": protocol,
        "saved_path": path.relative_to(ROOT).as_posix(), "models": [],
    }
    save_json(path, report)
    for candidate in candidates:
        episodes = []
        model_result = {"candidate": candidate.identity(), "episodes": episodes}
        report["models"].append(model_result)
        for case in CASES:
            started = time.monotonic()
            result = run_episode(candidate, case.task)
            episodes.append({
                "case": case.id, "group": case.group, "seconds": round(time.monotonic() - started, 3),
                **{key: result[key] for key in ("status", "steps", "final_count", "fixture_in_owned_job")},
                **({"blocked_action": result["blocked_action"]} if "blocked_action" in result else {}),
            })
            model_result["scores"] = summarize(episodes)
            if result["status"] == "transition_not_verified":
                report["status"] = "verification_failed"
                save_json(path, report)
                raise RuntimeError("Windows transition could not be verified; experiment stopped")
            save_json(path, report)
    report["status"] = "complete"
    save_json(path, report)
    return report

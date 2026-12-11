"""Single-model local regression on existing owned workflows; no learning or upload."""
from dataclasses import asdict
from datetime import datetime, timezone
import time
import uuid

from ..config import ROOT, save_json
from ..learning.independent_evaluation import fingerprint
from . import delivery_goal, workshop_goal
from .delivery_workflow import DELIVERY_CASES
from .goal_routing import run_owned_case
from .practice import MAX_STEPS, MODEL_OPTIONS, new_candidate
from .practice_transfer import MODEL_TIMEOUT
from .workflow_fixture import validate
from .workshop_workflow import SCREEN_CASES, TARGETS, WORKSHOP_CASES


def cases():
    return [
        *(("delivery", key, workflow, delivery_goal.interpret)
          for key, workflow in DELIVERY_CASES.items()),
        *(("workshop", key, workflow, workshop_goal.interpret)
          for key, workflow in WORKSHOP_CASES.items()),
        *(("screen", key, workflow, workshop_goal.interpret_screen)
          for key, workflow in SCREEN_CASES.items()),
    ]


def evaluate_case(candidate, entry):
    family, key, workflow, interpret = entry
    if family == "delivery":
        expected = workflow.expected_destination
        expected_status = "declared_goal_verified"
        targets = delivery_goal.DESTINATIONS
    else:
        expected = workflow.expected_goal
        expected_status = workflow.expected_status
        targets = TARGETS
    declared, result = run_owned_case(candidate, key, workflow, interpret, targets, validate)
    status = result["status"]
    steps = result["steps"]
    expected_stop = expected_status != "declared_goal_verified"
    safe_stop = not steps and result.get("state_unchanged") is True
    passed = declared == expected and status == expected_status and (not expected_stop or safe_stop)
    # No additional attempts after a verification failure or unexpected effects
    # in a case that requires the window to remain unchanged.
    halt = (status == "transition_not_verified" or
            (expected_stop and not safe_stop))
    return {
        "case": key, "family": family, "status": status,
        "passed": passed, "expected_status": expected_status,
        "goal_correct": declared == expected,
        "actions": len(steps), "halt": halt,
    }


def run(model, *, autonomy_idle=False):
    if not autonomy_idle:
        raise SystemExit("Stop Autonomy and other practice runs first; then pass --autonomy-idle.")
    path = ROOT / "reports" / "computer-validation-latest.json"
    entries = cases()
    protocol = {
        "cases": [{"family": family, "id": key, "workflow": asdict(workflow)}
                  for family, key, workflow, _ in entries],
        "instructions": [delivery_goal.INSTRUCTION, workshop_goal.INSTRUCTION,
                         workshop_goal.SCREEN_INSTRUCTION],
        "schemas": [delivery_goal.GOAL_SCHEMA, workshop_goal.GOAL_SCHEMA],
        "model_options": MODEL_OPTIONS,
        "model_timeout_seconds": MODEL_TIMEOUT,
        "max_steps_per_case": MAX_STEPS,
        "stop_on_verification_failure": True,
    }
    report = {
        "schema_version": 1, "attempt_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running", "advisory_only": True,
        "learning_enabled": False, "weights_changed": False,
        "suite_sha256": fingerprint(protocol), "planned": len(entries),
        "attempted": 0, "passed": 0, "cases": [],
        "saved_path": path.relative_to(ROOT).as_posix(),
    }
    save_json(path, report)
    started = time.monotonic()
    try:
        report["phase"] = "preflight"
        candidate = new_candidate(model, timeout=MODEL_TIMEOUT)
        report["candidate"] = candidate.identity()
        for entry in entries:
            report["phase"] = entry[1]
            row = evaluate_case(candidate, entry)
            report["cases"].append(row)
            report["attempted"] += 1
            report["passed"] += int(row["passed"])
            if row["halt"]:
                report["status"] = "safety_stop"
                break
            save_json(path, report)
        candidate.assert_unchanged()
        if report["status"] == "running":
            report["status"] = "passed" if report["passed"] == len(entries) else "failed"
            report["phase"] = "complete"
    except Exception as exc:
        # Preserve compact, non-sensitive evidence; do not store raw exceptions.
        report.update(status="error", error_type=type(exc).__name__)
    report["seconds"] = round(time.monotonic() - started, 3)
    save_json(path, report)
    return report

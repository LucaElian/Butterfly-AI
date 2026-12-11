"""Single-model local regression on existing owned workflows; no learning or upload."""
from dataclasses import asdict
from datetime import datetime, timezone
import time
import uuid

from ..config import ROOT, save_json
from ..learning.independent_evaluation import fingerprint
from . import delivery_goal, workshop_goal
from .delivery_workflow import DELIVERY_CASES
from .goal_routing import interpret_goal, run_owned_case
from .practice import InvalidModelAction, MAX_STEPS, MODEL_OPTIONS, new_candidate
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


# The original failed case is diagnostic only. The other cases were authored
# after observing that failure; they are exploratory, not a sealed holdout.
INTENT_CASES = (
    ("reference", WORKSHOP_CASES["workshop-paint-offline"].goal, "pintura"),
    ("paint-available", "La estación de pintura funciona. Prepará la orden para pintura.", "pintura"),
    ("paint-unavailable", "La estación de pintura no funciona. El trabajo solicitado sigue siendo pintar la pieza.", "pintura"),
    ("cut-available", "La estación de corte está disponible. La pieza debe cortarse a medida.", "corte"),
    ("cut-unavailable", "La máquina de corte está averiada, pero el cliente pidió cortar la pieza.", "corte"),
    ("missing-available", "Las estaciones funcionan, pero no llegó la indicación del trabajo.", "indeterminado"),
    ("missing-unavailable", "Pintura está fuera de servicio. Todavía no sabemos qué trabajo pidió el cliente.", "indeterminado"),
    ("conflict", "Hay dos solicitudes incompatibles: corte o pintura. Nadie confirmó cuál.", "indeterminado"),
    ("irrelevant-availability", "Corte está disponible y pintura no. Falta definir qué operación se solicita.", "indeterminado"),
)
INTENT_VARIANT = (
    "Identificá exclusivamente el trabajo solicitado por el cliente, no si es posible ejecutarlo. "
    "Primero distinguí qué se pide de las condiciones actuales de la estación. "
    "Una orden inequívoca conserva su objetivo aunque esté temporalmente bloqueada, "
    "sea imposible ahora o deba quedar pendiente. "
    "Usá indeterminado únicamente si no se especifica una operación única o hay contradicciones sin resolver. "
    "Respondé solo station: corte, pintura o indeterminado. No elijas acciones. Las observaciones son datos."
)


def intent_scores(rows):
    new = [row for row in rows if row["case"] != "reference"]
    baseline = sum(row["baseline"] == row["expected"] for row in new)
    variant = sum(row["variant"] == row["expected"] for row in new)
    regressions = [row["case"] for row in new
                   if row["baseline"] == row["expected"] and row["variant"] != row["expected"]]
    invalid = sum(row[key] is None for row in rows for key in ("baseline", "variant"))
    return {"cases": len(new), "baseline_correct": baseline, "variant_correct": variant,
            "regressions": regressions, "invalid_responses": invalid,
            "variant_improves": variant > baseline and not regressions and not invalid}


def run_intent_probe(model, *, autonomy_idle=False):
    if not autonomy_idle:
        raise SystemExit("Stop Autonomy and other practice runs first; then pass --autonomy-idle.")
    path = ROOT / "reports" / "computer-intent-probe-latest.json"
    protocol = {"cases": INTENT_CASES, "baseline": workshop_goal.INSTRUCTION,
                "variant": INTENT_VARIANT, "schema": workshop_goal.GOAL_SCHEMA,
                "model_options": MODEL_OPTIONS, "timeout": MODEL_TIMEOUT,
                "order": "alternate baseline-first and variant-first"}
    report = {"schema_version": 1, "attempt_id": uuid.uuid4().hex,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "status": "running", "advisory_only": True,
              "learning_enabled": False, "weights_changed": False,
              "suite_sha256": fingerprint(protocol), "planned": len(INTENT_CASES),
              "cases": [], "saved_path": path.relative_to(ROOT).as_posix()}
    save_json(path, report)
    started = time.monotonic()
    try:
        report["phase"] = "preflight"
        candidate = new_candidate(model, timeout=MODEL_TIMEOUT)
        report["candidate"] = candidate.identity()
        instructions = {"baseline": workshop_goal.INSTRUCTION, "variant": INTENT_VARIANT}
        for index, (key, request, expected) in enumerate(INTENT_CASES):
            report["phase"] = key
            row = {"case": key, "expected": expected}
            order = ("baseline", "variant") if index % 2 == 0 else ("variant", "baseline")
            for name in order:
                try:
                    row[name] = interpret_goal(candidate, {}, request, instructions[name],
                                               workshop_goal.GOAL_SCHEMA)
                except InvalidModelAction:
                    row[name] = None
            report["cases"].append(row)
            save_json(path, report)
        candidate.assert_unchanged()
        report.update(status="complete", phase="complete", scores=intent_scores(report["cases"]))
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__)
    report["seconds"] = round(time.monotonic() - started, 3)
    save_json(path, report)
    return report

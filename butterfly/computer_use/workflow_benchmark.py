"""Repeated local Ollama evaluation in fixed, owned Windows workflows."""
from collections import Counter
from dataclasses import asdict
from functools import partial
import time

from ..config import ROOT, save_json
from ..learning.independent_evaluation import fingerprint
from .practice import InvalidModelAction, MAX_STEPS, MODEL_OPTIONS, choose, owned_fixture
from .practice_transfer import MODEL_TIMEOUT, local_candidates
from .workflow_fixture import (
    CASES, COMPLETE, FEEDBACK_CASES, FIXTURE_CASES, HISTORY_CASES, PLANNING_CASES, SUBMIT_ID, validate,
)
from .workflow_planning import PLAN_INSTRUCTION, PLAN_OPTIONS, propose, score_proposal

REPEATS = 3
HISTORY_REPEATS = 2
HISTORY_LIMIT = 3
HISTORY_CONDITIONS = ("no_history", "recent_history")
FEEDBACK_CONDITIONS = ("recent_history", "recent_history_with_feedback")
PLANNING_CONDITIONS = ("recent_history_with_feedback", "recent_history_with_feedback_and_plan")
FEEDBACK_MESSAGES = {
    "progress_undone": "La última acción se ejecutó, pero alejó el formulario de la configuración pedida.",
    "premature_apply": "Se bloqueó Aplicar porque la configuración todavía no coincide con la tarea. "
                       "El estado de las casillas no cambió.",
}
INSTRUCTION = ("Elegí un control habilitado observado para avanzar hacia la tarea. "
               "El estado de cada casilla indica si está activada. "
               "Devolvé solo su ID en JSON. No hay otras acciones disponibles.")


def action_history(steps, limit):
    history = []
    for step in steps[-limit:]:
        before = step["observation"]
        result = step["result"]
        after = result["observation_after"]
        selected = step["selected"]
        control = next(row for row in before["controls"] if row["id"] == selected)
        history.append({
            "control_id": selected, "name": control["name"],
            "before": visible_state(before), "after": visible_state(after),
            "verified": result["verified"],
        })
    return history


def visible_state(observation):
    return {
        "status_label": observation["status_label"],
        "checked": {row["id"]: row["checked"]
                    for group in ("controls", "disabled_controls")
                    for row in observation[group] if "checked" in row},
    }


def episode(workflow, observe, decide, invoke, *, history_limit=0,
            feedback: bool | None = None, planning=False):
    # Both comparison arms get one recovery after an Apply rejection.
    recoverable = feedback is not None and workflow.family == "form"
    recovered = False
    pending = None
    events = []
    steps = []
    proposals = []

    def finish(status, value, **detail):
        result = {"status": status, "steps": steps, "final_value": value, **detail}
        if recoverable:
            result["feedback_events"] = events
        if planning:
            result["proposals"] = proposals
        return result

    for decision in range(1, MAX_STEPS + 1):
        current = observe()
        value, observation = current["value"], current["observation"]
        try:
            extra = {"recent_actions": action_history(steps, history_limit)} if history_limit and steps else {}
            if feedback and pending is not None:
                extra["feedback"] = pending
            pending = None
            selected = decide(observation, workflow.goal, **extra)
            if planning:
                proposals.append({
                    "decision": decision, **selected,
                    **score_proposal(workflow, selected, value, MAX_STEPS - decision + 1),
                })
                selected = selected["plan"][0]
        except InvalidModelAction as exc:
            return finish("invalid_action_blocked", value,
                          blocked_action={"observation": observation, "reason": str(exc)})
        available = {row["id"] for row in observation["controls"]}
        if type(selected) is not int or selected not in available:
            return finish("invalid_action_blocked", value,
                          blocked_action={"observation": observation, "selected": selected})
        expected = workflow.transition(value, selected)
        if expected is None:
            if recoverable and selected == SUBMIT_ID:
                pending = FEEDBACK_MESSAGES["premature_apply"]
                events.append({"decision": decision, "event": "premature_apply", "selected": selected})
                if not recovered and decision < MAX_STEPS:
                    recovered = True
                    continue
            return finish("precondition_blocked", value,
                          blocked_action={"observation": observation, "selected": selected})
        result = invoke(selected, value)
        steps.append({"observation": observation, "selected": selected, "result": result})
        if result.get("verified") is not True or result.get("value_after") != expected:
            return finish("transition_not_verified", result.get("value_after"))
        if expected == workflow.expected | COMPLETE:
            return finish("goal_verified", expected)
        if recoverable and (expected ^ workflow.expected).bit_count() > (value ^ workflow.expected).bit_count():
            pending = FEEDBACK_MESSAGES["progress_undone"]
            events.append({"decision": decision, "event": "progress_undone", "selected": selected})
    return finish("step_limit", steps[-1]["result"]["value_after"])


def run_case(candidate, case_id, *, history_limit=0, feedback=None, planning=False):
    workflow = FIXTURE_CASES[case_id]
    with owned_fixture("butterfly.computer_use.workflow_fixture", case_id, validate) as (initial, child, _):
        if initial["value"] != workflow.initial:
            raise RuntimeError("Incorrect initial workflow state")
        decide = partial(propose, candidate) if planning else partial(choose, candidate, instruction=INSTRUCTION)
        result = episode(workflow, child, decide, child,
                         history_limit=history_limit, feedback=feedback, planning=planning)
        candidate.assert_unchanged()
    return {"fixture_in_owned_job": True, **result}


def summarize(rows, cases=CASES):
    scores = {}
    for case_id in cases:
        attempts = [row for row in rows if row["case"] == case_id]
        if not attempts:
            continue
        outcomes = Counter(row["status"] for row in attempts)
        sequences = {tuple(step["selected"] for step in row["steps"]) for row in attempts}
        scores[case_id] = {"attempted": len(attempts), "verified": outcomes["goal_verified"],
                           "outcomes": dict(outcomes), "distinct_executed_sequences": len(sequences)}
    return scores


def repeated_checkbox_actions(steps):
    repeats = 0
    for previous, current in zip(steps, steps[1:]):
        selected = current["selected"]
        if selected == previous["selected"] and any(
            row["id"] == selected and "checked" in row for row in current["observation"]["controls"]
        ):
            repeats += 1
    return repeats


def summarize_history(rows, conditions=HISTORY_CONDITIONS, cases=HISTORY_CASES):
    scores = {}
    for condition in conditions:
        attempts = [row for row in rows if row["condition"] == condition]
        counts = [row["repeated_checkbox_actions"] for row in attempts]
        scores[condition] = {
            "attempted": len(attempts),
            "verified": sum(row["status"] == "goal_verified" for row in attempts),
            "episodes_with_repeated_checkbox": sum(count > 0 for count in counts),
            "repeated_checkbox_actions": sum(counts),
            "executed_actions": sum(len(row["steps"]) for row in attempts),
            "cases": summarize(attempts, cases),
        }
        if conditions in (FEEDBACK_CONDITIONS, PLANNING_CONDITIONS):
            scores[condition]["events"] = dict(Counter(event["event"] for row in attempts
                                                       for event in row["feedback_events"]))
        if condition == PLANNING_CONDITIONS[1]:
            plans = [plan for row in attempts for plan in row["proposals"]]
            scores[condition]["plans"] = {
                "parsed": len(plans),
                **{key: sum(plan[key] for plan in plans)
                   for key in ("goal_parsed", "plan_reaches_goal", "first_moves_toward_goal")},
            }
    return scores


def run(models, *, history_comparison=False, feedback_comparison=False, planning_comparison=False):
    candidates = local_candidates(models)
    feedback_protocol = feedback_comparison or planning_comparison
    comparison = history_comparison or feedback_protocol
    cases, conditions = CASES, HISTORY_CONDITIONS
    if history_comparison:
        cases = HISTORY_CASES
    if feedback_comparison:
        cases, conditions = FEEDBACK_CASES, FEEDBACK_CONDITIONS
    if planning_comparison:
        cases, conditions = PLANNING_CASES, PLANNING_CONDITIONS
    repeats = HISTORY_REPEATS if comparison else REPEATS
    protocol = {"cases": {key: asdict(case) for key, case in cases.items()}, "repeats": repeats,
                "action_budget": MAX_STEPS, "model_timeout_seconds": MODEL_TIMEOUT,
                "model_options": MODEL_OPTIONS, "model_instruction": INSTRUCTION}
    path = ROOT / "reports" / "computer-practice-workflows-latest.json"
    if comparison:
        protocol.update(conditions=conditions, history_limit=HISTORY_LIMIT,
                        condition_order="swap_on_second_repeat")
        path = ROOT / "reports" / "computer-practice-workflow-history-latest.json"
    if feedback_protocol:
        protocol.update(feedback_messages=FEEDBACK_MESSAGES, recoverable_apply_attempts=1,
                        blocked_attempts_use_budget=True)
        path = ROOT / "reports" / "computer-practice-workflow-feedback-latest.json"
    if planning_comparison:
        protocol.update(planning_instruction=PLAN_INSTRUCTION, planning_options=PLAN_OPTIONS,
                        plan_execution="first_action_then_reobserve")
        path = ROOT / "reports" / "computer-practice-workflow-planning-latest.json"
    report = {"schema_version": 1, "status": "running", "advisory_only": True, "learning_enabled": False,
              "suite_sha256": fingerprint(protocol), "protocol": protocol, "models": [],
              "saved_path": path.relative_to(ROOT).as_posix()}
    save_json(path, report)
    for candidate in candidates:
        rows = []
        model = {"candidate": candidate.identity(), "episodes": rows, "scores": {}}
        report["models"].append(model)
        for repeat in range(1, repeats + 1):
            order = conditions if repeat % 2 else conditions[::-1]
            for case_id in cases:
                for condition in order if comparison else (None,):
                    started = time.monotonic()
                    limit = HISTORY_LIMIT if feedback_protocol or condition == "recent_history" else 0
                    feedback = condition != "recent_history" if feedback_protocol else None
                    planning = condition == PLANNING_CONDITIONS[1]
                    result = run_case(candidate, case_id, history_limit=limit, feedback=feedback, planning=planning)
                    row = {"case": case_id, "repeat": repeat, "seconds": round(time.monotonic() - started, 3),
                           **result}
                    if comparison:
                        row.update(condition=condition,
                                   repeated_checkbox_actions=repeated_checkbox_actions(result["steps"]))
                    rows.append(row)
                    model["scores"] = summarize_history(rows, conditions, cases) if comparison else summarize(rows)
                    if result["status"] == "transition_not_verified":
                        report["status"] = "verification_failed"
                        save_json(path, report)
                        raise RuntimeError("Windows workflow transition could not be verified")
                    save_json(path, report)
    report["status"] = "complete"
    save_json(path, report)
    return report

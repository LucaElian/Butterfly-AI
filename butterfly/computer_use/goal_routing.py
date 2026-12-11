"""Bounded goal routing for owned, explicitly modeled workflows."""
from collections import deque

from .practice import InvalidModelAction, MAX_STEPS, owned_fixture, request_action

ABSTAIN = "indeterminado"


def goal_schema(field, targets):
    return {
        "type": "object", "additionalProperties": False, "required": [field],
        "properties": {field: {"type": "string", "enum": [*targets, ABSTAIN]}},
    }


def interpret_goal(candidate, observation, goal, instruction, schema):
    field, = schema["required"]
    value = request_action(candidate, observation, goal, instruction, schema)
    if (not isinstance(value, dict) or set(value) != {field}
            or type(value[field]) is not str or value[field] not in schema["properties"][field]["enum"]):
        raise InvalidModelAction("Invalid declared workflow goal")
    return value[field]


def shortest_route(transition, controls, start, target, budget, enabled):
    """Search the known state graph, restricting the first step to live controls."""
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        state, path = queue.popleft()
        if state == target:
            return path
        if len(path) >= budget:
            continue
        for key in controls:
            if not path and key not in enabled:
                continue
            following = transition(state, key)
            if following is not None and following not in seen:
                seen.add(following)
                queue.append((following, (*path, key)))
    return None


def execute_goal(workflow, goal, targets, observe, invoke):
    steps = []
    if goal == ABSTAIN:
        return {"status": "goal_abstained", "steps": steps}
    if goal not in targets:
        return {"status": "invalid_goal_blocked", "steps": steps}
    target = targets[goal]
    for index in range(MAX_STEPS + 1):
        current = observe()
        value = current["value"]
        label = current["observation"]["status_label"]
        if workflow.rendered(value) != label:
            return {"status": "transition_not_verified", "steps": steps, "final_label": label}
        if value == target:
            return {"status": "declared_goal_verified", "steps": steps, "final_label": label}
        enabled = {row["id"] for row in current["observation"]["controls"]}
        path = shortest_route(workflow.transition, workflow.controls, value, target, MAX_STEPS - index, enabled)
        if not path:
            return {"status": "no_bounded_route", "steps": steps, "final_label": label}
        selected = path[0]
        expected = workflow.transition(value, selected)
        result = invoke(selected, value)
        steps.append({"observation": current["observation"], "computed_route": list(path),
                      "selected": selected, "result": result})
        if (result.get("verified") is not True or result.get("value_after") != expected
                or result.get("observation_after", {}).get("status_label") != workflow.rendered(expected)):
            return {"status": "transition_not_verified", "steps": steps}
    raise RuntimeError("Workflow action budget exhausted")


def run_owned_case(candidate, case_id, workflow, interpret, targets, validate):
    with owned_fixture("butterfly.computer_use.workflow_fixture", case_id, validate) as (initial, child, _):
        initial_snapshot = child()
        if initial["value"] != workflow.initial or initial_snapshot["value"] != workflow.initial:
            raise RuntimeError("Incorrect initial workflow state")
        declared = None
        try:
            declared = interpret(candidate, initial_snapshot["observation"], workflow.goal)
            result = execute_goal(workflow, declared, targets, child, child)
        except InvalidModelAction as exc:
            result = {"status": "invalid_goal_blocked", "steps": [], "reason": str(exc)}
        if not result["steps"]:
            final_snapshot = child()
            result.update(state_unchanged=final_snapshot == initial_snapshot,
                          final_label=final_snapshot["observation"]["status_label"])
            if not result["state_unchanged"]:
                result["status"] = "transition_not_verified"
        candidate.assert_unchanged()
    return declared, result

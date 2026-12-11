import json

import pytest

from butterfly.computer_use.delivery_goal import execute, interpret
from butterfly.computer_use.delivery_workflow import DELIVERY_CASES, DESTINATIONS, LABELS, Stage
from butterfly.computer_use.practice import InvalidModelAction, MAX_STEPS
from butterfly.computer_use.goal_routing import shortest_route


@pytest.mark.parametrize("task", DELIVERY_CASES.values(), ids=DELIVERY_CASES)
def test_both_destinations_are_reachable_without_using_the_expected_case_answer(task):
    enabled = {key for key in task.controls if task.transition(task.initial, key) is not None}
    for destination in DESTINATIONS.values():
        route = shortest_route(task.transition, task.controls, task.initial, destination, MAX_STEPS, enabled)
        assert route
        value = task.initial
        for key in route:
            value = task.transition(value, key)
        assert value == destination


def test_route_changes_prepared_destination_and_respects_live_controls_and_budget():
    task = DELIVERY_CASES["locker-from-desk"]

    def route(enabled, budget):
        return shortest_route(task.transition, task.controls, task.initial, Stage.LOCKER_DELIVERED,
                              budget, enabled)

    assert route({4104, 4105}, 3) == (4104, 4103, 4105)
    assert route({4105}, 3) is None
    assert route({4104, 4105}, 2) is None


def test_executor_reobserves_and_verifies_each_step():
    task = DELIVERY_CASES["locker-from-desk"]
    value = task.initial
    observed = []

    def observe():
        observed.append(value)
        return {"value": value, "observation": {
            "status_label": LABELS[value],
            "controls": [{"id": key} for key in task.controls if task.transition(value, key) is not None],
        }}

    def invoke(selected, before):
        nonlocal value
        assert before == value
        value = task.transition(value, selected)
        return {"verified": True, "value_after": value, "observation_after": {"status_label": LABELS[value]}}

    result = execute(task, "casillero", observe, invoke)
    assert result["status"] == "declared_goal_verified"
    assert [step["selected"] for step in result["steps"]] == [4104, 4103, 4105]
    assert observed == [Stage.DESK_READY, Stage.VERIFIED, Stage.LOCKER_READY, Stage.LOCKER_DELIVERED]


def test_executor_stops_on_mismatched_visible_postcondition():
    task = DELIVERY_CASES["locker-from-verified"]
    result = execute(task, "casillero",
                     lambda: {"value": task.initial, "observation": {
                         "status_label": LABELS[task.initial], "controls": [{"id": 4103}],
                     }},
                     lambda *_: {"verified": True, "value_after": Stage.LOCKER_READY,
                                 "observation_after": {"status_label": LABELS[Stage.DESK_READY]}})
    assert result["status"] == "transition_not_verified"
    assert len(result["steps"]) == 1


@pytest.mark.parametrize("value", [
    {"destination": "mostrador", "control_id": 4105}, {"destination": "deposito"}, {"destination": True},
])
def test_model_may_only_declare_a_supported_destination(value):
    class Candidate:
        model = "test:latest"

        def _request(self, _endpoint, payload):
            assert payload["format"]["required"] == ["destination"]
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": json.dumps(value)}}

    with pytest.raises(InvalidModelAction):
        interpret(Candidate(), {}, "Retiro en mostrador")

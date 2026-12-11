import json

import pytest

from butterfly.computer_use.practice import InvalidModelAction
from butterfly.computer_use.workflow_benchmark import episode
from butterfly.computer_use.workflow_fixture import PLANNING_CASES, SUBMIT_ID
from butterfly.computer_use.workflow_planning import propose, score_proposal


TASK = PLANNING_CASES["form-receipts"]
DESIRED = {"1001": False, "1002": True, "1003": True}
VALID_PLAN = {"desired_checked": DESIRED, "plan": [1003, SUBMIT_ID]}


def observation(state):
    rows = [{"id": key, "name": name, **(
        {"checked": bool(state & (1 << (key - 1001)))} if key != SUBMIT_ID else {}
    )} for key, name in TASK.controls.items()]
    return {"status_label": TASK.rendered(state), "controls": rows, "disabled_controls": []}


class Candidate:
    model = "test:latest"

    def __init__(self, output):
        self.output = output

    def _request(self, endpoint, payload):
        self.request = payload
        return {"model": self.model, "done": True, "done_reason": "stop",
                "message": {"content": json.dumps(self.output)}}


def test_model_plan_receives_only_observation_and_user_goal():
    candidate = Candidate(VALID_PLAN)
    observed = observation(TASK.initial)
    assert propose(candidate, observed, TASK.goal) == VALID_PLAN
    assert json.loads(candidate.request["messages"][1]["content"]) == {
        "observation": observed, "target": TASK.goal,
    }
    assert candidate.request["format"]["properties"]["plan"]["items"]["enum"] == list(TASK.controls)


@pytest.mark.parametrize("response", [
    {"desired_checked": DESIRED, "plan": []},
    {"desired_checked": DESIRED, "plan": [True]},
    {"desired_checked": DESIRED, "plan": [1003, 5000]},
    {"desired_checked": DESIRED, "plan": [1003] * 6},
    {"desired_checked": {"1001": False, "1002": True, "1003": 1}, "plan": [1003]},
    {"desired_checked": {"1001": False}, "plan": [1003]},
])
def test_malformed_plan_is_rejected(response):
    with pytest.raises(InvalidModelAction):
        propose(Candidate(response), observation(TASK.initial), TASK.goal)


def test_plan_metrics_distinguish_understanding_from_reaching_goal():
    assert score_proposal(TASK, VALID_PLAN, TASK.initial, 2) == {
        "goal_parsed": True, "plan_reaches_goal": True, "first_moves_toward_goal": True,
    }
    assert score_proposal(TASK, VALID_PLAN, TASK.initial, 1)["plan_reaches_goal"] is False
    premature = {"desired_checked": DESIRED, "plan": [SUBMIT_ID, 1003]}
    assert score_proposal(TASK, premature, TASK.initial, 5) == {
        "goal_parsed": True, "plan_reaches_goal": False, "first_moves_toward_goal": False,
    }


def test_plan_must_be_reconsidered_after_verified_first_action():
    value = TASK.initial
    invoked = []
    observed = []

    def observe():
        return {"value": value, "observation": observation(value)}

    def decide(obs, _goal, **_context):
        observed.append(obs)
        return VALID_PLAN if len(observed) == 1 else {"desired_checked": DESIRED, "plan": [SUBMIT_ID]}

    def invoke(selected, state):
        nonlocal value
        invoked.append(selected)
        value = TASK.transition(state, selected)
        return {"verified": True, "value_after": value, "observation_after": observation(value)}

    result = episode(TASK, observe, decide, invoke, history_limit=3, feedback=True, planning=True)
    assert result["status"] == "goal_verified"
    assert [plan["decision"] for plan in result["proposals"]] == [1, 2]
    assert invoked == [1003, SUBMIT_ID]
    assert observed[1]["controls"][2]["checked"] is True


def test_premature_apply_in_plan_keeps_action_gate():
    proposal = {"desired_checked": DESIRED, "plan": [SUBMIT_ID, 1003, SUBMIT_ID]}
    result = episode(TASK, lambda: {"value": TASK.initial, "observation": observation(TASK.initial)},
                     lambda *_args, **_kwargs: proposal, lambda *_: pytest.fail("unexpected dispatch"),
                     feedback=True, planning=True)
    assert result["status"] == "precondition_blocked"
    assert result["steps"] == []
    assert len(result["proposals"]) == 2

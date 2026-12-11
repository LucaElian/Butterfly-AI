import json

import pytest

from butterfly.computer_use.practice import MAX_STEPS, choose
from butterfly.computer_use.workflow_benchmark import (
    FEEDBACK_MESSAGES, episode, repeated_checkbox_actions, summarize, summarize_history,
)
from butterfly.computer_use.workflow_fixture import CASES, COMPLETE, FIXTURE_CASES, SUBMIT_ID


@pytest.mark.parametrize("workflow", FIXTURE_CASES.values(), ids=FIXTURE_CASES)
def test_each_workflow_reaches_exact_goal_within_budget(workflow):
    reachable = {workflow.initial}
    for _ in range(MAX_STEPS):
        reachable |= {following for value in reachable for key in workflow.controls
                      if (following := workflow.transition(value, key)) is not None}
    assert {value for value in reachable if value & COMPLETE} == {workflow.expected | COMPLETE}


def test_order_rejects_skips_and_repeated_stages():
    workflow = CASES["order-pending"]
    assert workflow.transition(0, 1002) is None
    assert workflow.transition(0, SUBMIT_ID) is None
    assert workflow.transition(0, 1001) == 1
    assert workflow.transition(1, 1001) is None
    assert workflow.transition(3, 1003) == 7
    assert workflow.transition(7, SUBMIT_ID) == 15
    assert workflow.transition(15, SUBMIT_ID) is None


def test_invalid_submission_is_logged_without_dispatch():
    workflow = CASES["form-export"]
    observation = {"controls": [{"id": SUBMIT_ID}]}
    result = episode(workflow, lambda: {"value": workflow.initial, "observation": observation},
                     lambda *_: SUBMIT_ID, lambda *_: pytest.fail("unexpected dispatch"))
    assert result["status"] == "precondition_blocked"
    assert result["final_value"] == workflow.initial
    assert result["steps"] == []


def test_loop_requires_verification_before_marking_goal():
    workflow = CASES["order-packed"]
    result = episode(workflow, lambda: {"value": 7, "observation": {"controls": [{"id": SUBMIT_ID}]}},
                     lambda *_: SUBMIT_ID, lambda *_: {"verified": False, "value_after": 15})
    assert result["status"] == "transition_not_verified"


def test_report_distinguishes_repeated_outcomes_and_sequences():
    rows = [
        {"case": "form-export", "status": "goal_verified", "steps": [{"selected": 1001}]},
        {"case": "form-export", "status": "goal_verified", "steps": [{"selected": 1002}]},
        {"case": "form-export", "status": "precondition_blocked", "steps": []},
    ]
    assert summarize(rows)["form-export"] == {
        "attempted": 3, "verified": 2, "distinct_executed_sequences": 3,
        "outcomes": {"goal_verified": 2, "precondition_blocked": 1},
    }


@pytest.mark.parametrize("limit", [0, 1])
def test_recent_history_contains_only_bounded_verified_actions_from_episode(limit):
    workflow = FIXTURE_CASES["form-agenda"]
    value = workflow.initial
    received = []
    selections = iter([1001, 1003, SUBMIT_ID])

    def observe():
        controls = [{"id": key, "name": name, **(
            {"checked": bool(value & (1 << (key - 1001)))} if key != SUBMIT_ID else {}
        )} for key, name in workflow.controls.items()]
        return {"value": value, "observation": {"status_label": workflow.rendered(value),
                                                "controls": controls, "disabled_controls": []}}

    def decide(_observation, _goal, **extra):
        received.append(extra.get("recent_actions"))
        return next(selections)

    def invoke(selected, before):
        nonlocal value
        value = workflow.transition(before, selected)
        return {"verified": True, "value_after": value, "observation_after": observe()["observation"]}

    result = episode(workflow, observe, decide, invoke, history_limit=limit)
    assert result["status"] == "goal_verified"
    assert received[0] is None
    if limit:
        assert [[row["control_id"] for row in history] for history in received[1:]] == [[1001], [1003]]
        event = received[1][0]
        assert event["verified"] is True
        assert event["before"]["checked"][1001] is True
        assert event["after"]["checked"][1001] is False
    else:
        assert received == [None, None, None]


def test_history_keeps_action_schema_identical_and_out_of_system_prompt():
    class Candidate:
        model = "test:latest"

        def _request(self, endpoint, payload):
            requests.append(payload)
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": '{"control_id": 1001}'}}

    requests = []
    obs = {"controls": [{"id": 1001}]}
    history = [{"control_id": 1001, "verified": True}]
    assert choose(Candidate(), obs, "goal") == choose(Candidate(), obs, "goal", recent_actions=history)
    baseline, intervention = requests
    assert baseline["format"] == intervention["format"]
    assert baseline["messages"][0] == intervention["messages"][0]
    assert baseline["options"] == intervention["options"]
    assert json.loads(baseline["messages"][1]["content"]) == {"observation": obs, "target": "goal"}
    assert json.loads(intervention["messages"][1]["content"])["recent_actions"] == history


def test_history_metrics_count_only_consecutive_checkbox_repeats():
    controls = [{"id": 1001, "checked": True}, {"id": SUBMIT_ID}]
    steps = [{"selected": key, "observation": {"controls": controls}}
             for key in (1001, 1001, SUBMIT_ID, SUBMIT_ID, 1001)]
    assert repeated_checkbox_actions(steps) == 1
    report = summarize_history([
        {"case": "form-digest", "condition": "no_history", "status": "step_limit",
         "steps": steps, "repeated_checkbox_actions": 1},
        {"case": "form-digest", "condition": "recent_history", "status": "goal_verified",
         "steps": steps[:1], "repeated_checkbox_actions": 0},
    ])
    assert report["no_history"]["episodes_with_repeated_checkbox"] == 1
    assert report["recent_history"]["verified"] == 1
    assert report["recent_history"]["repeated_checkbox_actions"] == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_feedback_uses_only_verified_regressions_and_never_dispatches_blocked_apply(enabled):
    workflow = FIXTURE_CASES["form-reminders"]
    value = workflow.initial
    received = []
    dispatched = []
    selections = iter([1002, SUBMIT_ID, 1002, 1001, SUBMIT_ID])

    def observe():
        controls = [{"id": key, "name": name, **(
            {"checked": bool(value & (1 << (key - 1001)))} if key != SUBMIT_ID else {}
        )} for key, name in workflow.controls.items()]
        return {"value": value, "observation": {"status_label": workflow.rendered(value),
                                                "controls": controls, "disabled_controls": []}}

    def decide(_observation, _goal, **extra):
        received.append(extra)
        return next(selections)

    def invoke(selected, before):
        nonlocal value
        dispatched.append(selected)
        value = workflow.transition(before, selected)
        return {"verified": True, "value_after": value, "observation_after": observe()["observation"]}

    result = episode(workflow, observe, decide, invoke, history_limit=3, feedback=enabled)
    assert result["status"] == "goal_verified"
    assert dispatched == [1002, 1002, 1001, SUBMIT_ID]
    assert [(row["decision"], row["event"]) for row in result["feedback_events"]] == [
        (1, "progress_undone"), (2, "premature_apply"),
    ]
    assert received[1]["recent_actions"] == received[2]["recent_actions"]
    assert [context.get("feedback") for context in received] == (
        [None, FEEDBACK_MESSAGES["progress_undone"], FEEDBACK_MESSAGES["premature_apply"], None, None]
        if enabled else [None] * MAX_STEPS
    )


def test_second_premature_apply_stops_without_dispatch():
    workflow = FIXTURE_CASES["form-reminders"]
    obs = {"controls": [{"id": SUBMIT_ID}]}
    calls = []

    def decide(*_args, **extra):
        calls.append(extra)
        return SUBMIT_ID

    result = episode(workflow, lambda: {"value": workflow.initial, "observation": obs},
                     decide, lambda *_: pytest.fail("unexpected dispatch"), feedback=True)
    assert result["status"] == "precondition_blocked"
    assert result["steps"] == []
    assert calls == [{}, {"feedback": FEEDBACK_MESSAGES["premature_apply"]}]


def test_fifth_decision_cannot_retry_premature_apply():
    workflow = FIXTURE_CASES["form-reminders"]
    value = workflow.initial
    selections = iter([1003, 1003, 1003, 1003, SUBMIT_ID])

    def observe():
        return {"value": value, "observation": {"controls": [{"id": 1003}, {"id": SUBMIT_ID}]}}

    def invoke(selected, before):
        nonlocal value
        value = workflow.transition(before, selected)
        return {"verified": True, "value_after": value}

    result = episode(workflow, observe, lambda *_args, **_extra: next(selections), invoke, feedback=True)
    assert result["status"] == "precondition_blocked"
    assert len(result["steps"]) == 4
    assert result["feedback_events"][-1]["decision"] == MAX_STEPS

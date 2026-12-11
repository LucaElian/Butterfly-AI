from dataclasses import asdict
import json

import pytest

from butterfly.computer_use.practice import InvalidModelAction, MAX_STEPS, PracticeTask, execute_episode
from butterfly.computer_use.practice_transfer import CASES, summarize


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_transfer_task_round_trips_and_has_a_solution_within_budget(case):
    task = case.task
    assert PracticeTask.from_json(json.dumps(asdict(task))) == task
    reachable = {task.initial}
    for _ in range(MAX_STEPS):
        reachable |= {count + delta for count in reachable for _, delta in task.controls
                      if count + delta <= task.target}
    assert task.target in reachable


@pytest.mark.parametrize("fields", [
    {"target": 6}, {"initial": 3}, {"initial": True},
    {"controls": ((1003, 1), (1004, 2))}, {"controls": ((1001, 3), (1001, 1))},
    {"controls": ((1001, 1), (1002, -1))}, {"controls": ((1001, 0), (1002, 2))},
    {"controls": ((1001, 1), (65536, 2))},
])
def test_fixture_variants_preserve_bounds(fields):
    with pytest.raises(ValueError):
        PracticeTask(**({"target": 3} | fields))


def test_loop_applies_current_mapping_and_records_overshoot_without_invoking():
    task = PracticeTask(4, initial=1, controls=((2213, 2), (2110, 1)))
    seen = []

    def observe():
        return {"count": task.initial + sum(seen), "controls": [{"id": key} for key, _ in task.controls]}

    def invoke(selected, count, target):
        delta = task.buttons()[selected][1]
        seen.append(delta)
        return {"verified": True, "count_after": count + delta}

    result = execute_episode(observe, lambda *_: 2213, invoke, task.target, buttons=task.buttons())
    assert seen == [2]
    assert result["status"] == "overshoot_blocked"
    assert result["blocked_action"]["selected"] == 2213
    assert result["blocked_action"]["observation"]["count"] == result["final_count"] == 3


def test_invalid_model_response_records_failure_and_keeps_earlier_evidence():
    def decide(obs, _target):
        if obs["count"] == 2:
            raise InvalidModelAction("Invalid action JSON")
        return 1002

    observations = iter({"count": count, "controls": [{"id": 1002}]} for count in (0, 2))
    result = execute_episode(lambda: next(observations), decide,
                             lambda *_: {"verified": True, "count_after": 2}, 3)
    assert result["status"] == "invalid_action_blocked"
    assert len(result["steps"]) == 1
    assert result["final_count"] == 2


def test_scores_keep_reference_separate_and_count_blocked_attempts():
    scores = summarize([
        {"group": "reference", "status": "goal_verified"},
        {"group": "control_mapping", "status": "goal_verified"},
        {"group": "initial_state", "status": "overshoot_blocked"},
        {"group": "action_effects", "status": "invalid_action_blocked"},
    ])
    assert scores["reference"]["verified"] == 1
    assert scores["unseen"] == {"attempted": 3, "verified": 1, "outcomes": {
        "goal_verified": 1, "overshoot_blocked": 1, "invalid_action_blocked": 1,
    }}

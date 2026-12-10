from butterfly.computer_use.practice import execute_episode


def environment():
    state = {"count": 0, "calls": []}
    def observe():
        return {"count": state["count"], "controls": [{"id": 1001}, {"id": 1002}]}
    def invoke(selected, count, goal):
        state["calls"].append(selected)
        state["count"] += {1001: 1, 1002: 2}[selected]
        return {"verified": True, "count_after": state["count"]}
    return state, observe, invoke


def test_episode_observes_then_acts_until_goal():
    state, observe, invoke = environment()
    report = execute_episode(observe, lambda obs, goal: 1002 if goal - obs["count"] >= 2 else 1001, invoke, 5)
    assert report["status"] == "goal_verified"
    assert state["calls"] == [1002, 1002, 1001]


def test_invalid_action_never_invoked():
    state, observe, invoke = environment()
    assert execute_episode(observe, lambda *args: 999, invoke, 3)["status"] == "invalid_action_blocked"
    assert not state["calls"]


def test_overshoot_blocked():
    state, observe, invoke = environment()
    result = execute_episode(observe, lambda *args: 1002, invoke, 3)
    assert result["status"] == "overshoot_blocked"
    assert state["calls"] == [1002]


def test_failed_verification_stops():
    state, observe, invoke = environment()
    result = execute_episode(observe, lambda *args: 1001,
                             lambda *args: {"verified": False, "count_after": 0}, 3)
    assert result["status"] == "transition_not_verified"
    assert len(result["steps"]) == 1

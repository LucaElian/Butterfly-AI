import pytest

from butterfly.computer_use.practice import (
    PREFIX, allowed_transition, choose, execute_episode, resolve_fixture_pid,
    validate_fixture_state,
)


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


class FakeGui:
    def IsWindow(self, hwnd):
        return hwnd == 42
    def GetClassName(self, hwnd):
        return (PREFIX + "_token").upper()
    def GetWindowText(self, hwnd):
        return PREFIX + "_token"


class FakeProcess:
    def GetWindowThreadProcessId(self, hwnd):
        return 1, 7


def valid_state():
    return {"token": "token", "pid": 7, "hwnd": 42, "activated": False, "count": 0}


def test_fixture_accepts_win32_case_insensitive_class_only():
    state = valid_state()
    assert validate_fixture_state(state, "token", 7, 42, FakeGui(), FakeProcess()) == state


@pytest.mark.parametrize("field,value,reason", [
    ("token", "other", "token_mismatch"),
    ("pid", 8, "state_pid_mismatch"),
    ("pid", 7.0, "state_pid_mismatch"),
    ("hwnd", 43, "state_hwnd_mismatch"),
    ("hwnd", 42.0, "state_hwnd_mismatch"),
    ("activated", True, "activation_detected"),
    ("activated", None, "activation_detected"),
    ("count", 6, "invalid_counter"),
])
def test_fixture_identity_fail_closed(field, value, reason):
    state = valid_state()
    state[field] = value
    with pytest.raises(RuntimeError, match=reason):
        validate_fixture_state(state, "token", 7, 42, FakeGui(), FakeProcess())


def test_fixture_title_is_still_exact():
    gui = FakeGui()
    gui.GetWindowText = lambda hwnd: (PREFIX + "_token").upper()
    with pytest.raises(RuntimeError, match="title_mismatch"):
        validate_fixture_state(valid_state(), "token", 7, 42, gui, FakeProcess())


def test_fixture_window_pid_mismatch_rejected():
    process = FakeProcess()
    process.GetWindowThreadProcessId = lambda hwnd: (1, 8)
    with pytest.raises(RuntimeError, match="window_pid_mismatch"):
        validate_fixture_state(valid_state(), "token", 7, 42, FakeGui(), process)


def test_fixture_pid_can_be_verified_job_descendant_not_launcher():
    assert resolve_fixture_pid(valid_state(), "token", lambda pid: pid == 7) == 7


@pytest.mark.parametrize("pid", [0, -1, True, "7", 8, None])
def test_unowned_or_invalid_fixture_pid_rejected(pid):
    state = valid_state()
    state["pid"] = pid
    with pytest.raises(RuntimeError, match="process_outside_owned_job"):
        resolve_fixture_pid(state, "token", lambda value: value == 7)


def test_token_checked_before_process_membership():
    with pytest.raises(RuntimeError, match="token_mismatch"):
        resolve_fixture_pid(valid_state(), "wrong", lambda pid: pytest.fail("Membership should not run"))


@pytest.mark.parametrize("action,count,target", [
    (1002, 2, 3), (1001, -1, 3), (1001, False, 3), (1002, 0, 6), (999, 0, 3),
])
def test_fixture_command_rejects_invalid_transition(action, count, target):
    assert not allowed_transition(action, count, target)


def test_fixture_command_allows_exact_goal():
    assert allowed_transition(1002, 3, 5)


def test_missing_model_content_is_reported_as_invalid_response():
    class Candidate:
        model = "local:latest"

        def _request(self, path, body):
            return {"model": self.model, "done": True, "done_reason": "stop", "message": {}}

    with pytest.raises(RuntimeError, match="Invalid model action response"):
        choose(Candidate(), {"controls": [{"id": 1001}]}, 2)

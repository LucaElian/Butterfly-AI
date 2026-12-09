from butterfly.computer_use.selftest import verdict

BASE = {"count": 0, "token": "test", "pid": 11, "hwnd": 22, "activated": False}
PROBE = {"observed": True, "invoke_returned": True,
         "foreground_before": 33, "foreground_after": 33}


def test_success_requires_independent_state_change():
    assert verdict(BASE, {**BASE, "count": 1}, PROBE)["passed"]


def test_invoke_without_state_change_fails():
    assert not verdict(BASE, BASE, PROBE)["passed"]


def test_repeated_action_fails():
    assert not verdict(BASE, {**BASE, "count": 2}, PROBE)["passed"]


def test_identity_change_fails():
    assert not verdict(BASE, {**BASE, "count": 1, "pid": 99}, PROBE)["passed"]


def test_activation_fails():
    assert not verdict(BASE, {**BASE, "count": 1, "activated": True}, PROBE)["passed"]


def test_focus_change_fails():
    assert not verdict(BASE, {**BASE, "count": 1},
                       {**PROBE, "foreground_after": 44})["passed"]


def test_unavailable_focus_fails():
    assert not verdict(BASE, {**BASE, "count": 1},
                       {**PROBE, "foreground_before": 0, "foreground_after": 0})["passed"]

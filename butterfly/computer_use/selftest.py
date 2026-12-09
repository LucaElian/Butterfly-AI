"""Opt-in integration test. Only acts on its own disposable native Windows fixture."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

PREFIX = "ButterflyComputerUseSelftest"
BUTTON = "Increment test counter"
BUTTON_ID = 1001


def write_state(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(path)


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verdict(before, after, probe):
    observed = bool(probe.get("observed"))
    invoked = bool(probe.get("invoke_returned"))
    verified = (before.get("count") == 0 and after.get("count") == 1
                and before.get("token") == after.get("token")
                and before.get("pid") == after.get("pid")
                and before.get("hwnd") == after.get("hwnd"))
    not_activated = not before.get("activated", True) and not after.get("activated", True)
    focus_unchanged = probe.get("foreground_before") == probe.get("foreground_after")
    if not probe.get("foreground_before"):
        focus_unchanged = False
    return {
        "observed": observed,
        "invoke_returned": invoked,
        "state_verified": verified,
        "fixture_not_activated": not_activated,
        "foreground_unchanged_at_samples": focus_unchanged,
        "passed": observed and invoked and verified and not_activated and focus_unchanged,
    }


def fixture(path, token):
    import win32api
    import win32con as c
    import win32gui as g

    name = PREFIX + "_" + token
    state = {"token": token, "pid": os.getpid(), "hwnd": 0, "count": 0, "activated": False}
    label = 0
    button = 0

    def wndproc(hwnd, msg, wp, lp):
        nonlocal state
        if msg == c.WM_COMMAND and (wp & 0xffff) == BUTTON_ID and (wp >> 16) == 0 and lp == button:
            state["count"] += 1
            g.SetWindowText(label, "Count: " + str(state["count"]))
            write_state(path, state)
            return 0
        if msg == c.WM_ACTIVATE and (wp & 0xffff):
            state["activated"] = True
            if state["hwnd"]:
                write_state(path, state)
        if msg == c.WM_DESTROY:
            g.PostQuitMessage(0)
            return 0
        return g.DefWindowProc(hwnd, msg, wp, lp)

    inst = win32api.GetModuleHandle(None)
    wc = g.WNDCLASS()
    wc.hInstance = inst
    wc.lpszClassName = name
    wc.lpfnWndProc = wndproc
    wc.hbrBackground = c.COLOR_WINDOW + 1
    g.RegisterClass(wc)
    hwnd = g.CreateWindowEx(
        c.WS_EX_NOACTIVATE | c.WS_EX_TOOLWINDOW, name, name,
        c.WS_OVERLAPPED | c.WS_CAPTION | c.WS_SYSMENU,
        80, 80, 360, 170, 0, 0, inst, None)
    label = g.CreateWindowEx(0, "Static", "Count: 0",
        c.WS_CHILD | c.WS_VISIBLE, 20, 15, 300, 25, hwnd, 1002, inst, None)
    button = g.CreateWindowEx(0, "Button", BUTTON,
        c.WS_CHILD | c.WS_VISIBLE | c.BS_PUSHBUTTON,
        20, 55, 280, 40, hwnd, BUTTON_ID, inst, None)
    g.ShowWindow(hwnd, c.SW_SHOWNOACTIVATE)
    g.UpdateWindow(hwnd)
    state["hwnd"] = hwnd
    write_state(path, state)
    g.PumpMessages()


def probe(path, token, expected_pid):
    import win32gui as g
    import win32process as p
    from pywinauto import Desktop

    state = read_state(path)
    hwnd = int(state["hwnd"])
    name = PREFIX + "_" + token

    def valid_target():
        return (state["token"] == token and state["pid"] == expected_pid
                and g.IsWindow(hwnd) and g.GetClassName(hwnd) == name
                and g.GetWindowText(hwnd) == name
                and p.GetWindowThreadProcessId(hwnd)[1] == expected_pid)

    if not valid_target() or state["count"] != 0:
        raise RuntimeError("Fixture identity or initial state is invalid")
    desktop = Desktop(backend="uia")
    root = desktop.window(handle=hwnd).wrapper_object()
    def eligible(control):
        info = control.element_info
        handle = int(info.handle or 0)
        return (info.name == BUTTON and info.control_type == "Button"
                and handle and g.IsChild(hwnd, handle)
                and p.GetWindowThreadProcessId(handle)[1] == expected_pid
                and g.GetClassName(handle).casefold() == "button"
                and g.GetDlgCtrlID(handle) == BUTTON_ID
                and control.is_enabled() and control.is_visible())

    candidates = [control for control in root.descendants(control_type="Button")
                  if eligible(control)]
    method = "uia_tree"
    if not candidates:
        # Only enumerate native children of our own fixture.
        handles = []
        def collect(child, _):
            if g.GetClassName(child).casefold() == "button":
                handles.append(child)
            return True
        g.EnumChildWindows(hwnd, collect, None)
        candidates = [control for control in
                      (desktop.window(handle=h).wrapper_object() for h in handles)
                      if eligible(control)]
        method = "uia_native_child"
    if len(candidates) != 1:
        raise RuntimeError("Could not uniquely observe the fixture button")
    control = candidates[0]
    foreground_before = g.GetForegroundWindow()
    if not foreground_before or foreground_before == hwnd or not valid_target() or not eligible(control):
        raise RuntimeError("Fixture is not safely in the background")
    # Use the semantic Invoke pattern only. No mouse/keyboard input or focus fallback.
    control.iface_invoke.Invoke()
    foreground_after = g.GetForegroundWindow()
    print(json.dumps({"observed": True, "method": method, "invoke_returned": True,
                      "foreground_before": foreground_before,
                      "foreground_after": foreground_after}))


def run():
    if sys.platform != "win32":
        return {"passed": False, "error": "Windows is required"}
    token = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="butterfly-selftest-") as folder:
        path = Path(folder) / "state.json"
        cmd = [sys.executable, "-m", "butterfly.computer_use.selftest"]
        proc = subprocess.Popen([*cmd, "_fixture", str(path), token],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not path.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Fixture failed to start")
                time.sleep(0.05)
            before = read_state(path)
            result = subprocess.run([*cmd, "_probe", str(path), token, str(proc.pid)],
                                    capture_output=True, text=True, timeout=15)
            if result.returncode:
                return {"passed": False, "stage": "uia_probe",
                        "error": (result.stderr or result.stdout)[-1500:]}
            observation = json.loads(result.stdout)
            deadline = time.monotonic() + 3
            after = read_state(path)
            while after["count"] == 0 and time.monotonic() < deadline:
                time.sleep(0.05)
                after = read_state(path)
            return {**verdict(before, after, observation),
                    "method": observation["method"],
                    "count_before": before["count"], "count_after": after["count"]}
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            return {"passed": False, "error": str(exc)}
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def main():
    # Internal subprocess roles are restricted to the uniquely named fixture.
    if len(sys.argv) == 4 and sys.argv[1] == "_fixture":
        fixture(Path(sys.argv[2]), sys.argv[3])
        return 0
    if len(sys.argv) == 5 and sys.argv[1] == "_probe":
        probe(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
        return 0
    if len(sys.argv) != 1:
        print("Usage: python -m butterfly.computer_use.selftest", file=sys.stderr)
        return 2
    result = run()
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

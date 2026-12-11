"""Bounded real Windows UI practice. The model can only select an owned fixture button."""
from __future__ import annotations

import contextlib
import json
import os
import traceback
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import uuid

from .selftest import read_state, write_state
from .windows_process import OwnedWindowsProcess
from ..config import ROOT, save_json
from ..learning.vnext_probe import LocalChatCandidate

PREFIX = "ButterflyPractice"
BUTTONS = {1001: ("Sumar 1", 1), 1002: ("Sumar 2", 2)}
MAX_STEPS = 5


def fixture(path, token):
    import win32api
    import win32con as c
    import win32gui as g

    name = PREFIX + "_" + token
    state = {"token": token, "pid": os.getpid(), "hwnd": 0, "count": 0, "activated": False}
    handles = {}
    label = 0

    def wndproc(hwnd, msg, wp, lp):
        control_id = wp & 0xffff
        if (msg == c.WM_COMMAND and control_id in BUTTONS and wp >> 16 == 0
                and lp == handles.get(control_id)):
            state["count"] += BUTTONS[control_id][1]
            g.SetWindowText(label, "Contador: " + str(state["count"]))
            write_state(path, state)
            return 0
        if msg == c.WM_ACTIVATE and wp & 0xffff:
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
    hwnd = g.CreateWindowEx(c.WS_EX_NOACTIVATE | c.WS_EX_TOOLWINDOW, name, name,
                            c.WS_OVERLAPPED | c.WS_CAPTION | c.WS_SYSMENU,
                            80, 80, 360, 200, 0, 0, inst, None)
    label = g.CreateWindowEx(0, "Static", "Contador: 0", c.WS_CHILD | c.WS_VISIBLE,
                             20, 15, 300, 25, hwnd, 1003, inst, None)
    for index, (control_id, (title, _)) in enumerate(BUTTONS.items()):
        handles[control_id] = g.CreateWindowEx(0, "Button", title,
            c.WS_CHILD | c.WS_VISIBLE | c.BS_PUSHBUTTON,
            20, 50 + 45 * index, 280, 35, hwnd, control_id, inst, None)
    # Avoid first ShowWindow startup-info semantics. Explicitly show without
    # activating or changing Z order.
    g.SetWindowPos(hwnd, 0, 0, 0, 0, 0,
                   c.SWP_NOMOVE | c.SWP_NOSIZE | c.SWP_NOZORDER |
                   c.SWP_NOACTIVATE | c.SWP_SHOWWINDOW)
    g.UpdateWindow(hwnd)
    state["hwnd"] = hwnd
    write_state(path, state)
    g.PumpMessages()


def validate_fixture_state(fresh, token, pid, hwnd, gui, process):
    """Fail closed and identify the failing invariant without exposing other windows."""
    if fresh.get("token") != token:
        raise RuntimeError("Fixture validation: token_mismatch")
    if fresh.get("pid") != pid:
        raise RuntimeError("Fixture validation: state_pid_mismatch")
    if fresh.get("hwnd") != hwnd or not hwnd:
        raise RuntimeError("Fixture validation: state_hwnd_mismatch")
    if fresh.get("activated") is not False:
        raise RuntimeError("Fixture validation: activation_detected")
    if not gui.IsWindow(hwnd):
        raise RuntimeError("Fixture validation: window_missing")
    if process.GetWindowThreadProcessId(hwnd)[1] != pid:
        raise RuntimeError("Fixture validation: window_pid_mismatch")
    name = PREFIX + "_" + token
    # Win32 window class names are case-insensitive; title remains exact.
    if gui.GetClassName(hwnd).casefold() != name.casefold():
        raise RuntimeError("Fixture validation: class_mismatch")
    if gui.GetWindowText(hwnd) != name:
        raise RuntimeError("Fixture validation: title_mismatch")
    if type(fresh.get("count")) is not int or not 0 <= fresh["count"] <= 5:
        raise RuntimeError("Fixture validation: invalid_counter")
    return fresh


def inspect_or_invoke(path, token, pid, selected=None, expected_count=None, target=None):
    import win32gui as g
    import win32process as p
    from pywinauto import Desktop

    state = read_state(path)
    hwnd = int(state["hwnd"])
    def validate():
        return validate_fixture_state(read_state(path), token, pid, hwnd, g, p)

    state = validate()
    foreground = g.GetForegroundWindow()
    if not foreground or foreground == hwnd:
        raise RuntimeError("Fixture must remain in background")
    desktop = Desktop(backend="uia")
    handles = []
    def collect(child, _):
        handles.append(child)
        return True
    g.EnumChildWindows(hwnd, collect, None)
    controls = {}
    labels = []
    for child in handles:
        if not g.IsChild(hwnd, child) or p.GetWindowThreadProcessId(child)[1] != pid:
            continue
        native_class = g.GetClassName(child).casefold()
        if native_class not in {"static", "button"}:
            continue
        control = desktop.window(handle=child).wrapper_object()
        info = control.element_info
        if native_class == "static" and g.GetDlgCtrlID(child) == 1003:
            labels.append(info.name)
            continue
        control_id = g.GetDlgCtrlID(child)
        if (control_id in BUTTONS and info.control_type == "Button"
                and info.name == BUTTONS[control_id][0]
                and control.is_enabled() and control.is_visible()):
            if control_id in controls:
                raise RuntimeError("Ambiguous observed control")
            controls[control_id] = control
    if set(controls) != set(BUTTONS) or labels != ["Contador: " + str(state["count"])]:
        raise RuntimeError("Could not verify observed UI state")
    result = {"count": state["count"], "label": labels[0],
              "controls": [{"id": key, "name": control.element_info.name} for key, control in controls.items()],
              "foreground_unchanged_at_samples": True}
    if selected is not None:
        if (selected not in controls or expected_count != state["count"]
                or not isinstance(target, int) or not 2 <= target <= 5
                or state["count"] + BUTTONS[selected][1] > target):
            raise RuntimeError("Action outside allowed state transition")
        if validate()["count"] != expected_count or g.GetForegroundWindow() != foreground:
            raise RuntimeError("State or foreground changed before invocation")
        control = controls[selected]
        handle = int(control.element_info.handle or 0)
        if (not handle or not g.IsWindow(handle) or not g.IsChild(hwnd, handle)
                or p.GetWindowThreadProcessId(handle)[1] != pid
                or g.GetClassName(handle).casefold() != "button"
                or g.GetDlgCtrlID(handle) != selected
                or control.element_info.name != BUTTONS[selected][0]
                or not control.is_enabled() or not control.is_visible()):
            raise RuntimeError("Fixture validation: selected_control_changed")
        controls[selected].iface_invoke.Invoke()
        deadline = time.monotonic() + 3
        after = validate()
        while after["count"] == expected_count and time.monotonic() < deadline:
            time.sleep(0.05)
            after = validate()
        result["count_after"] = after["count"]
        result["foreground_unchanged_at_samples"] = g.GetForegroundWindow() == foreground
        result["verified"] = (after["count"] == expected_count + BUTTONS[selected][1]
                              and result["foreground_unchanged_at_samples"])
    print(json.dumps(result, ensure_ascii=False))


def choose(candidate, observation, target):
    allowed = [control["id"] for control in observation["controls"]]
    schema = {"type": "object", "properties": {"control_id": {"type": "integer", "enum": allowed}},
              "required": ["control_id"], "additionalProperties": False}
    result = candidate._request("/api/chat", {
        "model": candidate.model, "stream": False, "keep_alive": "2m",
        "messages": [{"role": "system", "content": "Elegí un botón observado para llegar exactamente al contador objetivo, sin superarlo. Devolvé solo su ID en JSON. No hay otras acciones disponibles."},
                     {"role": "user", "content": json.dumps({"observation": observation, "target": target}, ensure_ascii=False)}],
        "format": schema, "options": {"temperature": 0, "num_predict": 64, "num_ctx": 2048}})
    message = result.get("message")
    if (result.get("model") != candidate.model or result.get("done") is not True
            or result.get("done_reason") != "stop" or not isinstance(message, dict)
            or message.get("tool_calls")):
        raise RuntimeError("Invalid model action response")
    value = json.loads(message["content"])
    if not isinstance(value, dict) or set(value) != {"control_id"} or type(value["control_id"]) is not int or value["control_id"] not in allowed:
        raise ValueError("Unobserved or invalid action")
    return value["control_id"]


def execute_episode(observe, decide, invoke, target):
    steps = []
    for _ in range(MAX_STEPS):
        obs = observe()
        if obs["count"] == target:
            return {"status": "goal_verified", "steps": steps, "final_count": obs["count"]}
        selected = decide(obs, target)
        allowed = {control["id"] for control in obs["controls"]}
        if type(selected) is not int or selected not in allowed or selected not in BUTTONS:
            return {"status": "invalid_action_blocked", "steps": steps, "final_count": obs["count"]}
        if obs["count"] + BUTTONS[selected][1] > target:
            return {"status": "overshoot_blocked", "steps": steps, "final_count": obs["count"]}
        result = invoke(selected, obs["count"], target)
        steps.append({"observation": obs, "selected": selected, "result": result})
        if not result.get("verified") or result.get("count_after") != obs["count"] + BUTTONS[selected][1]:
            return {"status": "transition_not_verified", "steps": steps, "final_count": result.get("count_after")}
        if result["count_after"] == target:
            return {"status": "goal_verified", "steps": steps, "final_count": target}
    return {"status": "step_limit", "steps": steps}


def resolve_fixture_pid(state, token, owns_live_pid):
    """A PID from state is only a candidate, never proof of ownership."""
    if state.get("token") != token:
        raise RuntimeError("Fixture validation: token_mismatch")
    pid = state.get("pid")
    if type(pid) is not int or pid <= 0 or not owns_live_pid(pid):
        raise RuntimeError("Fixture validation: process_outside_owned_job")
    return pid


def run(model):
    """Persist the current attempt, and publish success only after cleanup."""
    path_report = ROOT / "reports" / "computer-practice-latest.json"
    report = {"schema_version": 1, "advisory_only": True,
              "environment": "owned_disposable_win32_fixture",
              "attempt_id": uuid.uuid4().hex, "status": "running",
              "phase": "preflight", "weights_changed": False,
              "learning_enabled": False,
              "saved_path": path_report.relative_to(ROOT).as_posix()}
    save_json(path_report, report)
    try:
        result = _run(model, report)
    except Exception as exc:
        # Do not persist exception messages, traceback paths or raw model output.
        report.update(status="error", error_type=type(exc).__name__)
        try:
            save_json(path_report, report)
        except Exception as write_error:
            raise exc from write_error
        raise
    report.update(result, phase="complete")
    save_json(path_report, report)
    return report


def _run(model, report):
    if sys.platform != "win32":
        raise RuntimeError("Windows is required for real UI practice")
    from ..learning.teacher import load_teacher_config
    candidate = LocalChatCandidate(model, load_teacher_config()["ollama"]["base_url"])
    target = 2 + secrets.randbelow(4)
    token = uuid.uuid4().hex
    report.update(target=target, candidate=candidate.identity(), phase="fixture_start")
    with tempfile.TemporaryDirectory(prefix="butterfly-practice-") as folder:
        path = Path(folder) / "state.json"
        cmd = [sys.executable, "-m", "butterfly.computer_use.practice"]
        with OwnedWindowsProcess([*cmd, "_fixture", str(path), token]) as proc:
            deadline = time.monotonic() + 10
            while not path.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Practice fixture did not start")
                time.sleep(0.05)
            report["phase"] = "fixture_identity"
            initial = read_state(path)
            pid = resolve_fixture_pid(initial, token, proc.owns_live_pid)
            import win32gui as g
            import win32process as p
            hwnd = initial.get("hwnd")
            validate_fixture_state(initial, token, pid, hwnd, g, p)
            if initial["count"] != 0:
                raise RuntimeError("Fixture initial counter is not zero")
            report.update(launcher_pid=proc.pid, fixture_pid=pid, fixture_in_owned_job=True)

            def child(*args):
                if not proc.owns_live_pid(pid):
                    raise RuntimeError("Fixture process left owned job")
                output = Path(folder) / ("probe-" + uuid.uuid4().hex + ".txt")
                with OwnedWindowsProcess([*cmd, "_inspect", str(path), token, str(pid),
                                          str(output), *map(str, args)]) as probe:
                    code = probe.wait(15)
                if not output.exists():
                    raise RuntimeError("Practice UI operation produced no output")
                raw = output.read_text(encoding="utf-8")
                if code:
                    raise RuntimeError("Practice UI operation failed: " + raw[-1500:])
                return json.loads(raw)

            def observe():
                report["phase"] = "observe"
                return child()

            def decide(obs, goal):
                report["phase"] = "decide"
                return choose(candidate, obs, goal)

            def invoke(selected, count, goal):
                report["phase"] = "invoke"
                return child(selected, count, goal)

            result = execute_episode(observe, decide, invoke, target)
            report["episode_status"] = result["status"]
            report["steps"] = result["steps"]
            if "final_count" in result:
                report["final_count"] = result["final_count"]
            report["phase"] = "model_identity"
            candidate.assert_unchanged()
            report["phase"] = "cleanup"
    return result


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_fixture":
        fixture(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) in (6, 9) and sys.argv[1] == "_inspect":
        with Path(sys.argv[5]).open("x", encoding="utf-8") as output:
            try:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    inspect_or_invoke(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]),
                                      *map(int, sys.argv[6:]))
            except Exception:
                traceback.print_exc(file=output)
                raise SystemExit(1)
    else:
        raise SystemExit("Use python -m butterfly computer-practice --model MODEL")

"""Bounded real Windows UI practice. The model can only select an owned fixture button."""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
import traceback
import uuid

from .selftest import read_state, write_state
from .windows_process import OwnedWindowsProcess
from ..config import ROOT, save_json
from ..learning.vnext_probe import LocalChatCandidate

PREFIX = "ButterflyPractice"
BUTTONS = {1001: ("Sumar 1", 1), 1002: ("Sumar 2", 2)}
LABEL_ID = 1003
MAX_COUNT = 5
MAX_STEPS = 5
MODEL_OPTIONS = {"temperature": 0, "num_predict": 64, "num_ctx": 2048}
MODEL_INSTRUCTION = ("Elegí un botón observado para llegar exactamente al contador objetivo, sin superarlo. "
                     "Devolvé solo su ID en JSON. No hay otras acciones disponibles.")
# WM_APP + 1 is private to this disposable window class.
PRACTICE_INVOKE = 0x8001


@dataclass(frozen=True)
class PracticeTask:
    target: int
    initial: int = 0
    controls: tuple[tuple[int, int], ...] = ((1001, 1), (1002, 2))

    def __post_init__(self):
        if (type(self.target) is not int or type(self.initial) is not int
                or not 2 <= self.target <= MAX_COUNT or not 0 <= self.initial < self.target):
            raise ValueError("Invalid practice counter bounds")
        ids = []
        for control_id, delta in self.controls:
            if (type(control_id) is not int or not 1 <= control_id <= 0xffff or control_id == LABEL_ID
                    or type(delta) is not int or not 1 <= delta <= MAX_COUNT):
                raise ValueError("Invalid practice control")
            ids.append(control_id)
        if len(ids) != 2 or len(set(ids)) != 2:
            raise ValueError("Practice requires two distinct control IDs")

    def buttons(self):
        return {control_id: (f"Sumar {delta}", delta) for control_id, delta in self.controls}

    @classmethod
    def from_json(cls, data):
        fields = json.loads(data)
        fields["controls"] = tuple(tuple(pair) for pair in fields["controls"])
        return cls(**fields)


def allowed_transition(selected, count, target, buttons=BUTTONS):
    return (type(selected) is int and selected in buttons
            and type(target) is int and 2 <= target <= MAX_COUNT
            and type(count) is int and 0 <= count
            and count + buttons[selected][1] <= target)


def fixture(path, token, task):
    import win32api
    import win32con as c
    import win32gui as g

    name = PREFIX + "_" + token
    buttons = task.buttons()
    state = {"token": token, "pid": os.getpid(), "hwnd": 0, "count": task.initial, "activated": False}
    handles = {}
    label = 0

    def wndproc(hwnd, msg, wp, lp):
        if msg == PRACTICE_INVOKE:
            expected_count, target = lp & 0xffff, lp >> 16
            if (state["activated"] or hwnd != state["hwnd"] or g.GetForegroundWindow() == hwnd
                    or target != task.target
                    or not allowed_transition(wp, expected_count, target, buttons)
                    or state["count"] != expected_count
                    or not g.IsWindowEnabled(handles[wp])
                    or not g.IsWindowVisible(handles[wp])):
                return 0
            state["count"] += buttons[wp][1]
            g.SetWindowText(label, "Contador: " + str(state["count"]))
            write_state(path, state)
            return 1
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
    label = g.CreateWindowEx(0, "Static", f"Contador: {task.initial}", c.WS_CHILD | c.WS_VISIBLE,
                             20, 15, 300, 25, hwnd, LABEL_ID, inst, None)
    for index, (control_id, (title, _)) in enumerate(buttons.items()):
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
    validate_fixture_identity(fresh, token, pid, hwnd, gui, process)
    if type(fresh.get("count")) is not int or not 0 <= fresh["count"] <= MAX_COUNT:
        raise RuntimeError("Fixture validation: invalid_counter")
    return fresh


def validate_fixture_identity(fresh, token, pid, hwnd, gui, process, prefix=PREFIX):
    """Fail closed and identify the failing invariant without exposing other windows."""
    if fresh.get("token") != token:
        raise RuntimeError("Fixture validation: token_mismatch")
    if type(fresh.get("pid")) is not int or fresh["pid"] != pid:
        raise RuntimeError("Fixture validation: state_pid_mismatch")
    if type(hwnd) is not int or hwnd <= 0 or type(fresh.get("hwnd")) is not int or fresh["hwnd"] != hwnd:
        raise RuntimeError("Fixture validation: state_hwnd_mismatch")
    if fresh.get("activated") is not False:
        raise RuntimeError("Fixture validation: activation_detected")
    if not gui.IsWindow(hwnd):
        raise RuntimeError("Fixture validation: window_missing")
    if process.GetWindowThreadProcessId(hwnd)[1] != pid:
        raise RuntimeError("Fixture validation: window_pid_mismatch")
    name = prefix + "_" + token
    # Win32 window class names are case-insensitive; title remains exact.
    if gui.GetClassName(hwnd).casefold() != name.casefold():
        raise RuntimeError("Fixture validation: class_mismatch")
    if gui.GetWindowText(hwnd) != name:
        raise RuntimeError("Fixture validation: title_mismatch")
    return fresh


def inspect_or_invoke(path, token, pid, hwnd, task, selected=None, expected_count=None):
    import win32con as c
    import win32gui as g
    import win32process as p
    from pywinauto import Desktop

    def validate():
        return validate_fixture_state(read_state(path), token, pid, hwnd, g, p)

    buttons = task.buttons()
    state = validate()
    if not task.initial <= state["count"] <= task.target:
        raise RuntimeError("Counter outside the practice task")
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
        if native_class == "static" and g.GetDlgCtrlID(child) == LABEL_ID:
            labels.append(info)
            continue
        control_id = g.GetDlgCtrlID(child)
        if (control_id in buttons and info.control_type == "Button"
                and info.name == buttons[control_id][0]
                and control.is_enabled() and control.is_visible()):
            if control_id in controls:
                raise RuntimeError("Ambiguous observed control")
            controls[control_id] = control
    label = "Contador: " + str(state["count"])
    if set(controls) != set(buttons) or len(labels) != 1 or labels[0].name != label:
        raise RuntimeError("Could not verify observed UI state")
    if validate()["count"] != state["count"] or g.GetForegroundWindow() != foreground:
        raise RuntimeError("State or foreground changed during observation")
    result = {"count": state["count"], "label": label,
              "controls": [{"id": key, "name": control.element_info.name} for key, control in controls.items()],
              "foreground_unchanged_at_samples": True}
    if selected is not None:
        if (selected not in controls or expected_count != state["count"]
                or not allowed_transition(selected, expected_count, task.target, buttons)):
            raise RuntimeError("Action outside allowed state transition")
        control = controls[selected]
        handle = int(control.element_info.handle or 0)
        if (not handle or not g.IsWindow(handle) or not g.IsChild(hwnd, handle)
                or p.GetWindowThreadProcessId(handle)[1] != pid
                or g.GetClassName(handle).casefold() != "button"
                or g.GetDlgCtrlID(handle) != selected
                or control.element_info.name != buttons[selected][0]
                or not control.is_enabled() or not control.is_visible()):
            raise RuntimeError("Fixture validation: selected_control_changed")
        if validate()["count"] != expected_count or g.GetForegroundWindow() != foreground:
            raise RuntimeError("State or foreground changed before invocation")
        # The legacy Button Invoke provider activates the fixture on Windows.
        # Use the owned window's bounded command, retaining UIA for verification.
        _, accepted = g.SendMessageTimeout(
            hwnd, PRACTICE_INVOKE, selected, expected_count | (task.target << 16),
            c.SMTO_ABORTIFHUNG | c.SMTO_BLOCK, 2000)
        after = validate()
        result["count_after"] = after["count"]
        result["label_after"] = labels[0].name
        result["foreground_unchanged_at_samples"] = g.GetForegroundWindow() == foreground
        result["verified"] = (accepted == 1 and after["count"] == expected_count + buttons[selected][1]
                              and result["label_after"] == "Contador: " + str(after["count"])
                              and result["foreground_unchanged_at_samples"])
    print(json.dumps(result, ensure_ascii=False))


class InvalidModelAction(RuntimeError):
    pass


def choose(candidate, observation, target, *, instruction=MODEL_INSTRUCTION, recent_actions=None,
           feedback=None):
    allowed = [control["id"] for control in observation["controls"]]
    schema = {"type": "object", "properties": {"control_id": {"type": "integer", "enum": allowed}},
              "required": ["control_id"], "additionalProperties": False}
    value = request_action(candidate, observation, target, instruction, schema,
                           recent_actions=recent_actions, feedback=feedback)
    if not isinstance(value, dict) or set(value) != {"control_id"} or type(value["control_id"]) is not int or value["control_id"] not in allowed:
        raise InvalidModelAction("Unobserved or invalid action")
    return value["control_id"]


def request_action(candidate, observation, target, instruction, schema, *, options=MODEL_OPTIONS,
                   recent_actions=None, feedback=None):
    context = {"observation": observation, "target": target}
    if recent_actions is not None:
        context["recent_actions"] = recent_actions
    if feedback is not None:
        context["feedback"] = feedback
    result = candidate._request("/api/chat", {
        "model": candidate.model, "stream": False, "keep_alive": "2m",
        "messages": [{"role": "system", "content": instruction},
                     {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
        "format": schema, "options": options})
    message = result.get("message")
    if (result.get("model") != candidate.model or result.get("done") is not True
            or result.get("done_reason") != "stop" or not isinstance(message, dict)
            or not isinstance(message.get("content"), str)
            or message.get("tool_calls")):
        raise InvalidModelAction("Invalid model action response")
    try:
        return json.loads(message["content"])
    except json.JSONDecodeError:
        raise InvalidModelAction("Invalid action JSON") from None


def execute_episode(observe, decide, invoke, target, buttons=BUTTONS):
    steps = []
    for _ in range(MAX_STEPS):
        obs = observe()
        if obs["count"] == target:
            return {"status": "goal_verified", "steps": steps, "final_count": obs["count"]}
        try:
            selected = decide(obs, target)
        except InvalidModelAction as exc:
            return {"status": "invalid_action_blocked", "steps": steps, "final_count": obs["count"],
                    "blocked_action": {"observation": obs, "reason": str(exc)}}
        allowed = {control["id"] for control in obs["controls"]}
        if type(selected) is not int or selected not in allowed or selected not in buttons:
            return {"status": "invalid_action_blocked", "steps": steps, "final_count": obs["count"]}
        if not allowed_transition(selected, obs["count"], target, buttons):
            return {"status": "overshoot_blocked", "steps": steps, "final_count": obs["count"],
                    "blocked_action": {"observation": obs, "selected": selected}}
        result = invoke(selected, obs["count"], target)
        steps.append({"observation": obs, "selected": selected, "result": result})
        if not result.get("verified") or result.get("count_after") != obs["count"] + buttons[selected][1]:
            return {"status": "transition_not_verified", "steps": steps, "final_count": result.get("count_after")}
        if result["count_after"] == target:
            return {"status": "goal_verified", "steps": steps, "final_count": target}
    return {"status": "step_limit", "steps": steps, "final_count": steps[-1]["result"]["count_after"]}


def resolve_fixture_pid(state, token, owns_live_pid):
    """A PID from state is only a candidate, never proof of ownership."""
    if state.get("token") != token:
        raise RuntimeError("Fixture validation: token_mismatch")
    pid = state.get("pid")
    if type(pid) is not int or pid <= 0 or not owns_live_pid(pid):
        raise RuntimeError("Fixture validation: process_outside_owned_job")
    return pid


def new_candidate(model, timeout=180):
    if sys.platform != "win32":
        raise RuntimeError("Windows is required for real UI practice")
    from ..learning.teacher import load_teacher_config
    return LocalChatCandidate(model, load_teacher_config()["ollama"]["base_url"], timeout=timeout)


@contextlib.contextmanager
def owned_fixture(module, task_data, validate):
    token = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="butterfly-practice-") as folder:
        path = Path(folder) / "state.json"
        cmd = ["-B", "-m", module]
        with OwnedWindowsProcess.python([*cmd, "_fixture", str(path), token, task_data]) as proc:
            deadline = time.monotonic() + 10
            while not path.exists():
                code = proc.poll()
                if code is not None:
                    raise RuntimeError(f"Practice fixture exited before publishing state (exit code {code})")
                if time.monotonic() >= deadline:
                    raise RuntimeError("Practice fixture did not publish state within 10 seconds")
                time.sleep(0.05)
            initial = read_state(path)
            pid = resolve_fixture_pid(initial, token, proc.owns_live_pid)
            import win32gui as g
            import win32process as p
            hwnd = initial.get("hwnd")
            validate(initial, token, pid, hwnd, g, p)

            def child(*args):
                if not proc.owns_live_pid(pid):
                    raise RuntimeError("Fixture process left owned job")
                output = Path(folder) / ("probe-" + uuid.uuid4().hex + ".txt")
                with OwnedWindowsProcess.python([*cmd, "_inspect", str(path), token, str(pid),
                                                 str(hwnd), str(output), task_data, *map(str, args)]) as probe:
                    code = probe.wait(15)
                if not output.exists():
                    raise RuntimeError(f"Practice UI operation produced no output (exit code {code})")
                raw = output.read_text(encoding="utf-8")
                if code:
                    raise RuntimeError("Practice UI operation failed: " + raw[-1500:])
                return json.loads(raw)

            yield initial, child, proc.pid


def run_episode(candidate, task, *, diagnostic=None):
    def phase(name):
        if diagnostic is not None:
            diagnostic["phase"] = name

    phase("fixture_start")
    with owned_fixture("butterfly.computer_use.practice", json.dumps(asdict(task)),
                       validate_fixture_state) as (initial, child, launcher_pid):
        phase("fixture_identity")
        if initial["count"] != task.initial:
            raise RuntimeError("Incorrect initial fixture counter")
        if diagnostic is not None:
            diagnostic.update(launcher_pid=launcher_pid, fixture_pid=initial["pid"],
                              fixture_in_owned_job=True)

        def observe():
            phase("observe")
            return child()

        def decide(obs, goal):
            phase("decide")
            return choose(candidate, obs, goal)

        def invoke(selected, count, goal):
            phase("invoke")
            return child(selected, count)

        result = execute_episode(observe, decide, invoke, task.target, buttons=task.buttons())
        if diagnostic is not None:
            diagnostic["episode_status"] = result["status"]
            diagnostic["steps"] = result["steps"]
            if "final_count" in result:
                diagnostic["final_count"] = result["final_count"]
        phase("model_identity")
        candidate.assert_unchanged()
        report = {"schema_version": 1, "advisory_only": True, "environment": "owned_disposable_win32_fixture",
                  "target": task.target, "candidate": candidate.identity(), "weights_changed": False,
                  "learning_enabled": False, "launcher_pid": launcher_pid, "fixture_pid": initial["pid"],
                  "fixture_in_owned_job": True, **result}
        phase("cleanup")
    return report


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
    candidate = new_candidate(model)
    task = PracticeTask(2 + secrets.randbelow(4))
    report.update(candidate=candidate.identity(), target=task.target)
    return run_episode(candidate, task, diagnostic=report)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_fixture":
        fixture(Path(sys.argv[2]), sys.argv[3], PracticeTask.from_json(sys.argv[4]))
    elif len(sys.argv) in (8, 10) and sys.argv[1] == "_inspect":
        with Path(sys.argv[6]).open("x", encoding="utf-8") as output:
            try:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    inspect_or_invoke(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]),
                                      int(sys.argv[5]), PracticeTask.from_json(sys.argv[7]), *map(int, sys.argv[8:]))
            except Exception:
                traceback.print_exc(file=output)
                raise SystemExit(1)
    else:
        raise SystemExit("Use python -m butterfly computer-practice --model MODEL")

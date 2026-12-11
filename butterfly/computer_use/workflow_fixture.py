"""Non-activating, disposable Windows windows for stateful workflow practice."""
import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import traceback

from .practice import PRACTICE_INVOKE, validate_fixture_identity
from .selftest import read_state, write_state
from .delivery_workflow import DELIVERY_CASES
from .workshop_workflow import NOTE_CASES, SCREEN_CASES, WORKSHOP_CASES

PREFIX = "ButterflyWorkflow"
STATUS_ID = 1000
STATION_HINT_ID = 1005
ORDER_NOTE_ID = 1006
SUBMIT_ID = 1004
COMPLETE = 8


@dataclass(frozen=True)
class Workflow:
    family: str
    goal: str
    initial: int
    expected: int
    labels: tuple[str, str, str]

    @property
    def controls(self):
        return {**dict(zip(range(1001, 1004), self.labels)),
                SUBMIT_ID: "Aplicar opciones" if self.family == "form" else "Despachar pedido"}

    def transition(self, state, selected):
        if type(selected) is not int or selected not in self.controls or state & COMPLETE:
            return None
        if selected == SUBMIT_ID:
            return state | COMPLETE if state == self.expected else None
        bit = 1 << (selected - 1001)
        if self.family == "form":
            return state ^ bit
        # Order preparation stages require their predecessors.
        if state & bit or state & (bit - 1) != bit - 1:
            return None
        return state | bit

    def rendered(self, state):
        if self.family == "order":
            stages = ("Pendiente", "Validado", "Empacado", "Etiquetado")
            return "Pedido: " + ("Despachado" if state & COMPLETE else stages[(state & 7).bit_count()])
        return "Formulario: " + ("Aplicado" if state & COMPLETE else "Sin aplicar")


CASES = {
    "form-export": Workflow("form", "Activá Resumen y Totales, desactivá Borradores y aplicá las opciones.",
                            2, 5, ("Resumen", "Borradores", "Totales")),
    "form-privacy": Workflow("form", "Dejá activado solo Anonimizar y aplicá las opciones.",
                             5, 2, ("Adjuntar notas", "Anonimizar", "Compartir metadatos")),
    "order-pending": Workflow("order", "Prepará y despachá el pedido respetando los pasos disponibles.",
                               0, 7, ("Validar pedido", "Empacar pedido", "Etiquetar paquete")),
    "order-packed": Workflow("order", "Completá los pasos pendientes y despachá el pedido.",
                              3, 7, ("Validar pedido", "Empacar pedido", "Etiquetar paquete")),
}

HISTORY_CASES = {
    "form-digest": Workflow("form", "Dejá activados Resumen diario y Alertas críticas. "
                             "Desactivá Copia semanal y aplicá las opciones.",
                             1, 3, ("Resumen diario", "Alertas críticas", "Copia semanal")),
    "form-agenda": Workflow("form", "Activá solo Reuniones confirmadas y Recordatorios. Aplicá las opciones.",
                             3, 6, ("Invitaciones pendientes", "Reuniones confirmadas", "Recordatorios")),
    "form-catalog": Workflow("form", "Activá En stock y desactivá Colecciones y Agotados. Aplicá las opciones.",
                              3, 4, ("Colecciones", "Agotados", "En stock")),
}

FEEDBACK_CASES = {
    "form-reminders": Workflow("form", "Activá Avisos de vencimiento y Conservación. "
                                "Dejá desactivado Resumen mensual y aplicá las opciones.",
                                2, 3, ("Avisos de vencimiento", "Conservación", "Resumen mensual")),
    "form-inventory": Workflow("form", "Dejá activados solo Reposición automática y Conteo diario. "
                                "Aplicá las opciones.",
                                3, 5, ("Reposición automática", "Registro de visitas", "Conteo diario")),
    "form-archive": Workflow("form", "Aplicá la configuración con Compresión y Etiquetas activadas "
                              "y Copias duplicadas desactivadas.",
                              2, 5, ("Compresión", "Copias duplicadas", "Etiquetas")),
}

PLANNING_CASES = {
    "form-receipts": Workflow("form", "Dejá activados solo Impuestos y Detalle de artículos. Aplicá las opciones.",
                              2, 6, ("Notas internas", "Impuestos", "Detalle de artículos")),
    "form-calendar": Workflow("form", "Activá Feriados locales y Reuniones de equipo. "
                               "Desactivá Eventos tentativos y aplicá las opciones.",
                               6, 3, ("Feriados locales", "Reuniones de equipo", "Eventos tentativos")),
    "form-notifications": Workflow("form", "Dejá activado solo Avisos urgentes. Aplicá las opciones.",
                                    3, 4, ("Novedades", "Resumen semanal", "Avisos urgentes")),
}

FIXTURE_CASES = CASES | HISTORY_CASES | FEEDBACK_CASES | PLANNING_CASES
WINDOW_CASES = FIXTURE_CASES | DELIVERY_CASES | WORKSHOP_CASES | SCREEN_CASES | NOTE_CASES


def context_labels(workflow):
    for key, control, height in (("station_hint", STATION_HINT_ID, 28),
                                 ("order_note", ORDER_NOTE_ID, 56)):
        value = getattr(workflow, key, None)
        if value is not None:
            yield key, control, height, value


def validate(fresh, token, pid, hwnd, gui, process):
    validate_fixture_identity(fresh, token, pid, hwnd, gui, process, PREFIX)
    if type(fresh.get("value")) is not int or not 0 <= fresh["value"] < 16:
        raise RuntimeError("Invalid workflow state")
    return fresh


def fixture(path, token, workflow):
    import win32api
    import win32con as c
    import win32gui as g

    name = PREFIX + "_" + token
    state = {"token": token, "pid": os.getpid(), "hwnd": 0, "activated": False, "value": workflow.initial}
    handles = {}

    def refresh():
        value = state["value"]
        g.SetWindowText(status, workflow.rendered(value))
        for key, handle in handles.items():
            if workflow.family == "form" and key != SUBMIT_ID:
                g.SendMessage(handle, c.BM_SETCHECK, int(bool(value & (1 << (key - 1001)))), 0)
            enabled = (not (value & COMPLETE) if workflow.family == "form"
                       else workflow.transition(value, key) is not None)
            g.EnableWindow(handle, enabled)

    def wndproc(hwnd, msg, selected, expected):
        if msg == PRACTICE_INVOKE:
            foreground = g.GetForegroundWindow()
            if (state["activated"] or hwnd != state["hwnd"] or not foreground or foreground == hwnd
                    or expected != state["value"] or selected not in handles
                    or not g.IsWindowEnabled(handles[selected]) or not g.IsWindowVisible(handles[selected])):
                return 0
            updated = workflow.transition(expected, selected)
            if updated is None:
                return 0
            state["value"] = updated
            refresh()
            write_state(path, state)
            return 1
        if msg == c.WM_ACTIVATE and selected & 0xffff:
            state["activated"] = True
            if state["hwnd"]:
                write_state(path, state)
        if msg == c.WM_DESTROY:
            g.PostQuitMessage(0)
            return 0
        return g.DefWindowProc(hwnd, msg, selected, expected)

    instance = win32api.GetModuleHandle(None)
    window_class = g.WNDCLASS()
    window_class.hInstance = instance
    window_class.lpszClassName = name
    window_class.lpfnWndProc = wndproc
    window_class.hbrBackground = c.COLOR_WINDOW + 1
    g.RegisterClass(window_class)
    labels = list(context_labels(workflow))
    context_height = sum(height for _, _, height, _ in labels)
    hwnd = g.CreateWindowEx(c.WS_EX_NOACTIVATE | c.WS_EX_TOOLWINDOW, name, name,
                            c.WS_OVERLAPPED | c.WS_CAPTION | c.WS_SYSMENU,
                            80, 80, 380, 100 + context_height + 45 * len(workflow.controls), 0, 0, instance, None)
    status = g.CreateWindowEx(0, "Static", workflow.rendered(state["value"]), c.WS_CHILD | c.WS_VISIBLE,
                              20, 12, 320, 24, hwnd, STATUS_ID, instance, None)
    context_y = 40
    for _, key, height, content in labels:
        g.CreateWindowEx(0, "Static", content, c.WS_CHILD | c.WS_VISIBLE,
                         20, context_y, 320, height - 4, hwnd, key, instance, None)
        context_y += height
    for row, (key, label) in enumerate(workflow.controls.items()):
        checkbox = workflow.family == "form" and key != SUBMIT_ID
        style = c.BS_CHECKBOX if checkbox else c.BS_PUSHBUTTON
        handles[key] = g.CreateWindowEx(0, "Button", label, c.WS_CHILD | c.WS_VISIBLE | style,
                                        20, 45 + context_height + 45 * row, 320, 30, hwnd, key, instance, None)
    refresh()
    g.SetWindowPos(hwnd, 0, 0, 0, 0, 0, c.SWP_NOMOVE | c.SWP_NOSIZE | c.SWP_NOZORDER |
                   c.SWP_NOACTIVATE | c.SWP_SHOWWINDOW)
    state["hwnd"] = hwnd
    write_state(path, state)
    g.PumpMessages()


def inspect(path, token, pid, hwnd, workflow, selected=None, expected=None):
    import win32con as c
    import win32gui as g
    import win32process as p
    from pywinauto import Desktop

    def live():
        return validate(read_state(path), token, pid, hwnd, g, p)["value"]

    def owned_child(handle, key, native_class):
        return (handle and g.IsWindow(handle) and g.IsChild(hwnd, handle)
                and p.GetWindowThreadProcessId(handle)[1] == pid and g.GetDlgCtrlID(handle) == key
                and g.GetClassName(handle).casefold() == native_class and g.IsWindowVisible(handle))

    value = live()
    foreground = g.GetForegroundWindow()
    if not foreground or foreground == hwnd:
        raise RuntimeError("Workflow fixture must remain in background")
    desktop = Desktop(backend="uia")

    def read_label(key):
        label_handle = g.GetDlgItem(hwnd, key)
        if not owned_child(label_handle, key, "static"):
            raise RuntimeError("Workflow label identity changed")
        return desktop.window(handle=label_handle).wrapper_object().element_info.name

    def read_ui(current):
        status = read_label(STATUS_ID)
        if status != workflow.rendered(current):
            raise RuntimeError("Workflow status label disagrees with fixture state")
        extra = {}
        for key, control, _, expected in context_labels(workflow):
            content = read_label(control)
            if content != expected:
                raise RuntimeError("Workflow context label changed")
            extra[key] = content
        rows = []
        for key, name in workflow.controls.items():
            handle = g.GetDlgItem(hwnd, key)
            if not owned_child(handle, key, "button"):
                raise RuntimeError("Workflow control identity changed")
            control = desktop.window(handle=handle).wrapper_object()
            info = control.element_info
            checkbox = workflow.family == "form" and key != SUBMIT_ID
            if (info.handle != handle or info.name != name
                    or info.control_type != ("CheckBox" if checkbox else "Button")
                    or not control.is_visible()):
                raise RuntimeError("Unexpected workflow control")
            enabled = control.is_enabled()
            expected_enabled = not (current & COMPLETE) if workflow.family == "form" else (
                workflow.transition(current, key) is not None)
            if enabled != bool(expected_enabled):
                raise RuntimeError("Workflow UIA availability disagrees with fixture state")
            row = {"id": key, "name": info.name, "enabled": enabled}
            if checkbox:
                checked = control.get_toggle_state()
                if checked != int(bool(current & (1 << (key - 1001)))):
                    raise RuntimeError("Workflow UIA checkbox disagrees with fixture state")
                row["checked"] = bool(checked)
            rows.append(row)
        if live() != current or g.GetForegroundWindow() != foreground:
            raise RuntimeError("Workflow state or foreground changed during inspection")
        return {"status_label": status, "controls": [r for r in rows if r["enabled"]],
                "disabled_controls": [r for r in rows if not r["enabled"]], **extra}

    observation = read_ui(value)
    result = {"value": value, "observation": observation}
    if selected is not None:
        next_value = workflow.transition(value, selected)
        handle = g.GetDlgItem(hwnd, selected)
        if (value != expected or next_value is None or selected not in {r["id"] for r in observation["controls"]}
                or not owned_child(handle, selected, "button") or not g.IsWindowEnabled(handle)
                or live() != value or g.GetForegroundWindow() != foreground):
            raise RuntimeError("Workflow action outside allowed transition")
        _, accepted = g.SendMessageTimeout(hwnd, PRACTICE_INVOKE, selected, expected,
                                           c.SMTO_ABORTIFHUNG | c.SMTO_BLOCK, 2000)
        after = live()
        after_ui = read_ui(after)
        result.update(value_after=after, observation_after=after_ui,
                      verified=accepted == 1 and after == next_value,
                      foreground_unchanged_at_samples=True)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_fixture":
        fixture(Path(sys.argv[2]), sys.argv[3], WINDOW_CASES[sys.argv[4]])
    elif len(sys.argv) in (8, 10) and sys.argv[1] == "_inspect":
        with Path(sys.argv[6]).open("x", encoding="utf-8") as output:
            try:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    inspect(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
                            WINDOW_CASES[sys.argv[7]], *map(int, sys.argv[8:]))
            except Exception:
                traceback.print_exc(file=output)
                raise SystemExit(1)
    else:
        raise SystemExit("Use python -m butterfly computer-practice-workflows --model MODEL")

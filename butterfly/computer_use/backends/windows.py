from __future__ import annotations

import sys
from ..observer import (
    Rect, Monitor, Window, Control, ObservationError, inspect_candidates,
)


class WindowsObserver:
    """Read-only adapter for the current interactive Windows desktop."""

    def __init__(self):
        if sys.platform != "win32":
            raise ObservationError("The Windows observer requires Windows")
        try:
            import win32gui
            import win32process
            import pywintypes
            import mss
            import mss.tools
        except ImportError as exc:
            raise ObservationError(
                "Install optional dependencies: python -m pip install -r requirements-computer-use.txt"
            ) from exc
        self.gui = win32gui
        self.process = win32process
        self.win_error = pywintypes.error
        self.mss = mss

    def monitors(self):
        with self.mss.mss() as sct:
            return [Monitor(i, Rect(m["left"], m["top"], m["left"] + m["width"],
                                    m["top"] + m["height"]))
                    for i, m in enumerate(sct.monitors[1:], 1)]

    def _window(self, hwnd):
        gui = self.gui
        try:
            if not hwnd or not gui.IsWindow(hwnd) or not gui.IsWindowVisible(hwnd):
                return None
            title = gui.GetWindowText(hwnd)
            if not title.strip():
                return None
            _, pid = self.process.GetWindowThreadProcessId(hwnd)
            foreground = gui.GetForegroundWindow()
            return Window(int(hwnd), int(pid), title[:300],
                          Rect(*gui.GetWindowRect(hwnd)), foreground == hwnd,
                          bool(gui.IsIconic(hwnd)))
        except self.win_error:
            # Windows can disappear or change state between API calls.
            return None

    def windows(self):
        results = []
        # MSS initializes capture DPI handling before collecting window rectangles.
        with self.mss.mss():
            def callback(hwnd, _):
                window = self._window(hwnd)
                if window is not None:
                    results.append(window)
                return True
            self.gui.EnumWindows(callback, None)
        return results

    def inspect(self, hwnd, *, max_depth=3, max_nodes=80):
        if not 0 <= max_depth <= 8 or not 1 <= max_nodes <= 250:
            raise ObservationError("max_depth must be 0..8 and max_nodes 1..250")
        before = self._window(hwnd)
        if before is None:
            raise ObservationError("Window is no longer available; list windows again")
        try:
            from pywinauto import Desktop
            desktop = Desktop(backend="uia")
        except Exception as exc:
            raise ObservationError(f"UI Automation could not initialize: {exc}") from exc

        # Some applications expose a native hosting window with a separate UIA root.
        # Only inspect descendants of the explicitly selected window.
        children = []
        def collect_child(child, _):
            if len(children) < 7 and self.gui.IsWindowVisible(child):
                children.append(child)
            return True
        try:
            self.gui.EnumChildWindows(hwnd, collect_child, None)
        except self.win_error:
            pass

        def get_root(candidate):
            if candidate != hwnd and not self.gui.IsChild(hwnd, candidate):
                raise ObservationError("Child window is no longer part of target")
            return desktop.window(handle=candidate).wrapper_object()

        from dataclasses import asdict
        result = inspect_candidates([hwnd, *children], get_root, self._describe,
                                    max_depth=max_depth, max_nodes=max_nodes)
        after = self._window(hwnd)
        if after is None or after.pid != before.pid:
            raise ObservationError("Window changed during inspection; discard this observation")
        return {"window": asdict(after), **result}

    @staticmethod
    def _describe(node, depth):
        info = node.element_info
        control_type = str(info.control_type or "")
        # Do not query ValuePattern, TextPattern, editable content or password values.
        # Fail closed on password metadata if the provider does not expose it.
        try:
            is_password = bool(info.element.CurrentIsPassword)
        except Exception:
            is_password = True
        name = "" if is_password or control_type in {"Edit", "Document"} else str(info.name or "")[:200]
        r = info.rectangle
        bounds = Rect(r.left, r.top, r.right, r.bottom) if r is not None else None
        return Control(depth, name, control_type, str(info.automation_id or "")[:120],
                       bounds, bool(node.is_enabled()), bool(node.is_visible()))

    def capture_monitor(self, index):
        with self.mss.mss() as sct:
            if not 1 <= index < len(sct.monitors):
                raise ObservationError("Unknown physical monitor; list monitors again")
            image = sct.grab(sct.monitors[index])
            return self.mss.tools.to_png(image.rgb, image.size)

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol, Any
from collections import deque


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class Monitor:
    index: int
    bounds: Rect


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    title: str
    bounds: Rect
    focused: bool
    minimized: bool


@dataclass(frozen=True)
class Control:
    depth: int
    name: str
    control_type: str
    automation_id: str
    bounds: Rect | None
    enabled: bool
    visible: bool


class ObservationError(RuntimeError):
    pass


class Observer(Protocol):
    def monitors(self) -> list[Monitor]: ...
    def windows(self) -> list[Window]: ...
    def inspect(self, hwnd: int, *, max_depth: int, max_nodes: int) -> dict[str, Any]: ...
    def capture_monitor(self, index: int) -> bytes: ...


def collect_controls(root: Any, describe, *, max_depth: int, max_nodes: int) -> dict:
    """Bound the output and traversal; describe must only read properties."""
    if not 0 <= max_depth <= 8 or not 1 <= max_nodes <= 250:
        raise ObservationError("max_depth must be 0..8 and max_nodes 1..250")
    queue = deque([(root, 0)])
    controls = []
    errors = 0
    visited = 0
    truncated = False
    while queue and visited < max_nodes:
        node, depth = queue.popleft()
        visited += 1
        try:
            controls.append(asdict(describe(node, depth)))
        except Exception:
            errors += 1
            continue
        if depth >= max_depth:
            truncated = True
            continue
        remaining = max_nodes - visited - len(queue)
        if remaining <= 0:
            truncated = True
            continue
        try:
            children = node.children()
            if len(children) > remaining:
                truncated = True
            queue.extend((child, depth + 1) for child in children[:remaining])
        except Exception:
            errors += 1
    return {"controls": controls, "visited": visited, "errors": errors,
            "truncated": truncated or bool(queue)}


def save_capture(observer: Observer, index: int, output: Path) -> Path:
    if index < 1:
        raise ObservationError("Select a physical monitor index >= 1")
    output = Path(output)
    if output.suffix.lower() != ".png":
        raise ObservationError("Output must end in .png")
    if output.exists():
        raise ObservationError("Output already exists; refusing to overwrite")
    data = observer.capture_monitor(index)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ObservationError("Capture did not return PNG data")
    # Exclusive creation also prevents a race from overwriting another file.
    with output.open("xb") as f:
        f.write(data)
    return output


def matching_windows(windows: list[Window], title: str) -> list[Window]:
    """Prefer exact titles to substrings, deduplicated by HWND."""
    query = title.strip().casefold()
    if not query:
        raise ObservationError("A non-empty window title is required")
    exact = [w for w in windows if w.title.casefold() == query]
    matches = exact or [w for w in windows if query in w.title.casefold()]
    if not matches:
        raise ObservationError("No matching open window")
    return list({w.hwnd: w for w in matches}.values())


def resolve_window(windows: list[Window], title: str) -> Window:
    """Require a unique target for individual operations."""
    matches = matching_windows(windows, title)
    if len(matches) != 1:
        raise ObservationError("Ambiguous window title; specify a unique title or --hwnd")
    return matches[0]


def inspect_matches(observer: Observer, title: str, *, max_depth: int, max_nodes: int) -> dict:
    """Read-only diagnostic: report each candidate without choosing an action target."""
    if not 0 <= max_depth <= 8 or not 1 <= max_nodes <= 250:
        raise ObservationError("max_depth must be 0..8 and max_nodes 1..250")
    matches = matching_windows(observer.windows(), title)
    # Prefer non-minimized windows; never bring them to the foreground.
    matches.sort(key=lambda w: (w.minimized, w.hwnd))
    reports = []
    for window in matches[:5]:
        try:
            result = observer.inspect(window.hwnd, max_depth=max_depth, max_nodes=max_nodes)
            controls = result.get("controls", [])
            interactive = [c for c in controls if c.get("control_type") in {
                "Button", "Edit", "CheckBox", "RadioButton", "ComboBox", "MenuItem",
                "Hyperlink", "ListItem", "Slider", "ToggleButton"
            } and c.get("enabled") and c.get("visible")]
            reports.append({
                "window": result.get("window", asdict(window)),
                "status": result.get("status", "unknown"),
                "control_count": len(controls),
                "interactive_count": len(interactive),
                "interactive_sample": [
                    {k: c.get(k) for k in ("name", "control_type", "automation_id")}
                    for c in interactive[:12]
                ],
                "attempts": result.get("attempts", []),
                "errors": result.get("errors", 0),
                "truncated": result.get("truncated", False),
            })
        except (ObservationError, OSError) as exc:
            reports.append({"window": asdict(window), "status": "error", "error": str(exc)})
    return {"mode": "read_only_diagnostic", "matches": len(matches),
            "skipped": max(0, len(matches) - 5), "reports": reports,
            "action_target_selected": False}


def inspect_candidates(handles, get_root, describe, *, max_depth, max_nodes):
    """Try the chosen root and a bounded number of native descendant roots."""
    attempts = []
    best = None
    for hwnd in list(dict.fromkeys(handles))[:8]:
        try:
            root = get_root(hwnd)
            result = collect_controls(root, describe, max_depth=max_depth, max_nodes=max_nodes)
            attempts.append({"hwnd": hwnd, "controls": len(result["controls"]),
                             "errors": result["errors"]})
            if best is None or len(result["controls"]) > len(best["controls"]):
                best = {**result, "source_hwnd": hwnd}
            # The top-level provider exposed descendants: no fallback needed.
            if hwnd == handles[0] and len(result["controls"]) > 1:
                break
        except Exception as exc:
            attempts.append({"hwnd": hwnd, "error": type(exc).__name__})
    if best is None:
        raise ObservationError("UI Automation could not inspect any selected window root")
    return {**best, "attempts": attempts,
            "status": "controls_detected" if len(best["controls"]) > 1 else "limited_tree"}

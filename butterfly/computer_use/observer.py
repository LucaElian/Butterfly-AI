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

import json
from dataclasses import asdict

import pytest

from butterfly.computer_use.__main__ import main
from butterfly.computer_use.observer import (
    Rect, Monitor, Window, Control, ObservationError, collect_controls, save_capture,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"test"


class FakeObserver:
    def monitors(self):
        return [Monitor(1, Rect(-1920, 0, 0, 1080))]

    def windows(self):
        return [Window(42, 100, "Test", Rect(0, 0, 100, 100), False, False)]

    def inspect(self, hwnd, *, max_depth, max_nodes):
        return {"hwnd": hwnd, "max_depth": max_depth, "max_nodes": max_nodes}

    def capture_monitor(self, index):
        if index != 1:
            raise ObservationError("Unknown monitor")
        return PNG


class Node:
    def __init__(self, name, children=()):
        self.name = name
        self._children = list(children)

    def children(self):
        return self._children


def describe(node, depth):
    return Control(depth, node.name, "Button", "", None, True, True)


def test_monitor_negative_coordinates(capsys):
    assert main(["monitors"], observer=FakeObserver()) == 0
    assert json.loads(capsys.readouterr().out)[0]["bounds"]["left"] == -1920


def test_background_window(capsys):
    assert main(["windows"], observer=FakeObserver()) == 0
    assert json.loads(capsys.readouterr().out)[0]["focused"] is False


def test_explicit_inspection(capsys):
    assert main(["inspect", "--hwnd", "0x2a", "--max-nodes", "10"],
                observer=FakeObserver()) == 0
    assert json.loads(capsys.readouterr().out) == {"hwnd": 42, "max_depth": 3, "max_nodes": 10}


def test_invalid_handle(capsys):
    assert main(["inspect", "--hwnd", "0"], observer=FakeObserver()) == 1
    assert "positive window handle" in capsys.readouterr().err


def test_bounded_traversal():
    root = Node("root", [Node(str(i), [Node("child")]) for i in range(100)])
    out = collect_controls(root, describe, max_depth=3, max_nodes=5)
    assert out["visited"] == 5
    assert len(out["controls"]) == 5
    assert out["truncated"] is True


def test_depth_limit():
    root = Node("root", [Node("child")])
    out = collect_controls(root, describe, max_depth=0, max_nodes=10)
    assert len(out["controls"]) == 1


@pytest.mark.parametrize("depth,nodes", [(-1, 10), (9, 10), (2, 0), (2, 251)])
def test_invalid_limits(depth, nodes):
    with pytest.raises(ObservationError):
        collect_controls(Node("root"), describe, max_depth=depth, max_nodes=nodes)


def test_provider_failure_is_reported():
    def bad(node, depth):
        raise RuntimeError("stale element")
    result = collect_controls(Node("root"), bad, max_depth=2, max_nodes=10)
    assert result["errors"] == 1
    assert result["controls"] == []


def test_capture_only_explicit_no_overwrite(tmp_path):
    output = tmp_path / "screen.png"
    save_capture(FakeObserver(), 1, output)
    assert output.read_bytes() == PNG
    with pytest.raises(ObservationError, match="overwrite"):
        save_capture(FakeObserver(), 1, output)


@pytest.mark.parametrize("index,name", [(0, "screen.png"), (1, "screen.jpg"), (3, "screen.png")])
def test_invalid_capture(tmp_path, index, name):
    output = tmp_path / name
    with pytest.raises(ObservationError):
        save_capture(FakeObserver(), index, output)
    assert not output.exists()

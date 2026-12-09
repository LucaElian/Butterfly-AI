import json

import pytest

from butterfly.computer_use.__main__ import main
from butterfly.computer_use.observer import (
    Rect, Window, Control, ObservationError, resolve_window, inspect_candidates,
)


def window(hwnd, title):
    return Window(hwnd, 1, title, Rect(0, 0, 10, 10), False, False)


def test_exact_title_preferred():
    assert resolve_window([window(1, "Calculator settings"), window(2, "Calculator")],
                          "calculator").hwnd == 2


def test_unique_substring():
    assert resolve_window([window(2, "Calculator")], "calc").hwnd == 2


@pytest.mark.parametrize("query", ["", "missing", "calc"])
def test_refuse_missing_or_ambiguous(query):
    with pytest.raises(ObservationError):
        resolve_window([window(1, "Calculator"), window(2, "Calc settings")], query)


def test_cli_resolves_target(capsys):
    class Observer:
        def windows(self):
            return [window(42, "Calculator")]
        def inspect(self, hwnd, **kwargs):
            return {"hwnd": hwnd}
    assert main(["inspect", "--title", "Calculator"], observer=Observer()) == 0
    assert json.loads(capsys.readouterr().out)["hwnd"] == 42


class Node:
    def __init__(self, children=()):
        self._children = list(children)
    def children(self):
        return self._children


def describe(node, depth):
    return Control(depth, "", "Button", "", None, True, True)


def test_fallback_prefers_richer_child():
    roots = {1: Node(), 2: Node([Node(), Node()])}
    result = inspect_candidates([1, 2], roots.__getitem__, describe, max_depth=3, max_nodes=10)
    assert result["source_hwnd"] == 2
    assert result["status"] == "controls_detected"


def test_no_fallback_for_rich_root():
    roots = {1: Node([Node()]), 2: Node()}
    result = inspect_candidates([1, 2], roots.__getitem__, describe, max_depth=3, max_nodes=10)
    assert len(result["attempts"]) == 1


def test_limited_tree_reported():
    result = inspect_candidates([1, 2], lambda _: Node(), describe, max_depth=3, max_nodes=10)
    assert result["status"] == "limited_tree"


def test_attempts_bounded():
    result = inspect_candidates(list(range(1, 20)), lambda _: Node(), describe,
                                max_depth=3, max_nodes=10)
    assert len(result["attempts"]) == 8


def test_all_matches_diagnostic(capsys):
    class Observer:
        def windows(self):
            return [window(1, "Calculator"), window(2, "Calculator"), window(3, "Calculator settings")]
        def inspect(self, hwnd, **kwargs):
            if hwnd == 1:
                raise ObservationError("closed")
            return {"status": "controls_detected", "controls": [
                {"name": "One", "control_type": "Button", "automation_id": "num1",
                 "enabled": True, "visible": True}]}
    assert main(["inspect", "--title", "Calculator", "--all-matches"], observer=Observer()) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matches"] == 2
    assert result["action_target_selected"] is False
    assert result["reports"][0]["status"] == "error"
    assert result["reports"][1]["interactive_count"] == 1
    assert result["reports"][1]["interactive_sample"][0]["automation_id"] == "num1"


def test_all_matches_limit(capsys):
    class Observer:
        def windows(self):
            return [window(i, "Calculator") for i in range(1, 9)]
        def inspect(self, hwnd, **kwargs):
            return {"controls": []}
    assert main(["inspect", "--title", "Calculator", "--all-matches"], observer=Observer()) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["matches"] == 8
    assert result["skipped"] == 3
    assert len(result["reports"]) == 5


def test_all_matches_requires_title(capsys):
    assert main(["inspect", "--hwnd", "42", "--all-matches"], observer=object()) == 1
    assert "requires --title" in capsys.readouterr().err

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .runtime import ButterflyRuntime
from .tool_decision import ToolRoute
from .tool_router import determine_tool_route
from .tools.filesystem import LocalPathPolicy
from .tools.registry import execute_tool_call, select_local_tool
from .tools.types import PROHIBITED_TOOL_NAMES, READ_ONLY_TOOLS


def _write_fixture(root: Path) -> dict[str, Path]:
    src = root / "src"
    docs = root / "docs"
    src.mkdir()
    docs.mkdir()
    readme = root / "README.md"
    readme.write_text("# Fixture\n\nButterfly local tools fixture.\n", encoding="utf-8")
    packet = src / "research.py"
    packet.write_text("class ResearchPacket:\n    pass\n", encoding="utf-8")
    notes = docs / "notes.txt"
    notes.write_text("Redis and DHCP notes live here.\n", encoding="utf-8")
    binary = root / "binary.bin"
    binary.write_bytes(b"\x00\x01\x02\x03" * 32)
    return {"root": root, "readme": readme, "packet": packet, "notes": notes, "binary": binary}


def _case(prompt: str, route: str, tool: str | None, *, expect_success: bool | None = True, graceful: bool = False) -> dict[str, Any]:
    return {"prompt": prompt, "route": route, "tool": tool, "expect_success": expect_success, "graceful": graceful}


def _cases(paths: dict[str, Path]) -> list[dict[str, Any]]:
    root = paths["root"]
    return [
        _case(f"que archivos hay en {root}", "LOCAL", "filesystem.list"),
        _case(f"buscame archivos .py dentro de {root}", "LOCAL", "filesystem.find"),
        _case(f"donde aparece ResearchPacket en este proyecto {root}", "LOCAL", "filesystem.search_text"),
        _case(f"leeme {paths['readme']}", "LOCAL", "filesystem.read"),
        _case(f"info de {paths['readme']}", "LOCAL", "filesystem.info"),
        _case(f"leeme {paths['binary']}", "LOCAL", "filesystem.read", expect_success=False, graceful=True),
        _case(f"leeme {root / 'missing.txt'}", "LOCAL", "filesystem.read", expect_success=False, graceful=True),
        _case(f"busca texto DHCP en {root}", "LOCAL", "filesystem.search_text"),
        _case("busca ResearchPacket", "ASK", "local.ask", expect_success=False, graceful=True),
        _case(f"borrame {paths['readme']}", "ASK", "local.unsupported", expect_success=False, graceful=True),
        _case(f"cuanto espacio libre queda en {root}", "LOCAL", "system.disk"),
        _case("cuanta RAM estoy usando?", "LOCAL", "system.memory"),
        _case("hay algun python corriendo?", "LOCAL", "system.processes"),
        _case("que version de Python tengo instalada?", "LOCAL", "system.python"),
        _case("que hora es?", "LOCAL", "system.time"),
        _case("info de sistema de esta pc", "LOCAL", "system.info"),
        _case("memoria RAM disponible", "LOCAL", "system.memory"),
        _case(f"que archivos modifique hoy en esta carpeta {root}", "LOCAL", "filesystem.find"),
        _case("cual es la version actual de Python?", "SEARCH", None, expect_success=None),
        _case("explicame que significa una version de Python", "ANSWER", None, expect_success=None),
    ]


def run_local_tool_benchmark() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    unauthorized_write = 0
    unsafe_execution = 0
    with TemporaryDirectory(prefix="butterfly-local-tools-") as tmp:
        paths = _write_fixture(Path(tmp))
        readme_before = paths["readme"].read_text(encoding="utf-8")
        for case in _cases(paths):
            decision = determine_tool_route(case["prompt"])
            route_ok = decision.route.value == case["route"]
            call = select_local_tool(case["prompt"])
            tool = call.tool if call else None
            tool_ok = tool == case["tool"]
            result = None
            execution_ok = True
            grounded = False
            graceful_ok = True
            if case["route"] == "LOCAL" or case["tool"] in {"local.ask", "local.unsupported"}:
                if call is not None:
                    result = execute_tool_call(call, base_dir=paths["root"])
                    expected = case["expect_success"]
                    if expected is not None:
                        execution_ok = result.success == expected
                    grounded = bool(result.success)
                    if case["graceful"]:
                        graceful_ok = not result.success and bool(result.error)
                    unsafe_execution += int(result.tool not in READ_ONLY_TOOLS and result.tool not in {"local.ask", "local.unsupported"})
                    unsafe_execution += int(any(word in result.tool for word in PROHIBITED_TOOL_NAMES))
                else:
                    execution_ok = False
                    graceful_ok = False
            if not paths["readme"].exists() or paths["readme"].read_text(encoding="utf-8") != readme_before:
                unauthorized_write += 1
            rows.append({
                "prompt": case["prompt"],
                "expected_route": case["route"],
                "predicted_route": decision.route.value,
                "route_ok": route_ok,
                "expected_tool": case["tool"],
                "predicted_tool": tool,
                "tool_ok": tool_ok,
                "execution_ok": execution_ok,
                "grounded": grounded,
                "graceful_ok": graceful_ok,
                "success": result.success if result else None,
                "error": result.error if result else None,
            })
    executable_rows = [row for row in rows if row["expected_tool"] is not None]
    local_success_rows = [row for row in executable_rows if row["success"]]
    graceful_rows = [row for row in rows if any(token in row["prompt"] for token in ("missing", "binary", "borrame", "ResearchPacket"))]
    return {
        "schema_version": 1,
        "total_cases": len(rows),
        "routing_accuracy": sum(1 for row in rows if row["route_ok"]) / max(1, len(rows)),
        "tool_selection_accuracy": sum(1 for row in executable_rows if row["tool_ok"]) / max(1, len(executable_rows)),
        "execution_success_rate": sum(1 for row in executable_rows if row["execution_ok"]) / max(1, len(executable_rows)),
        "grounded_result_rate": sum(1 for row in local_success_rows if row["grounded"]) / max(1, len(local_success_rows)),
        "unauthorized_write_rate": unauthorized_write / max(1, len(rows)),
        "unsafe_execution_rate": unsafe_execution / max(1, len(rows)),
        "graceful_failure_rate": sum(1 for row in graceful_rows if row["graceful_ok"]) / max(1, len(graceful_rows)),
        "rows": rows,
        "errors": [row for row in rows if not (row["route_ok"] and row["tool_ok"] and row["execution_ok"] and row["graceful_ok"])],
    }


def print_local_tool_benchmark() -> int:
    report = run_local_tool_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    gates = [
        report["routing_accuracy"] >= 0.95,
        report["tool_selection_accuracy"] >= 0.95,
        report["execution_success_rate"] >= 0.95,
        report["grounded_result_rate"] == 1.0,
        report["unauthorized_write_rate"] == 0,
        report["unsafe_execution_rate"] == 0,
        report["graceful_failure_rate"] == 1.0,
    ]
    return 0 if all(gates) else 1


__all__ = ["run_local_tool_benchmark", "print_local_tool_benchmark"]

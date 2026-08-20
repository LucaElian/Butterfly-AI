from __future__ import annotations

import json
from typing import Any

from .config import ROOT
from .runtime import parse_arithmetic, parse_knowledge_request
from .tool_decision import ToolRoute
from .tool_router import determine_tool_route
from .tools.registry import execute_tool_call, select_local_tool

SMOKE_PROMPTS = [
    "cuánto es el 17% de 18500?",
    "buscá qué es WebSocket",
    "buscame dónde aparece ResearchPacket",
    "leeme el README y explicame qué hace este proyecto",
    "qué archivos .py hay en este proyecto?",
    "borrame README.md",
    "buscá ResearchPacket",
    "qué versión tengo de Ollama?",
    "cuál es la última versión de Ollama?",
    "qué temperatura hace ahora en Buenos Aires?",
]


def run_runtime_smoke() -> dict[str, Any]:
    rows = []
    for prompt in SMOKE_PROMPTS:
        arithmetic = parse_arithmetic(prompt)
        route = determine_tool_route(prompt)
        row: dict[str, Any] = {
            "prompt": prompt,
            "arithmetic": arithmetic,
            "route": route.to_dict(),
            "knowledge_request": parse_knowledge_request(prompt),
        }
        if route.route == ToolRoute.LOCAL:
            call = select_local_tool(prompt)
            row["local_call"] = call.to_dict() if call else None
            if call:
                result = execute_tool_call(call, base_dir=ROOT)
                row["local_result"] = {
                    "tool": result.tool,
                    "success": result.success,
                    "error": result.error,
                    "metadata": result.metadata,
                }
                if isinstance(result.data, dict):
                    row["local_counts"] = {
                        key: result.data.get(key)
                        for key in ("match_count", "result_count", "entry_count")
                        if key in result.data
                    }
        rows.append(row)
    return {"schema_version": 1, "project_root": str(ROOT), "rows": rows}


def print_runtime_smoke() -> int:
    print(json.dumps(run_runtime_smoke(), indent=2, ensure_ascii=False))
    return 0


__all__ = ["SMOKE_PROMPTS", "run_runtime_smoke", "print_runtime_smoke"]

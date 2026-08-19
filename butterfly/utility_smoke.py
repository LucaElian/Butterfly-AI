from __future__ import annotations

import json
from typing import Any

from .knowledge import KnowledgeStore, TEMPORAL_RE, answer_knowledge_query
from .runtime import parse_knowledge_request, route_deterministic
from .tool_router import determine_tool_route

SMOKE_PROMPTS = [
    "/search que es Redis",
    "/search que es DHCP",
    "cual es la ultima version estable de Python",
    "que encontramos sobre Redis?",
]


def _run_prompt(prompt: str, store: KnowledgeStore) -> dict[str, Any]:
    deterministic = route_deterministic(prompt)
    if deterministic is not None:
        return {
            "prompt": prompt,
            "route": deterministic.route,
            "answer": deterministic.answer,
            "grounded": True,
            "sources": [],
            "memory_hit": False,
            "network_used": False,
            "freshness": False,
            "errors": [],
        }

    request = parse_knowledge_request(prompt)
    if request is None:
        memory_hits = store.search(prompt, limit=1, require_fresh=bool(TEMPORAL_RE.search(prompt)))
        route = determine_tool_route(prompt, memory_available=bool(memory_hits))
        if route.route not in {"SEARCH", "MEMORY"}:
            return {
                "prompt": prompt,
                "route": route.route,
                "answer": "No utility route executed by smoke test.",
                "grounded": False,
                "sources": [],
                "memory_hit": bool(memory_hits),
                "network_used": False,
                "freshness": bool(TEMPORAL_RE.search(prompt)),
                "errors": [],
            }
        request = {
            "query": prompt,
            "mode": "web" if route.route == "SEARCH" else "memory",
            "trigger": route.reason,
        }

    report = answer_knowledge_query(request["query"], mode=request["mode"], store=store)
    return {
        "prompt": prompt,
        "route": report["route"],
        "answer": report["answer"],
        "grounded": report["grounded"],
        "sources": report["sources"],
        "memory_hit": bool(report["hits"]) and not report["searched_web"],
        "network_used": report["searched_web"],
        "freshness": bool(TEMPORAL_RE.search(prompt)),
        "used_chunk_ids": report.get("used_chunk_ids", []),
        "errors": report.get("errors", []),
    }


def run_utility_smoke(prompts: list[str] | None = None) -> dict[str, Any]:
    store = KnowledgeStore()
    rows = [_run_prompt(prompt, store) for prompt in (prompts or SMOKE_PROMPTS)]
    return {
        "schema_version": 1,
        "uses_real_network": True,
        "prompts": len(rows),
        "grounded": sum(1 for row in rows if row["grounded"]),
        "network_used": sum(1 for row in rows if row["network_used"]),
        "memory_hits": sum(1 for row in rows if row["memory_hit"]),
        "rows": rows,
    }


def print_utility_smoke() -> int:
    report = run_utility_smoke()
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if any(row["grounded"] for row in report["rows"]) else 1


__all__ = ["SMOKE_PROMPTS", "run_utility_smoke", "print_utility_smoke"]

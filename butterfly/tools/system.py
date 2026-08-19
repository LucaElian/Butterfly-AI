from __future__ import annotations

from datetime import datetime, timezone
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from .filesystem import resolve_path
from .types import ToolResult


def get_current_time() -> ToolResult:
    now = datetime.now().astimezone()
    return ToolResult(
        "system.time",
        True,
        {"local_time": now.isoformat(), "utc_time": datetime.now(timezone.utc).isoformat(), "timezone": str(now.tzinfo)},
        None,
        {},
    )


def get_system_info() -> ToolResult:
    return ToolResult(
        "system.info",
        True,
        {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "hostname": platform.node(),
        },
        None,
        {},
    )


def get_disk_usage(path: str | Path | None = None) -> ToolResult:
    target = resolve_path(path or Path.cwd())
    anchor = target if target.exists() else target.anchor or str(target)
    try:
        usage = shutil.disk_usage(anchor)
        return ToolResult(
            "system.disk",
            True,
            {
                "target": str(target),
                "anchor": str(anchor),
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "free_ratio": usage.free / usage.total if usage.total else None,
            },
            None,
            {"resolved_target": str(target)},
        )
    except OSError as exc:
        return ToolResult("system.disk", False, None, str(exc), {"resolved_target": str(target)})


def get_memory_usage() -> ToolResult:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        data: dict[str, Any] = {
            "total_bytes": int(vm.total),
            "available_bytes": int(vm.available),
            "used_bytes": int(vm.used),
            "percent": float(vm.percent),
            "provider": "psutil",
        }
    except Exception:
        data = {
            "provider": "stdlib",
            "page_size_bytes": os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names else None,
            "physical_pages": os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names else None,
            "note": "detailed memory usage requires psutil on this platform",
        }
        if data["page_size_bytes"] and data["physical_pages"]:
            data["total_bytes"] = int(data["page_size_bytes"] * data["physical_pages"])
    return ToolResult("system.memory", True, data, None, {})


def get_cpu_info() -> ToolResult:
    return ToolResult(
        "system.cpu",
        True,
        {
            "processor": platform.processor(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        None,
        {},
    )


def list_processes(limit: int = 80, query: str | None = None) -> ToolResult:
    try:
        import psutil  # type: ignore
    except Exception:
        current = {
            "pid": os.getpid(),
            "name": Path(sys.executable).name,
            "exe": sys.executable,
            "current_process_only": True,
        }
        if query and query.lower() not in current["name"].lower() and query.lower() not in current["exe"].lower():
            processes = []
        else:
            processes = [current]
        return ToolResult(
            "system.processes",
            True,
            {"processes": processes, "count": len(processes), "provider": "stdlib_limited"},
            None,
            {"limited": True},
        )

    processes = []
    query_low = (query or "").lower().strip()
    for proc in psutil.process_iter(["pid", "name", "exe", "username", "status"]):
        try:
            info = proc.info
            text = f"{info.get('name') or ''} {info.get('exe') or ''}".lower()
            if query_low and query_low not in text:
                continue
            processes.append({
                "pid": info.get("pid"),
                "name": info.get("name"),
                "exe": info.get("exe"),
                "username": info.get("username"),
                "status": info.get("status"),
            })
            if len(processes) >= max(1, int(limit)):
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return ToolResult("system.processes", True, {"processes": processes, "count": len(processes), "provider": "psutil"}, None, {})


def get_python_info() -> ToolResult:
    return ToolResult(
        "system.python",
        True,
        {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "platform": sys.platform,
            "prefix": sys.prefix,
        },
        None,
        {},
    )


__all__ = [
    "get_current_time",
    "get_system_info",
    "get_disk_usage",
    "get_memory_usage",
    "get_cpu_info",
    "list_processes",
    "get_python_info",
]

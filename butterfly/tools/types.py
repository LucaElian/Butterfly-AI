from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolResult:
    tool: str
    success: bool
    data: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


READ_ONLY_TOOLS = {
    "filesystem.list",
    "filesystem.find",
    "filesystem.info",
    "filesystem.read",
    "filesystem.search_text",
    "system.time",
    "system.info",
    "system.disk",
    "system.memory",
    "system.cpu",
    "system.processes",
    "system.python",
}

PROHIBITED_TOOL_NAMES = {
    "delete",
    "rename",
    "move",
    "copy",
    "write",
    "append",
    "mkdir",
    "kill",
    "start",
    "shell",
    "powershell",
    "cmd",
    "subprocess",
    "install",
    "download",
}


def is_read_only_tool(tool: str) -> bool:
    return str(tool) in READ_ONLY_TOOLS


__all__ = ["ToolCall", "ToolResult", "READ_ONLY_TOOLS", "PROHIBITED_TOOL_NAMES", "is_read_only_tool"]

from __future__ import annotations

from pathlib import Path

from .filesystem import LocalPathPolicy, find_files, search_text
from .types import ToolResult


def find_local_files(root: str | Path | None, *, query: str | None = None, extension: str | None = None, policy: LocalPathPolicy | None = None) -> ToolResult:
    return find_files(root, query=query, extension=extension, policy=policy)


def search_local_text(root: str | Path | None, query: str, *, extension: str | None = None, policy: LocalPathPolicy | None = None) -> ToolResult:
    return search_text(root, query, extension=extension, policy=policy)


__all__ = ["find_local_files", "search_local_text"]

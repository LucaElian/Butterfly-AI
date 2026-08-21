from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fnmatch
import os
from pathlib import Path
import time
from typing import Iterator

from .types import ToolResult

TEXT_EXTENSIONS = {
    ".bat", ".cfg", ".csv", ".gitignore", ".ini", ".json", ".jsonl", ".log", ".md", ".ps1",
    ".py", ".rst", ".sh", ".sql", ".toml", ".tsv", ".txt", ".xml", ".yaml", ".yml",
}
DEFAULT_MAX_BYTES = 80_000
DEFAULT_MAX_CHARS = 40_000
DEFAULT_IGNORED_DIRS = (
    ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "node_modules", "dist", "build", "out", "target",
)


@dataclass(frozen=True)
class LocalPathPolicy:
    base_dir: Path | None = None
    max_depth: int = 5
    max_files: int = 2000
    max_results: int = 100
    timeout_seconds: float = 3.0
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS
    include_ignored: bool = False


def _utc_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _path_error(tool: str, path: str | Path, message: str) -> ToolResult:
    return ToolResult(tool, False, None, message, {"requested_path": str(path)})


def resolve_path(path: str | Path | None, *, base_dir: Path | None = None) -> Path:
    if path is None or str(path).strip() in {"", ".", "este proyecto", "el proyecto", "esta carpeta"}:
        raw = base_dir or Path.cwd()
    else:
        raw = Path(str(path).strip().strip('"\''))
        if not raw.is_absolute():
            raw = (base_dir or Path.cwd()) / raw
    return raw.resolve(strict=False)


def _resolve_text_candidate(path: str | Path, *, policy: LocalPathPolicy) -> tuple[Path | None, str | None]:
    resolved = resolve_path(path, base_dir=policy.base_dir)
    if resolved.exists():
        return resolved, None
    if resolved.suffix:
        return resolved, None

    parent = resolved.parent
    stem = resolved.name.lower()
    candidates = []
    if parent.exists() and parent.is_dir():
        for child in parent.iterdir():
            if child.is_file() and child.stem.lower() == stem and child.suffix.lower() in TEXT_EXTENSIONS:
                candidates.append(child)
    candidates = sorted(candidates, key=lambda item: item.name.lower())
    if len(candidates) == 1:
        return candidates[0].resolve(strict=False), None
    if len(candidates) > 1:
        names = ", ".join(child.name for child in candidates[:5])
        return None, f"multiple candidate files: {names}"
    return resolved, None


def _file_info(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "size_bytes": stat.st_size,
        "modified_at": _utc_timestamp(stat.st_mtime),
    }


def list_directory(path: str | Path | None = None, *, policy: LocalPathPolicy | None = None, limit: int = 200) -> ToolResult:
    policy = policy or LocalPathPolicy()
    resolved = resolve_path(path, base_dir=policy.base_dir)
    if not resolved.exists():
        return _path_error("filesystem.list", resolved, "path does not exist")
    if not resolved.is_dir():
        return _path_error("filesystem.list", resolved, "path is not a directory")
    try:
        entries = []
        for child in sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[: max(1, int(limit))]:
            entries.append(_file_info(child))
        return ToolResult(
            "filesystem.list",
            True,
            {"path": str(resolved), "entries": entries, "entry_count": len(entries)},
            None,
            {"resolved_target": str(resolved)},
        )
    except PermissionError:
        return _path_error("filesystem.list", resolved, "permission denied")
    except OSError as exc:
        return _path_error("filesystem.list", resolved, str(exc))


def get_file_info(path: str | Path, *, policy: LocalPathPolicy | None = None) -> ToolResult:
    policy = policy or LocalPathPolicy()
    resolved = resolve_path(path, base_dir=policy.base_dir)
    if not resolved.exists():
        return _path_error("filesystem.info", resolved, "path does not exist")
    try:
        return ToolResult("filesystem.info", True, _file_info(resolved), None, {"resolved_target": str(resolved)})
    except PermissionError:
        return _path_error("filesystem.info", resolved, "permission denied")
    except OSError as exc:
        return _path_error("filesystem.info", resolved, str(exc))


def _looks_binary(sample: bytes) -> bool:
    if b"\x00" in sample:
        return True
    if not sample:
        return False
    control = sum(1 for byte in sample if byte < 9 or (13 < byte < 32))
    return control / max(1, len(sample)) > 0.20


def read_text_file(
    path: str | Path,
    *,
    policy: LocalPathPolicy | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ToolResult:
    policy = policy or LocalPathPolicy()
    resolved, candidate_error = _resolve_text_candidate(path, policy=policy)
    if candidate_error:
        return _path_error("filesystem.read", path, candidate_error)
    assert resolved is not None
    if not resolved.exists():
        return _path_error("filesystem.read", resolved, "path does not exist")
    if not resolved.is_file():
        return _path_error("filesystem.read", resolved, "path is not a file")
    try:
        with resolved.open("rb") as fh:
            sample = fh.read(min(4096, max_bytes))
            if _looks_binary(sample):
                return _path_error("filesystem.read", resolved, "binary file rejected")
            rest = fh.read(max(0, max_bytes - len(sample)))
        raw = sample + rest
        text = None
        encoding_used = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw.decode(encoding)
                encoding_used = encoding
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return _path_error("filesystem.read", resolved, "unable to decode text safely")
        truncated = len(text) > max_chars or resolved.stat().st_size > max_bytes
        text = text[:max_chars]
        return ToolResult(
            "filesystem.read",
            True,
            {
                "path": str(resolved),
                "text": text,
                "encoding": encoding_used,
                "truncated": truncated,
                "chars": len(text),
                "size_bytes": resolved.stat().st_size,
            },
            None,
            {"resolved_target": str(resolved), "max_bytes": max_bytes, "max_chars": max_chars},
        )
    except PermissionError:
        return _path_error("filesystem.read", resolved, "permission denied")
    except OSError as exc:
        return _path_error("filesystem.read", resolved, str(exc))


def _iter_files(root: Path, *, policy: LocalPathPolicy) -> Iterator[Path]:
    start = time.monotonic()
    files_seen = 0
    root_depth = len(root.parts)
    stack = [root]
    while stack:
        if time.monotonic() - start > policy.timeout_seconds:
            return
        current = stack.pop()
        depth = len(current.parts) - root_depth
        if depth > policy.max_depth:
            continue
        try:
            children = list(current.iterdir())
        except (PermissionError, OSError):
            continue
        ignored = {name.lower() for name in policy.ignored_dirs}
        for child in sorted(children, key=lambda p: p.name.lower(), reverse=True):
            if child.is_dir() and depth < policy.max_depth:
                if not policy.include_ignored and child.name.lower() in ignored:
                    continue
                stack.append(child)
            elif child.is_file():
                files_seen += 1
                if files_seen > policy.max_files:
                    return
                yield child


def find_files(
    root: str | Path | None = None,
    *,
    query: str | None = None,
    pattern: str | None = None,
    extension: str | None = None,
    modified_today: bool = False,
    policy: LocalPathPolicy | None = None,
) -> ToolResult:
    policy = policy or LocalPathPolicy()
    resolved = resolve_path(root, base_dir=policy.base_dir)
    if not resolved.exists():
        return _path_error("filesystem.find", resolved, "path does not exist")
    if not resolved.is_dir():
        return _path_error("filesystem.find", resolved, "root is not a directory")
    query_low = (query or "").lower().strip()
    ext = extension.lower().strip() if extension else ""
    if ext and not ext.startswith("."):
        ext = "." + ext
    glob = pattern or "*"
    today = datetime.now().date()
    matches = []
    for file in _iter_files(resolved, policy=policy):
        name_low = file.name.lower()
        if query_low and query_low not in name_low:
            continue
        if ext and file.suffix.lower() != ext:
            continue
        if glob and not fnmatch.fnmatch(file.name, glob):
            continue
        if modified_today and datetime.fromtimestamp(file.stat().st_mtime).date() != today:
            continue
        matches.append(_file_info(file))
        if len(matches) >= policy.max_results:
            break
    matches.sort(key=lambda item: str(item.get("path", "")).lower())
    return ToolResult(
        "filesystem.find",
        True,
        {"root": str(resolved), "matches": matches, "match_count": len(matches)},
        None,
        {"resolved_target": str(resolved), "max_depth": policy.max_depth, "max_files": policy.max_files},
    )


def search_text(
    root: str | Path | None,
    query: str,
    *,
    policy: LocalPathPolicy | None = None,
    extension: str | None = None,
    max_file_bytes: int = 200_000,
) -> ToolResult:
    policy = policy or LocalPathPolicy()
    resolved = resolve_path(root, base_dir=policy.base_dir)
    if not resolved.exists():
        return _path_error("filesystem.search_text", resolved, "path does not exist")
    needle = str(query or "").strip()
    if not needle:
        return ToolResult("filesystem.search_text", False, None, "query is empty", {"resolved_target": str(resolved)})
    roots = [resolved] if resolved.is_file() else list(_iter_files(resolved, policy=policy)) if resolved.is_dir() else []
    if not roots:
        return _path_error("filesystem.search_text", resolved, "path is not searchable")
    ext = extension.lower().strip() if extension else ""
    if ext and not ext.startswith("."):
        ext = "." + ext
    results = []
    for file in roots:
        if ext and file.suffix.lower() != ext:
            continue
        if file.suffix.lower() not in TEXT_EXTENSIONS and file.stat().st_size > max_file_bytes:
            continue
        read = read_text_file(file, policy=policy, max_bytes=max_file_bytes, max_chars=max_file_bytes)
        if not read.success:
            continue
        text = read.data["text"]
        low = text.lower()
        needle_low = needle.lower()
        if needle_low not in low:
            continue
        lines = []
        for index, line in enumerate(text.splitlines(), start=1):
            if needle_low in line.lower():
                lines.append({"line": index, "text": line[:300]})
                if len(lines) >= 5:
                    break
        results.append({"path": str(file), "matches": lines})
        if len(results) >= policy.max_results:
            break
    return ToolResult(
        "filesystem.search_text",
        True,
        {"root": str(resolved), "query": needle, "results": results, "result_count": len(results)},
        None,
        {"resolved_target": str(resolved), "max_depth": policy.max_depth, "max_files": policy.max_files},
    )


__all__ = [
    "DEFAULT_IGNORED_DIRS",
    "LocalPathPolicy",
    "resolve_path",
    "list_directory",
    "find_files",
    "get_file_info",
    "read_text_file",
    "search_text",
]

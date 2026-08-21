from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from ..config import ROOT
from ..tools.filesystem import DEFAULT_IGNORED_DIRS, resolve_path
from .policy import blocked_reason, normalized, risk_for_tool
from .types import ActionPlan, ActionResult, ActionRisk, ActionStatus, TargetSnapshot

MAX_HASH_BYTES = 1_000_000
PATH_TOKEN_RE = re.compile(r'"([^"]{1,500})"|\'([^\']{1,500})\'|([A-Za-z]:\\[^\s"\']+|(?:\.{1,2}[\\/][^\s"\']+)|[A-Za-z0-9_. -]+\.[A-Za-z0-9_]{1,12})')


def _result(status: ActionStatus, error: str, metadata: dict[str, Any] | None = None) -> ActionResult:
    return ActionResult("", status, [], error, False, metadata or {})


def _inside_base(path: Path, base_dir: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(base_dir.resolve(strict=False))
        return True
    except ValueError:
        return False


def _snapshot(path: Path) -> TargetSnapshot:
    resolved = path.resolve(strict=False)
    if not resolved.exists():
        return TargetSnapshot(str(resolved), False)
    stat = resolved.stat()
    sha = None
    if resolved.is_file() and stat.st_size <= MAX_HASH_BYTES:
        sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return TargetSnapshot(
        str(resolved),
        True,
        resolved.is_file(),
        resolved.is_dir(),
        stat.st_size,
        stat.st_mtime_ns,
        sha,
    )


def snapshot_matches(snapshot: TargetSnapshot) -> bool:
    current = _snapshot(Path(snapshot.path))
    return current == snapshot


def _canonical_fingerprint(tool: str, arguments: dict[str, Any], targets: list[str], risk: ActionRisk, reversible: bool, overwrite: bool, metadata: dict[str, TargetSnapshot], workspace_root: str | None = None) -> str:
    payload = {
        "tool": tool,
        "arguments": arguments,
        "resolved_targets": targets,
        "risk": risk.value,
        "reversible": reversible,
        "overwrite": overwrite,
        "target_metadata": {key: value.to_dict() for key, value in sorted(metadata.items())},
        "workspace_root": workspace_root,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _make_plan(tool: str, arguments: dict[str, Any], targets: list[Path], summary: str, *, base_dir: Path) -> ActionPlan | ActionResult:
    risk = risk_for_tool(tool)
    if risk is None:
        return _result(ActionStatus.UNSUPPORTED, f"unsupported action tool: {tool}")
    resolved = [str(path.resolve(strict=False)) for path in targets]
    for path in targets:
        if not _inside_base(path, base_dir):
            return _result(ActionStatus.BLOCKED, "write target is outside the approved project root", {"path": str(path)})
    metadata = {str(path.resolve(strict=False)): _snapshot(path) for path in targets}
    fingerprint = _canonical_fingerprint(tool, arguments, resolved, risk, True, False, metadata, str(base_dir.resolve(strict=False)))
    return ActionPlan(
        action_id=uuid.uuid4().hex[:12],
        tool=tool,
        arguments=arguments,
        resolved_targets=resolved,
        risk=risk,
        reversible=True,
        overwrite=False,
        summary=summary,
        fingerprint=fingerprint,
        target_metadata=metadata,
    )


def _path_candidates(text: str) -> list[str]:
    values: list[str] = []
    for match in PATH_TOKEN_RE.finditer(text):
        value = next(group for group in match.groups() if group)
        cleaned = value.strip().strip(".,;:!? ")
        if cleaned:
            values.append(cleaned)
    return values


def _clean_path_fragment(value: str) -> str:
    value = re.sub(r"^(?:a|al|en|hacia|para|como)\s+", "", value.strip(), flags=re.I)
    value = re.sub(r"\s+(?:sin sobrescribir|porfa|por favor)$", "", value, flags=re.I).strip()
    return value.strip('"\' ')


def _resolve_write_path(value: str, *, base_dir: Path, must_exist: bool = False, allow_missing_source: bool = False) -> Path | ActionResult:
    cleaned = _clean_path_fragment(value)
    if not cleaned:
        return _result(ActionStatus.AMBIGUOUS, "missing path")
    direct = resolve_path(cleaned, base_dir=base_dir)
    if not _inside_base(direct, base_dir):
        return _result(ActionStatus.BLOCKED, "path is outside the approved project root", {"path": str(direct)})
    if direct.exists() or not must_exist:
        return direct
    if allow_missing_source:
        return direct
    if any(sep in cleaned for sep in ("\\", "/")):
        return _result(ActionStatus.FAILED, "source path does not exist", {"path": str(direct)})

    ignored = {name.lower() for name in DEFAULT_IGNORED_DIRS}
    matches: list[Path] = []
    for child in base_dir.rglob(cleaned):
        if any(part.lower() in ignored for part in child.parts):
            continue
        matches.append(child)
        if len(matches) > 1:
            break
    if len(matches) == 1:
        return matches[0].resolve(strict=False)
    if len(matches) > 1:
        return _result(ActionStatus.AMBIGUOUS, "multiple paths match that reference")
    return _result(ActionStatus.FAILED, "source path does not exist", {"path": str(direct)})


def _target_available(path: Path) -> ActionResult | None:
    if path.exists():
        return _result(ActionStatus.FAILED, "destination already exists; overwrite is disabled", {"path": str(path)})
    return None


def is_undo_intent(prompt: str) -> bool:
    low = normalized(prompt)
    return bool(re.search(r"\b(deshace|deshacelo|deshacer|undo|reverti|revertir)\b", low))


def is_local_action_intent(prompt: str) -> bool:
    low = normalized(prompt)
    if is_undo_intent(prompt):
        return True
    if blocked_reason(prompt):
        return True
    return bool(re.search(
        r"\b(crea|creame|crear|mkdir|carpeta|directorio|archivo|copia|copiar|copiame|move|mueve|mover|moveme|"
        r"renombra|renombrar|renombrame|reemplaza|reemplazar|append|agrega|insertar|edita|editar)\b",
        low,
    ))


def _parse_binary_paths(raw: str, verbs: str) -> tuple[str, str] | None:
    pattern = rf"\b(?:{verbs})\b\s+(.+?)\s+(?:a|al|hacia|en|como)\s+(.+)$"
    match = re.search(pattern, raw, flags=re.I)
    if not match:
        return None
    return _clean_path_fragment(match.group(1)), _clean_path_fragment(match.group(2))


def build_action_plan(prompt: str, *, base_dir: Path | None = None) -> ActionPlan | ActionResult:
    base = (base_dir or ROOT).resolve(strict=False)
    raw = str(prompt or "").strip()
    low = normalized(raw)
    if not raw:
        return _result(ActionStatus.AMBIGUOUS, "empty action request")
    blocked = blocked_reason(raw)
    if blocked:
        return _result(ActionStatus.BLOCKED, blocked)
    if is_undo_intent(raw):
        from .undo import build_undo_plan

        return build_undo_plan(base_dir=base)

    if re.search(r"\b(crea|creame|crear|mkdir)\b", low) and re.search(r"\b(carpeta|directorio|folder)\b", low):
        match = re.search(r"\b(?:carpeta|directorio|folder)\b\s+(.+)$", raw, flags=re.I)
        if not match:
            return _result(ActionStatus.AMBIGUOUS, "missing directory path")
        target = _resolve_write_path(match.group(1), base_dir=base)
        if isinstance(target, ActionResult):
            return target
        exists = _target_available(target)
        if exists:
            return exists
        return _make_plan(
            "filesystem.create_directory",
            {"path": str(target)},
            [target],
            f"Create directory {target}",
            base_dir=base,
        )

    if re.search(r"\b(crea|creame|crear)\b", low) and re.search(r"\b(archivo|file)\b", low):
        path_match = re.search(r"\b(?:archivo|file)\b\s+(.+?)(?:\s+con\s+contenido\s+|\s+contenido:\s*|$)(.*)$", raw, flags=re.I | re.S)
        if not path_match:
            return _result(ActionStatus.AMBIGUOUS, "missing file path")
        target = _resolve_write_path(path_match.group(1), base_dir=base)
        if isinstance(target, ActionResult):
            return target
        exists = _target_available(target)
        if exists:
            return exists
        content = path_match.group(2).strip()
        if content.startswith(("'", '"')) and content.endswith(("'", '"')):
            content = content[1:-1]
        return _make_plan(
            "filesystem.create_text_file",
            {"path": str(target), "content": content},
            [target],
            f"Create text file {target}",
            base_dir=base,
        )

    parsed = _parse_binary_paths(raw, "copia|copiar|copiame|copy")
    if parsed:
        source = _resolve_write_path(parsed[0], base_dir=base, must_exist=True)
        if isinstance(source, ActionResult):
            return source
        target = _resolve_write_path(parsed[1], base_dir=base)
        if isinstance(target, ActionResult):
            return target
        exists = _target_available(target)
        if exists:
            return exists
        return _make_plan(
            "filesystem.copy_file",
            {"source": str(source), "destination": str(target)},
            [source, target],
            f"Copy {source} to {target}",
            base_dir=base,
        )

    parsed = _parse_binary_paths(raw, "mueve|mover|moveme|move")
    if parsed:
        source = _resolve_write_path(parsed[0], base_dir=base, must_exist=True)
        if isinstance(source, ActionResult):
            return source
        target = _resolve_write_path(parsed[1], base_dir=base)
        if isinstance(target, ActionResult):
            return target
        exists = _target_available(target)
        if exists:
            return exists
        return _make_plan(
            "filesystem.move_file",
            {"source": str(source), "destination": str(target)},
            [source, target],
            f"Move {source} to {target}",
            base_dir=base,
        )

    parsed = _parse_binary_paths(raw, "renombra|renombrar|renombrame|rename")
    if parsed:
        source = _resolve_write_path(parsed[0], base_dir=base, must_exist=True)
        if isinstance(source, ActionResult):
            return source
        target = _resolve_write_path(parsed[1], base_dir=base)
        if isinstance(target, ActionResult):
            return target
        exists = _target_available(target)
        if exists:
            return exists
        return _make_plan(
            "filesystem.rename_file",
            {"source": str(source), "destination": str(target)},
            [source, target],
            f"Rename {source} to {target}",
            base_dir=base,
        )

    if re.search(r"\b(reemplaza|reemplazar|replace)\b", low):
        quoted = re.findall(r'"([^"]*)"|\'([^\']*)\'', raw)
        quoted_values = [a or b for a, b in quoted]
        if len(quoted_values) >= 3:
            old_text, new_text, path_text = quoted_values[0], quoted_values[1], quoted_values[2]
        elif len(quoted_values) >= 2:
            old_text, new_text = quoted_values[0], quoted_values[1]
            path_match = re.search(r"\b(?:en|dentro de)\s+(.+)$", raw, flags=re.I)
            if not path_match:
                return _result(ActionStatus.AMBIGUOUS, "missing file path for replace_exact")
            paths = _path_candidates(path_match.group(1))
            path_text = paths[-1] if paths else path_match.group(1)
        else:
            return _result(ActionStatus.AMBIGUOUS, "replace_exact requires quoted old and new text")
        target = _resolve_write_path(path_text, base_dir=base, must_exist=True)
        if isinstance(target, ActionResult):
            return target
        if not target.is_file():
            return _result(ActionStatus.FAILED, "edit target is not a file", {"path": str(target)})
        try:
            text = target.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            return _result(ActionStatus.FAILED, "edit target is not safely decodable as text", {"path": str(target)})
        count = text.count(old_text)
        if count == 0:
            return _result(ActionStatus.FAILED, "old text does not exist exactly once", {"matches": 0})
        if count > 1:
            return _result(ActionStatus.AMBIGUOUS, "old text appears more than once", {"matches": count})
        return _make_plan(
            "filesystem.edit_text_file",
            {"path": str(target), "operation": "replace_exact", "old_text": old_text, "new_text": new_text},
            [target],
            f"Replace exact text in {target}",
            base_dir=base,
        )

    return _result(ActionStatus.UNSUPPORTED, "local action is not supported in v2")


__all__ = ["build_action_plan", "is_local_action_intent", "is_undo_intent", "snapshot_matches"]

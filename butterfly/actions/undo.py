from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import STATE_DIR
from .types import ActionPlan, ActionResult, ActionRisk, ActionStatus, TargetSnapshot

LEDGER_PATH = STATE_DIR / "action_ledger.jsonl"
UNDO_DIR = STATE_DIR / "undo"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_entries(ledger_path: Path | None = None) -> list[dict[str, Any]]:
    path = ledger_path or LEDGER_PATH
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def _write_entries(entries: list[dict[str, Any]], ledger_path: Path | None = None) -> None:
    path = ledger_path or LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=True, sort_keys=True) for row in entries)
    if text:
        text += "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _append_entry(entry: dict[str, Any], ledger_path: Path | None = None) -> None:
    path = ledger_path or LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=True, sort_keys=True) + "\n")


def record_action(plan: ActionPlan, result: ActionResult, *, before: dict[str, TargetSnapshot], after: dict[str, TargetSnapshot], undo: dict[str, Any], ledger_path: Path | None = None) -> None:
    entry = {
        "operation_id": plan.action_id,
        "timestamp": _now(),
        "tool": plan.tool,
        "fingerprint": plan.fingerprint,
        "before": {key: value.to_dict() for key, value in before.items()},
        "after": {key: value.to_dict() for key, value in after.items()},
        "arguments": dict(plan.arguments),
        "changed_paths": list(result.changed_paths),
        "reversible": bool(result.undo_available),
        "undo": dict(undo),
        "undo_status": "available" if result.undo_available else "unavailable",
    }
    _append_entry(entry, ledger_path=ledger_path)


def _result_from_plan(plan: ActionPlan, status: ActionStatus, changed: list[str] | None = None, error: str | None = None, undo_available: bool = False, metadata: dict[str, Any] | None = None) -> ActionResult:
    return ActionResult(plan.action_id, status, changed or [], error, undo_available, metadata or {})


def latest_reversible_entry(*, ledger_path: Path | None = None) -> tuple[int, dict[str, Any]] | None:
    entries = _read_entries(ledger_path=ledger_path)
    for index in range(len(entries) - 1, -1, -1):
        entry = entries[index]
        if entry.get("reversible") and entry.get("undo_status") == "available":
            return index, entry
    return None


def build_undo_plan(*, base_dir: Path | None = None, ledger_path: Path | None = None) -> ActionPlan | ActionResult:
    latest = latest_reversible_entry(ledger_path=ledger_path)
    if latest is None:
        return ActionResult("", ActionStatus.FAILED, [], "no reversible action is available", False, {})
    index, entry = latest
    paths = [Path(path) for path in entry.get("changed_paths", [])]
    metadata = {}
    resolved = []
    from .planner import _canonical_fingerprint, _inside_base, _snapshot

    base = (base_dir or Path.cwd()).resolve(strict=False)
    for path in paths:
        resolved_path = path.resolve(strict=False)
        if base_dir is not None and not _inside_base(resolved_path, base):
            return ActionResult("", ActionStatus.BLOCKED, [], "undo target is outside the approved project root", False, {"path": str(resolved_path)})
        resolved.append(str(resolved_path))
        metadata[str(resolved_path)] = _snapshot(resolved_path)
    arguments = {"operation_id": entry.get("operation_id"), "ledger_index": index}
    fingerprint = _canonical_fingerprint("filesystem.undo_last", arguments, resolved, ActionRisk.REVERSIBLE_WRITE, True, False, metadata)
    return ActionPlan(
        action_id=f"undo-{entry.get('operation_id')}",
        tool="filesystem.undo_last",
        arguments=arguments,
        resolved_targets=resolved,
        risk=ActionRisk.REVERSIBLE_WRITE,
        reversible=True,
        overwrite=False,
        summary=f"Undo last reversible action: {entry.get('tool')} {entry.get('operation_id')}",
        fingerprint=fingerprint,
        target_metadata=metadata,
    )


def _mark_undone(index: int, *, ledger_path: Path | None = None) -> None:
    entries = _read_entries(ledger_path=ledger_path)
    if index < 0 or index >= len(entries):
        return
    entries[index]["undo_status"] = "undone"
    entries[index]["undone_at"] = _now()
    _write_entries(entries, ledger_path=ledger_path)


def _snapshot_from_dict(value: dict[str, Any]) -> TargetSnapshot:
    return TargetSnapshot(
        path=str(value.get("path")),
        exists=bool(value.get("exists")),
        is_file=bool(value.get("is_file")),
        is_dir=bool(value.get("is_dir")),
        size=value.get("size"),
        modified_ns=value.get("modified_ns"),
        sha256=value.get("sha256"),
    )


def _hash_matches(path: Path, expected: dict[str, Any]) -> bool:
    from .planner import _snapshot

    current = _snapshot(path)
    expected_snapshot = _snapshot_from_dict(expected)
    return current.sha256 == expected_snapshot.sha256 and current.exists == expected_snapshot.exists


def execute_undo_plan(plan: ActionPlan, *, ledger_path: Path | None = None) -> ActionResult:
    if plan.tool != "filesystem.undo_last":
        return _result_from_plan(plan, ActionStatus.UNSUPPORTED, error="not an undo plan")
    entries = _read_entries(ledger_path=ledger_path)
    index = int(plan.arguments.get("ledger_index", -1))
    if index < 0 or index >= len(entries):
        return _result_from_plan(plan, ActionStatus.FAILED, error="undo ledger entry not found")
    entry = entries[index]
    if entry.get("operation_id") != plan.arguments.get("operation_id") or entry.get("undo_status") != "available":
        return _result_from_plan(plan, ActionStatus.CANCELLED, error="undo plan is stale")

    undo = entry.get("undo") or {}
    kind = undo.get("kind")
    changed: list[str] = []
    try:
        if kind in {"remove_created_file", "remove_copied_file"}:
            path = Path(undo["path"])
            after = entry.get("after", {}).get(str(path.resolve(strict=False)), {})
            if not path.is_file() or not _hash_matches(path, after):
                return _result_from_plan(plan, ActionStatus.CANCELLED, error="created file changed after action")
            path.unlink()
            changed.append(str(path.resolve(strict=False)))
        elif kind == "remove_created_directory":
            path = Path(undo["path"])
            if not path.is_dir() or any(path.iterdir()):
                return _result_from_plan(plan, ActionStatus.CANCELLED, error="created directory is no longer empty")
            path.rmdir()
            changed.append(str(path.resolve(strict=False)))
        elif kind in {"move_back", "rename_back"}:
            source = Path(undo["current_path"])
            destination = Path(undo["original_path"])
            after = entry.get("after", {}).get(str(source.resolve(strict=False)), {})
            if not source.exists() or destination.exists() or not _hash_matches(source, after):
                return _result_from_plan(plan, ActionStatus.CANCELLED, error="moved file changed or original path is occupied")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            changed.extend([str(source.resolve(strict=False)), str(destination.resolve(strict=False))])
        elif kind == "restore_snapshot":
            path = Path(undo["path"])
            backup = Path(undo["backup_path"])
            after = entry.get("after", {}).get(str(path.resolve(strict=False)), {})
            if not path.is_file() or not backup.is_file() or not _hash_matches(path, after):
                return _result_from_plan(plan, ActionStatus.CANCELLED, error="edited file changed after action")
            shutil.copy2(backup, path)
            changed.append(str(path.resolve(strict=False)))
        else:
            return _result_from_plan(plan, ActionStatus.FAILED, error="unsupported undo kind")
    except OSError as exc:
        return _result_from_plan(plan, ActionStatus.FAILED, error=str(exc))

    _mark_undone(index, ledger_path=ledger_path)
    return _result_from_plan(plan, ActionStatus.SUCCESS, changed=changed, undo_available=False, metadata={"undone_operation_id": entry.get("operation_id")})


__all__ = ["LEDGER_PATH", "UNDO_DIR", "build_undo_plan", "execute_undo_plan", "latest_reversible_entry", "record_action"]

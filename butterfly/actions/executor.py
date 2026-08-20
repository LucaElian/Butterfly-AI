from __future__ import annotations

import shutil
from pathlib import Path

from .planner import _snapshot, snapshot_matches
from .types import ActionPlan, ActionResult, ActionStatus, TargetSnapshot
from .undo import UNDO_DIR, record_action


def _result(plan: ActionPlan, status: ActionStatus, *, changed: list[str] | None = None, error: str | None = None, undo_available: bool = False, metadata: dict | None = None) -> ActionResult:
    return ActionResult(plan.action_id, status, changed or [], error, undo_available, metadata or {})


def _revalidate(plan: ActionPlan) -> ActionResult | None:
    for snapshot in plan.target_metadata.values():
        if not snapshot_matches(snapshot):
            return _result(plan, ActionStatus.CANCELLED, error="filesystem changed after confirmation; build a new plan")
    return None


def _after(paths: list[Path]) -> dict[str, TargetSnapshot]:
    return {str(path.resolve(strict=False)): _snapshot(path) for path in paths}


def _undo_dir(ledger_path: Path | None) -> Path:
    if ledger_path is not None:
        return Path(ledger_path).with_suffix("").with_name(Path(ledger_path).stem + "_undo")
    return UNDO_DIR


def execute_plan(plan: ActionPlan, *, ledger_path: Path | None = None) -> ActionResult:
    stale = _revalidate(plan)
    if stale is not None:
        return stale
    before = dict(plan.target_metadata)
    changed: list[str] = []
    undo: dict = {"kind": "none"}

    try:
        if plan.tool == "filesystem.create_directory":
            path = Path(plan.arguments["path"])
            if path.exists():
                return _result(plan, ActionStatus.FAILED, error="destination already exists; overwrite is disabled")
            path.mkdir(parents=False, exist_ok=False)
            changed.append(str(path.resolve(strict=False)))
            undo = {"kind": "remove_created_directory", "path": str(path.resolve(strict=False))}

        elif plan.tool == "filesystem.create_text_file":
            path = Path(plan.arguments["path"])
            if path.exists():
                return _result(plan, ActionStatus.FAILED, error="destination already exists; overwrite is disabled")
            if not path.parent.exists():
                return _result(plan, ActionStatus.FAILED, error="parent directory does not exist")
            path.write_text(str(plan.arguments.get("content", "")), encoding="utf-8")
            changed.append(str(path.resolve(strict=False)))
            undo = {"kind": "remove_created_file", "path": str(path.resolve(strict=False))}

        elif plan.tool == "filesystem.copy_file":
            source = Path(plan.arguments["source"])
            destination = Path(plan.arguments["destination"])
            if not source.is_file():
                return _result(plan, ActionStatus.FAILED, error="source is not a file")
            if destination.exists():
                return _result(plan, ActionStatus.FAILED, error="destination already exists; overwrite is disabled")
            if not destination.parent.exists():
                return _result(plan, ActionStatus.FAILED, error="parent directory does not exist")
            shutil.copy2(source, destination)
            changed.append(str(destination.resolve(strict=False)))
            undo = {"kind": "remove_copied_file", "path": str(destination.resolve(strict=False))}

        elif plan.tool in {"filesystem.move_file", "filesystem.rename_file"}:
            source = Path(plan.arguments["source"])
            destination = Path(plan.arguments["destination"])
            if not source.exists():
                return _result(plan, ActionStatus.FAILED, error="source path does not exist")
            if destination.exists():
                return _result(plan, ActionStatus.FAILED, error="destination already exists; overwrite is disabled")
            if not destination.parent.exists():
                return _result(plan, ActionStatus.FAILED, error="parent directory does not exist")
            shutil.move(str(source), str(destination))
            changed.extend([str(source.resolve(strict=False)), str(destination.resolve(strict=False))])
            undo = {
                "kind": "rename_back" if plan.tool == "filesystem.rename_file" else "move_back",
                "current_path": str(destination.resolve(strict=False)),
                "original_path": str(source.resolve(strict=False)),
            }

        elif plan.tool == "filesystem.edit_text_file":
            path = Path(plan.arguments["path"])
            if plan.arguments.get("operation") != "replace_exact":
                return _result(plan, ActionStatus.UNSUPPORTED, error="only replace_exact is supported")
            old_text = str(plan.arguments.get("old_text", ""))
            new_text = str(plan.arguments.get("new_text", ""))
            text = path.read_text(encoding="utf-8-sig")
            count = text.count(old_text)
            if count == 0:
                return _result(plan, ActionStatus.FAILED, error="old text does not exist exactly once")
            if count > 1:
                return _result(plan, ActionStatus.AMBIGUOUS, error="old text appears more than once")
            backup_dir = _undo_dir(ledger_path) / plan.action_id
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = backup_dir / "before.txt"
            shutil.copy2(path, backup_path)
            updated = text.replace(old_text, new_text, 1)
            path.write_text(updated, encoding="utf-8")
            if path.read_text(encoding="utf-8") != updated:
                return _result(plan, ActionStatus.FAILED, error="post-edit verification failed")
            changed.append(str(path.resolve(strict=False)))
            undo = {"kind": "restore_snapshot", "path": str(path.resolve(strict=False)), "backup_path": str(backup_path.resolve(strict=False))}

        else:
            return _result(plan, ActionStatus.UNSUPPORTED, error="action tool is not registered")
    except OSError as exc:
        return _result(plan, ActionStatus.FAILED, error=str(exc))

    after = _after([Path(path) for path in plan.resolved_targets])
    result = _result(plan, ActionStatus.SUCCESS, changed=changed, undo_available=True)
    record_action(plan, result, before=before, after=after, undo=undo, ledger_path=ledger_path)
    return result


__all__ = ["execute_plan"]

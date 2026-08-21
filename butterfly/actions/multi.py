from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import CONFIG_DIR, ROOT, STATE_DIR, load_json
from ..tools.filesystem import DEFAULT_IGNORED_DIRS, resolve_path
from .executor import execute_plan
from .planner import _inside_base, _make_plan, _snapshot, snapshot_matches
from .policy import blocked_reason, normalized
from .types import ActionPlan, ActionResult, ActionRisk, ActionStatus, TargetSnapshot
from .undo import execute_undo_plan

TRANSACTION_LEDGER_PATH = STATE_DIR / "transaction_ledger.jsonl"
DEFAULT_MAX_ACTIONS_PER_PLAN = 25
DEFAULT_MAX_FILES_AFFECTED = 25

def _configured_limits(max_actions_per_plan: int | None, max_files_affected: int | None) -> tuple[int, int]:
    cfg = load_json(CONFIG_DIR / "local_tools.json", {})
    multi = cfg.get("multi_actions", {}) if isinstance(cfg, dict) else {}
    actions = max_actions_per_plan if max_actions_per_plan is not None else multi.get("max_actions_per_plan", DEFAULT_MAX_ACTIONS_PER_PLAN)
    files = max_files_affected if max_files_affected is not None else multi.get("max_files_affected", DEFAULT_MAX_FILES_AFFECTED)
    return max(1, int(actions)), max(1, int(files))

class TransactionStatus(str, Enum):
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    SUCCESS = "SUCCESS"
    FAILED_BEFORE_EXECUTION = "FAILED_BEFORE_EXECUTION"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    ROLLED_BACK = "ROLLED_BACK"
    ROLLBACK_FAILED = "ROLLBACK_FAILED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"
    AMBIGUOUS = "AMBIGUOUS"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class PlannedAction:
    index: int
    action_id: str
    tool: str
    arguments: dict[str, Any]
    risk: ActionRisk
    reversible: bool
    overwrite: bool
    resolved_targets: list[str]
    preconditions: dict[str, TargetSnapshot] = field(default_factory=dict)
    summary: str = ""
    fingerprint: str = ""

    def to_action_plan(self) -> ActionPlan:
        return ActionPlan(
            action_id=self.action_id,
            tool=self.tool,
            arguments=dict(self.arguments),
            resolved_targets=list(self.resolved_targets),
            risk=self.risk,
            reversible=self.reversible,
            overwrite=self.overwrite,
            summary=self.summary,
            fingerprint=self.fingerprint,
            target_metadata=dict(self.preconditions),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["risk"] = self.risk.value
        payload["preconditions"] = {key: value.to_dict() for key, value in self.preconditions.items()}
        return payload


@dataclass(frozen=True)
class MultiActionPlan:
    plan_id: str
    actions: list[PlannedAction]
    resolved_targets: list[str]
    risk: ActionRisk
    fully_reversible: bool
    summary: str
    fingerprint: str
    max_actions_per_plan: int = DEFAULT_MAX_ACTIONS_PER_PLAN
    max_files_affected: int = DEFAULT_MAX_FILES_AFFECTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "actions": [action.to_dict() for action in self.actions],
            "resolved_targets": list(self.resolved_targets),
            "risk": self.risk.value,
            "fully_reversible": self.fully_reversible,
            "summary": self.summary,
            "fingerprint": self.fingerprint,
            "max_actions_per_plan": self.max_actions_per_plan,
            "max_files_affected": self.max_files_affected,
        }


@dataclass(frozen=True)
class TransactionResult:
    transaction_id: str
    status: TransactionStatus
    completed_actions: list[str] = field(default_factory=list)
    changed_paths: list[str] = field(default_factory=list)
    error: str | None = None
    rollback_status: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, TransactionStatus):
            object.__setattr__(self, "status", TransactionStatus(str(self.status)))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


PlanBuildResult = MultiActionPlan | TransactionResult


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tx_result(status: TransactionStatus, error: str, metadata: dict[str, Any] | None = None) -> TransactionResult:
    return TransactionResult("", status, [], [], error, None, metadata or {})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=True, sort_keys=True) for row in rows)
    if text:
        text += "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _transaction_ledger(ledger_path: Path | None = None) -> Path:
    return ledger_path or TRANSACTION_LEDGER_PATH


def _action_ledger_for_transaction(ledger_path: Path | None, transaction_id: str) -> Path:
    if ledger_path is None:
        return STATE_DIR / "transactions" / transaction_id / "action_ledger.jsonl"
    return Path(ledger_path).with_suffix("").with_name(Path(ledger_path).stem + f"_{transaction_id}_actions.jsonl")


def _canonical_multi_fingerprint(actions: list[PlannedAction], resolved_targets: list[str], risk: ActionRisk, fully_reversible: bool, limits: tuple[int, int]) -> str:
    payload = {
        "actions": [action.to_dict() for action in actions],
        "resolved_targets": list(resolved_targets),
        "risk": risk.value,
        "fully_reversible": fully_reversible,
        "limits": list(limits),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _planned_from_action(index: int, plan: ActionPlan) -> PlannedAction:
    return PlannedAction(
        index=index,
        action_id=plan.action_id,
        tool=plan.tool,
        arguments=dict(plan.arguments),
        risk=plan.risk,
        reversible=plan.reversible,
        overwrite=plan.overwrite,
        resolved_targets=list(plan.resolved_targets),
        preconditions=dict(plan.target_metadata),
        summary=plan.summary,
        fingerprint=plan.fingerprint,
    )


def _make_multi(actions: list[ActionPlan], summary: str, *, max_actions_per_plan: int, max_files_affected: int) -> MultiActionPlan | TransactionResult:
    if len(actions) == 0:
        return _tx_result(TransactionStatus.AMBIGUOUS, "multi-action request resolved to no actions")
    if len(actions) > max_actions_per_plan:
        return _tx_result(TransactionStatus.BLOCKED, "multi-action plan exceeds max_actions_per_plan", {"actions": len(actions), "limit": max_actions_per_plan})
    planned = [_planned_from_action(index, action) for index, action in enumerate(actions, start=1)]
    resolved_targets = sorted({target for action in planned for target in action.resolved_targets})
    if len(resolved_targets) > max_files_affected:
        return _tx_result(TransactionStatus.BLOCKED, "multi-action plan exceeds max_files_affected", {"files": len(resolved_targets), "limit": max_files_affected})
    fully_reversible = all(action.reversible for action in planned)
    if not fully_reversible:
        return _tx_result(TransactionStatus.BLOCKED, "multi-action plans must be fully reversible")
    risk = ActionRisk.REVERSIBLE_WRITE if any(action.risk == ActionRisk.REVERSIBLE_WRITE for action in planned) else ActionRisk.LOW_RISK_WRITE
    fingerprint = _canonical_multi_fingerprint(planned, resolved_targets, risk, fully_reversible, (max_actions_per_plan, max_files_affected))
    return MultiActionPlan(
        plan_id=uuid.uuid4().hex[:12],
        actions=planned,
        resolved_targets=resolved_targets,
        risk=risk,
        fully_reversible=fully_reversible,
        summary=summary,
        fingerprint=fingerprint,
        max_actions_per_plan=max_actions_per_plan,
        max_files_affected=max_files_affected,
    )


def _safe_child_dir(base: Path, name: str) -> Path | TransactionResult:
    cleaned = name.strip().strip('"\' ')
    if not cleaned or any(sep in cleaned for sep in ("/", "\\")):
        return _tx_result(TransactionStatus.AMBIGUOUS, "missing or ambiguous directory name")
    target = resolve_path(cleaned, base_dir=base)
    if not _inside_base(target, base):
        return _tx_result(TransactionStatus.BLOCKED, "directory target is outside the approved project root")
    return target


def _iter_matching_files(base: Path, extension: str) -> list[Path]:
    ignored = {name.lower() for name in DEFAULT_IGNORED_DIRS}
    matches = []
    for child in sorted(base.iterdir(), key=lambda item: item.name.lower()):
        if child.is_file() and child.suffix.lower() == extension.lower() and not any(part.lower() in ignored for part in child.parts):
            matches.append(child.resolve(strict=False))
    return matches


def _validate_no_destination_collisions(destinations: list[Path]) -> TransactionResult | None:
    seen: set[str] = set()
    for destination in destinations:
        key = str(destination.resolve(strict=False)).lower()
        if key in seen:
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "destination collision inside multi-action plan", {"path": str(destination)})
        seen.add(key)
        if destination.exists():
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "destination already exists; overwrite is disabled", {"path": str(destination)})
    return None


def _build_create_dir_and_transfer(raw: str, *, base: Path, move: bool, max_actions_per_plan: int, max_files_affected: int) -> PlanBuildResult | None:
    low = normalized(raw)
    verb = r"mov[eé]|mueve|mover|moveme" if move else r"copia|copi[aá]|copiar|copiame|copy"
    if not re.search(r"\b(crea|creame|crear)\b", low):
        return None
    if not re.search(rf"\b({verb})\b", low):
        return None

    dir_match = re.search(r"\b(?:crea|cre[aá]|creame|cre[aá]me|crear)\s+([A-Za-z0-9_. -]{1,80}?)(?:\s+y\s+|\s+and\s+)", raw, flags=re.I)
    if not dir_match:
        dir_match = re.search(r"\b(?:carpeta|directorio|folder)\s+([A-Za-z0-9_. -]{1,80})", raw, flags=re.I)
    if not dir_match:
        return _tx_result(TransactionStatus.AMBIGUOUS, "missing directory name for multi-action plan")
    directory_name = dir_match.group(1)
    if normalized(directory_name).startswith(("crea ", "creame ", "crear ", "mueve ", "mover ", "copia ", "copiar ")):
        return _tx_result(TransactionStatus.AMBIGUOUS, "missing directory name for multi-action plan")
    directory = _safe_child_dir(base, directory_name)
    if isinstance(directory, TransactionResult):
        return directory
    if directory.exists():
        return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "destination directory already exists; overwrite is disabled", {"path": str(directory)})

    ext_match = re.search(r"\.([A-Za-z0-9_]{1,12})\b", raw)
    explicit_file = re.search(r"\b([A-Za-z0-9_. -]+\.[A-Za-z0-9_]{1,12})\b", raw)
    sources: list[Path]
    if re.search(r"\btodos?\b", low) and ext_match:
        sources = _iter_matching_files(base, "." + ext_match.group(1))
    elif explicit_file:
        source = resolve_path(explicit_file.group(1), base_dir=base)
        if not _inside_base(source, base):
            return _tx_result(TransactionStatus.BLOCKED, "source is outside the approved project root")
        sources = [source.resolve(strict=False)]
    else:
        return _tx_result(TransactionStatus.AMBIGUOUS, "missing concrete source files for multi-action plan")
    sources = [source for source in sources if source != directory]
    if not sources:
        return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "no matching source files found")
    for source in sources:
        if not source.is_file():
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "source file does not exist", {"path": str(source)})
    destinations = [directory / source.name for source in sources]
    collision = _validate_no_destination_collisions(destinations)
    if collision:
        return collision

    create = _make_plan("filesystem.create_directory", {"path": str(directory)}, [directory], f"Create directory {directory}", base_dir=base)
    if isinstance(create, ActionResult):
        return _tx_result(TransactionStatus(create.status.value if create.status.value in TransactionStatus.__members__ else "FAILED_BEFORE_EXECUTION"), create.error or "failed to plan directory", create.metadata)
    actions = [create]
    tool = "filesystem.move_file" if move else "filesystem.copy_file"
    verb_summary = "Move" if move else "Copy"
    for source, destination in zip(sources, destinations):
        action = _make_plan(tool, {"source": str(source), "destination": str(destination)}, [source, destination], f"{verb_summary} {source} to {destination}", base_dir=base)
        if isinstance(action, ActionResult):
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, action.error or "failed to plan transfer", action.metadata)
        actions.append(action)
    return _make_multi(actions, f"Create {directory.name} and {'move' if move else 'copy'} {len(sources)} file(s)", max_actions_per_plan=max_actions_per_plan, max_files_affected=max_files_affected)


def _build_multi_rename(raw: str, *, base: Path, max_actions_per_plan: int, max_files_affected: int) -> PlanBuildResult | None:
    low = normalized(raw)
    if not re.search(r"\b(renombra|renombr[aá]|renombrar|renombrame|rename)\b", low):
        return None
    pairs = re.findall(r"(?:renombra|renombr[aá]|renombrar|rename|y)?\s*([A-Za-z0-9_.-]+\.[A-Za-z0-9_]{1,12})\s+(?:a|como)\s+([A-Za-z0-9_.-]+\.[A-Za-z0-9_]{1,12})", raw, flags=re.I)
    if len(pairs) < 2:
        return None
    actions: list[ActionPlan] = []
    destinations: list[Path] = []
    for source_text, destination_text in pairs:
        source = resolve_path(source_text.strip(), base_dir=base)
        destination = resolve_path(destination_text.strip(), base_dir=base)
        if not _inside_base(source, base) or not _inside_base(destination, base):
            return _tx_result(TransactionStatus.BLOCKED, "rename path is outside the approved project root")
        if not source.is_file():
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "source file does not exist", {"path": str(source)})
        destinations.append(destination)
    collision = _validate_no_destination_collisions(destinations)
    if collision:
        return collision
    for source_text, destination_text in pairs:
        source = resolve_path(source_text.strip(), base_dir=base)
        destination = resolve_path(destination_text.strip(), base_dir=base)
        action = _make_plan("filesystem.rename_file", {"source": str(source), "destination": str(destination)}, [source, destination], f"Rename {source} to {destination}", base_dir=base)
        if isinstance(action, ActionResult):
            return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, action.error or "failed to plan rename", action.metadata)
        actions.append(action)
    return _make_multi(actions, f"Rename {len(actions)} file(s)", max_actions_per_plan=max_actions_per_plan, max_files_affected=max_files_affected)


def is_multi_action_intent(prompt: str) -> bool:
    low = normalized(prompt)
    if "ultimo plan" in low or "último plan" in low:
        return True
    if blocked_reason(prompt) and re.search(r"\b(y|todos?|batch|plan)\b", low):
        return True
    if re.search(r"\b(ordena|ordenar|organizame|organiza|orden[aá])\b", low):
        return True
    if re.search(r"\btodos?\b", low) and re.search(r"\b(mov|copi|\.txt|\.json)\b", low):
        return True
    if len(re.findall(r"\b(?:crea|cre[aá]|creame|crear|mueve|mover|mov[eé]|copia|copi[aá]|copiar|renombra|renombr[aá]|renombrar)\b", low)) >= 2:
        return True
    return False


def build_multi_action_plan(prompt: str, *, base_dir: Path | None = None, max_actions_per_plan: int | None = None, max_files_affected: int | None = None, ledger_path: Path | None = None) -> PlanBuildResult:
    base = (base_dir or ROOT).resolve(strict=False)
    max_actions_per_plan, max_files_affected = _configured_limits(max_actions_per_plan, max_files_affected)
    raw = str(prompt or "").strip()
    low = normalized(raw)
    if not raw:
        return _tx_result(TransactionStatus.AMBIGUOUS, "empty multi-action request")
    if "ultimo plan" in low or "último plan" in low:
        return build_undo_transaction_plan(base_dir=base, ledger_path=ledger_path)
    blocked = blocked_reason(raw)
    if blocked:
        return _tx_result(TransactionStatus.BLOCKED, blocked)
    if re.search(r"\b(ordena|ordenar|organizame|organiza|orden[aá])\b", low):
        return _tx_result(TransactionStatus.AMBIGUOUS, "organization criteria are ambiguous; ask for a concrete rule")

    for builder in (
        lambda text: _build_create_dir_and_transfer(text, base=base, move=True, max_actions_per_plan=max_actions_per_plan, max_files_affected=max_files_affected),
        lambda text: _build_create_dir_and_transfer(text, base=base, move=False, max_actions_per_plan=max_actions_per_plan, max_files_affected=max_files_affected),
        lambda text: _build_multi_rename(text, base=base, max_actions_per_plan=max_actions_per_plan, max_files_affected=max_files_affected),
    ):
        built = builder(raw)
        if built is not None:
            return built
    return _tx_result(TransactionStatus.UNSUPPORTED, "multi-action pattern is not supported in v1")


def _preconditions_match(plan: MultiActionPlan) -> bool:
    return all(snapshot_matches(snapshot) for action in plan.actions for snapshot in action.preconditions.values())


def _record_transaction(plan: MultiActionPlan, result: TransactionResult, *, action_ledger_path: Path, ledger_path: Path | None = None) -> None:
    row = {
        "transaction_id": plan.plan_id,
        "plan_fingerprint": plan.fingerprint,
        "timestamp": _now(),
        "actions": [action.to_dict() for action in plan.actions],
        "completed_actions": list(result.completed_actions),
        "changed_paths": list(result.changed_paths),
        "final_status": result.status.value,
        "rollback_status": result.rollback_status,
        "reversible": plan.fully_reversible,
        "undo_status": "available" if result.status == TransactionStatus.SUCCESS and plan.fully_reversible else "unavailable",
        "action_ledger_path": str(action_ledger_path.resolve(strict=False)),
        "metadata": dict(result.metadata),
    }
    _append_jsonl(_transaction_ledger(ledger_path), row)


def _rollback_completed(completed: list[ActionPlan], *, action_ledger_path: Path) -> tuple[str, list[str]]:
    changed: list[str] = []
    for action in reversed(completed):
        undo = _undo_plan_for_action(action, action_ledger_path=action_ledger_path)
        if isinstance(undo, ActionResult) or undo.tool != "filesystem.undo_last":
            return "ROLLBACK_FAILED", changed
        result = execute_undo_plan(undo, ledger_path=action_ledger_path)
        changed.extend(result.changed_paths)
        if result.status != ActionStatus.SUCCESS:
            return "ROLLBACK_FAILED", changed
    return "ROLLED_BACK", changed


def _undo_plan_for_action(action: ActionPlan, *, action_ledger_path: Path) -> ActionPlan | ActionResult:
    from .undo import _read_entries
    from .planner import _canonical_fingerprint

    entries = _read_entries(ledger_path=action_ledger_path)
    for index in range(len(entries) - 1, -1, -1):
        entry = entries[index]
        if entry.get("operation_id") != action.action_id or entry.get("undo_status") != "available":
            continue
        paths = [Path(path) for path in entry.get("changed_paths", [])]
        metadata = {str(path.resolve(strict=False)): _snapshot(path) for path in paths}
        resolved = [str(path.resolve(strict=False)) for path in paths]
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
            summary=f"Undo action {entry.get('operation_id')}",
            fingerprint=fingerprint,
            target_metadata=metadata,
        )
    return ActionResult("", ActionStatus.FAILED, [], "no undo entry for completed action", False, {})


def execute_multi_action_plan(plan: MultiActionPlan, *, ledger_path: Path | None = None) -> TransactionResult:
    if not plan.fully_reversible:
        return TransactionResult(plan.plan_id, TransactionStatus.BLOCKED, [], [], "multi-action plans must be fully reversible")
    if not _preconditions_match(plan):
        return TransactionResult(plan.plan_id, TransactionStatus.CANCELLED, [], [], "filesystem changed after confirmation; rebuild multi-action plan")
    action_ledger_path = _action_ledger_for_transaction(ledger_path, plan.plan_id)
    completed: list[ActionPlan] = []
    changed_paths: list[str] = []
    for planned in plan.actions:
        action = planned.to_action_plan()
        result = execute_plan(action, ledger_path=action_ledger_path)
        if result.status != ActionStatus.SUCCESS:
            rollback_status, rollback_changed = _rollback_completed(completed, action_ledger_path=action_ledger_path)
            changed_paths.extend(rollback_changed)
            status = TransactionStatus.ROLLED_BACK if rollback_status == "ROLLED_BACK" else TransactionStatus.ROLLBACK_FAILED
            final = TransactionResult(
                plan.plan_id,
                status,
                [item.action_id for item in completed],
                changed_paths,
                result.error or "multi-action step failed",
                rollback_status,
                {"failed_action_id": action.action_id, "failed_tool": action.tool, "action_ledger_path": str(action_ledger_path)},
            )
            _record_transaction(plan, final, action_ledger_path=action_ledger_path, ledger_path=ledger_path)
            return final
        completed.append(action)
        changed_paths.extend(result.changed_paths)
    final = TransactionResult(plan.plan_id, TransactionStatus.SUCCESS, [action.action_id for action in completed], changed_paths, None, None, {"action_ledger_path": str(action_ledger_path)})
    _record_transaction(plan, final, action_ledger_path=action_ledger_path, ledger_path=ledger_path)
    return final


def _mark_transaction_undone(transaction_id: str, *, ledger_path: Path | None = None) -> None:
    path = _transaction_ledger(ledger_path)
    rows = _read_jsonl(path)
    for row in rows:
        if row.get("transaction_id") == transaction_id:
            row["undo_status"] = "undone"
            row["undone_at"] = _now()
    _write_jsonl(path, rows)


def _latest_successful_transaction(*, ledger_path: Path | None = None) -> dict[str, Any] | None:
    rows = _read_jsonl(_transaction_ledger(ledger_path))
    for row in reversed(rows):
        if row.get("final_status") == TransactionStatus.SUCCESS.value and row.get("undo_status") == "available" and row.get("reversible"):
            return row
    return None


def build_undo_transaction_plan(*, base_dir: Path | None = None, ledger_path: Path | None = None) -> PlanBuildResult:
    row = _latest_successful_transaction(ledger_path=ledger_path)
    if row is None:
        return _tx_result(TransactionStatus.FAILED_BEFORE_EXECUTION, "no reversible transaction is available")
    action_ledger_path = Path(row["action_ledger_path"])
    actions: list[ActionPlan] = []
    for action_payload in reversed(row.get("actions", [])):
        action = ActionPlan(
            action_id=str(action_payload["action_id"]),
            tool=str(action_payload["tool"]),
            arguments=dict(action_payload.get("arguments") or {}),
            resolved_targets=list(action_payload.get("resolved_targets") or []),
            risk=ActionRisk(action_payload.get("risk", ActionRisk.REVERSIBLE_WRITE.value)),
            reversible=bool(action_payload.get("reversible", True)),
            overwrite=bool(action_payload.get("overwrite", False)),
            summary=str(action_payload.get("summary", "")),
            fingerprint=str(action_payload.get("fingerprint", "")),
            target_metadata={},
        )
        undo = _undo_plan_for_action(action, action_ledger_path=action_ledger_path)
        if isinstance(undo, ActionResult):
            return _tx_result(TransactionStatus.CANCELLED, undo.error or "transaction undo is not safe")
        actions.append(undo)
    plan = _make_multi(actions, f"Undo transaction {row.get('transaction_id')}", max_actions_per_plan=DEFAULT_MAX_ACTIONS_PER_PLAN, max_files_affected=DEFAULT_MAX_FILES_AFFECTED)
    if isinstance(plan, MultiActionPlan):
        object.__setattr__(plan, "plan_id", f"undo-{row.get('transaction_id')}")
    return plan


def execute_undo_transaction_plan(plan: MultiActionPlan, *, ledger_path: Path | None = None) -> TransactionResult:
    if not plan.plan_id.startswith("undo-"):
        return TransactionResult(plan.plan_id, TransactionStatus.UNSUPPORTED, [], [], "not an undo transaction plan")
    original_id = plan.plan_id.removeprefix("undo-")
    action_ledger_path = None
    row = None
    for candidate in _read_jsonl(_transaction_ledger(ledger_path)):
        if candidate.get("transaction_id") == original_id:
            row = candidate
            action_ledger_path = Path(candidate["action_ledger_path"])
            break
    if row is None or action_ledger_path is None or row.get("undo_status") != "available":
        return TransactionResult(plan.plan_id, TransactionStatus.CANCELLED, [], [], "undo transaction is stale")
    changed: list[str] = []
    completed: list[str] = []
    for planned in plan.actions:
        result = execute_undo_plan(planned.to_action_plan(), ledger_path=action_ledger_path)
        changed.extend(result.changed_paths)
        if result.status != ActionStatus.SUCCESS:
            return TransactionResult(plan.plan_id, TransactionStatus.ROLLBACK_FAILED, completed, changed, result.error or "undo action failed", "ROLLBACK_FAILED")
        completed.append(planned.action_id)
    _mark_transaction_undone(original_id, ledger_path=ledger_path)
    return TransactionResult(plan.plan_id, TransactionStatus.SUCCESS, completed, changed, None, None, {"undone_transaction_id": original_id})


__all__ = [
    "DEFAULT_MAX_ACTIONS_PER_PLAN",
    "DEFAULT_MAX_FILES_AFFECTED",
    "MultiActionPlan",
    "PlannedAction",
    "PlanBuildResult",
    "TRANSACTION_LEDGER_PATH",
    "TransactionResult",
    "TransactionStatus",
    "build_multi_action_plan",
    "build_undo_transaction_plan",
    "execute_multi_action_plan",
    "execute_undo_transaction_plan",
    "is_multi_action_intent",
]

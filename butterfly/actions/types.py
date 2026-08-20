from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ActionRisk(str, Enum):
    READ_ONLY = "READ_ONLY"
    LOW_RISK_WRITE = "LOW_RISK_WRITE"
    REVERSIBLE_WRITE = "REVERSIBLE_WRITE"
    DESTRUCTIVE = "DESTRUCTIVE"
    EXECUTION = "EXECUTION"


class ActionStatus(str, Enum):
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    AMBIGUOUS = "AMBIGUOUS"
    UNSUPPORTED = "UNSUPPORTED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class TargetSnapshot:
    path: str
    exists: bool
    is_file: bool = False
    is_dir: bool = False
    size: int | None = None
    modified_ns: int | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionPlan:
    action_id: str
    tool: str
    arguments: dict[str, Any]
    resolved_targets: list[str]
    risk: ActionRisk
    reversible: bool
    overwrite: bool
    summary: str
    fingerprint: str
    target_metadata: dict[str, TargetSnapshot] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["risk"] = self.risk.value
        payload["target_metadata"] = {key: value.to_dict() for key, value in self.target_metadata.items()}
        return payload


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    status: ActionStatus
    changed_paths: list[str] = field(default_factory=list)
    error: str | None = None
    undo_available: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, ActionStatus):
            object.__setattr__(self, "status", ActionStatus(str(self.status)))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


PlanOrResult = ActionPlan | ActionResult


ALLOWED_ACTION_TOOLS = {
    "filesystem.create_directory",
    "filesystem.create_text_file",
    "filesystem.copy_file",
    "filesystem.move_file",
    "filesystem.rename_file",
    "filesystem.edit_text_file",
    "filesystem.undo_last",
}


__all__ = [
    "ActionPlan",
    "ActionResult",
    "ActionRisk",
    "ActionStatus",
    "ALLOWED_ACTION_TOOLS",
    "PlanOrResult",
    "TargetSnapshot",
]

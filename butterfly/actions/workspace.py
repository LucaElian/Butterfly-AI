from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import fnmatch
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from ..config import CONFIG_DIR, ROOT, load_json
from ..tools.filesystem import DEFAULT_IGNORED_DIRS, resolve_path
from .multi import (
    DEFAULT_MAX_ACTIONS_PER_PLAN,
    DEFAULT_MAX_FILES_AFFECTED,
    MultiActionPlan,
    TransactionResult,
    TransactionStatus,
    _configured_limits,
    _make_multi,
)
from .planner import _inside_base, _make_plan, _snapshot, snapshot_matches
from .policy import blocked_reason, normalized
from .types import ActionPlan, ActionResult, ActionRisk, TargetSnapshot


class WorkspaceProposalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    SUPERSEDED = "SUPERSEDED"
    BLOCKED = "BLOCKED"
    UNSUPPORTED = "UNSUPPORTED"
    STALE = "STALE"


class WorkspaceStrategy(str, Enum):
    GROUP_BY_EXTENSION = "GROUP_BY_EXTENSION"
    BACKUP_MATCHING_FILES = "BACKUP_MATCHING_FILES"
    MOVE_MATCHING_FILES = "MOVE_MATCHING_FILES"
    COPY_MATCHING_FILES = "COPY_MATCHING_FILES"
    RENAME_EXPLICIT_SET = "RENAME_EXPLICIT_SET"


@dataclass(frozen=True)
class WorkspaceGroup:
    name: str
    extension: str | None
    destination: str
    files: list[str]
    protected_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspaceObservation:
    root: str
    file_count: int
    directory_count: int
    extensions: dict[str, int]
    total_size: int
    notable_groups: list[dict[str, Any]]
    ignored_paths: list[str]
    protected_paths: list[str]
    limits_hit: bool
    workspace_kind: str
    target_snapshots: dict[str, TargetSnapshot] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["target_snapshots"] = {key: value.to_dict() for key, value in self.target_snapshots.items()}
        return payload


@dataclass(frozen=True)
class WorkspaceProposal:
    proposal_id: str
    root: str
    intent: str
    strategy: WorkspaceStrategy
    groups: list[WorkspaceGroup]
    predicted_changes: int
    assumptions: list[str]
    unresolved_questions: list[str]
    exclusions: list[str]
    observation: WorkspaceObservation
    fingerprint: str
    status: WorkspaceProposalStatus = WorkspaceProposalStatus.PROPOSED
    max_actions_per_plan: int = DEFAULT_MAX_ACTIONS_PER_PLAN
    max_files_affected: int = DEFAULT_MAX_FILES_AFFECTED

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "root": self.root,
            "intent": self.intent,
            "strategy": self.strategy.value,
            "groups": [group.to_dict() for group in self.groups],
            "predicted_changes": self.predicted_changes,
            "assumptions": list(self.assumptions),
            "unresolved_questions": list(self.unresolved_questions),
            "exclusions": list(self.exclusions),
            "observation": self.observation.to_dict(),
            "fingerprint": self.fingerprint,
            "status": self.status.value,
            "max_actions_per_plan": self.max_actions_per_plan,
            "max_files_affected": self.max_files_affected,
        }


@dataclass(frozen=True)
class WorkspacePlanningResult:
    status: WorkspaceProposalStatus
    error: str | None = None
    observation: WorkspaceObservation | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.status, WorkspaceProposalStatus):
            object.__setattr__(self, "status", WorkspaceProposalStatus(str(self.status)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "error": self.error,
            "observation": self.observation.to_dict() if self.observation else None,
            "metadata": dict(self.metadata),
        }


WorkspaceBuildResult = WorkspaceProposal | WorkspacePlanningResult


def _workspace_cfg() -> dict[str, Any]:
    cfg = load_json(CONFIG_DIR / "local_tools.json", {})
    workspace = cfg.get("workspace_planning", {}) if isinstance(cfg, dict) else {}
    return workspace if isinstance(workspace, dict) else {}


def _policy() -> dict[str, Any]:
    cfg = _workspace_cfg()
    return {
        "max_depth": int(cfg.get("max_depth", 2)),
        "max_files": int(cfg.get("max_files", 250)),
        "ignored_dirs": list(cfg.get("ignored_dirs") or DEFAULT_IGNORED_DIRS),
        "protected_extensions": [item.lower() for item in cfg.get("protected_extensions", [".py", ".cs", ".js", ".ts", ".json", ".toml", ".yaml", ".yml"])],
        "protected_names": [item.lower() for item in cfg.get("protected_names", ["requirements*", "pyproject*", "package.json", "README*"])],
        "project_markers": [item.lower() for item in cfg.get("project_markers", [".git", "pyproject.toml", "package.json", "*.sln", "*.csproj"])],
    }


def _is_ignored(path: Path, base: Path, ignored_dirs: list[str]) -> bool:
    try:
        rel = path.relative_to(base)
    except ValueError:
        return True
    ignored = {item.lower() for item in ignored_dirs}
    return any(part.lower() in ignored for part in rel.parts)


def _depth(path: Path, base: Path) -> int:
    try:
        return len(path.relative_to(base).parts) - 1
    except ValueError:
        return 999


def _is_project_workspace(base: Path, policy: dict[str, Any]) -> bool:
    names = {child.name.lower() for child in base.iterdir()} if base.exists() else set()
    for marker in policy["project_markers"]:
        if any(fnmatch.fnmatch(name, marker) for name in names):
            return True
    return False


def _is_protected_file(path: Path, *, project_workspace: bool, policy: dict[str, Any]) -> bool:
    if not project_workspace:
        return False
    name = path.name.lower()
    if path.suffix.lower() in set(policy["protected_extensions"]):
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in policy["protected_names"])


def observe_workspace(base_dir: Path | None = None, *, selected_files: list[Path] | None = None) -> WorkspaceObservation:
    base = (base_dir or ROOT).resolve(strict=False)
    policy = _policy()
    ignored_paths: list[str] = []
    protected_paths: list[str] = []
    extensions: dict[str, int] = {}
    total_size = 0
    file_count = 0
    directory_count = 0
    limits_hit = False
    project_workspace = _is_project_workspace(base, policy)
    snapshots: dict[str, TargetSnapshot] = {}
    selected = {str(path.resolve(strict=False)) for path in selected_files or []}

    if not base.exists() or not base.is_dir():
        return WorkspaceObservation(str(base), 0, 0, {}, 0, [], [], [], False, "missing", {})

    stack = [base]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir(), key=lambda item: item.name.lower()):
            if _is_ignored(child, base, policy["ignored_dirs"]):
                ignored_paths.append(str(child.resolve(strict=False)))
                continue
            if _depth(child, base) > policy["max_depth"]:
                limits_hit = True
                continue
            if child.is_dir():
                directory_count += 1
                stack.append(child)
                continue
            if not child.is_file():
                continue
            file_count += 1
            if file_count > policy["max_files"]:
                limits_hit = True
                continue
            try:
                total_size += child.stat().st_size
            except OSError:
                pass
            ext = child.suffix.lower() or "[no_ext]"
            extensions[ext] = extensions.get(ext, 0) + 1
            resolved = child.resolve(strict=False)
            if _is_protected_file(child, project_workspace=project_workspace, policy=policy):
                protected_paths.append(str(resolved))
            if str(resolved) in selected:
                snapshots[str(resolved)] = _snapshot(resolved)

    notable = [
        {"extension": ext, "count": count}
        for ext, count in sorted(extensions.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    return WorkspaceObservation(
        root=str(base),
        file_count=file_count,
        directory_count=directory_count,
        extensions=dict(sorted(extensions.items())),
        total_size=total_size,
        notable_groups=notable,
        ignored_paths=sorted(set(ignored_paths)),
        protected_paths=sorted(set(protected_paths)),
        limits_hit=limits_hit,
        workspace_kind="project" if project_workspace else "generic",
        target_snapshots=snapshots,
    )


def _workspace_fingerprint(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _proposal_fingerprint(root: Path, intent: str, strategy: WorkspaceStrategy, groups: list[WorkspaceGroup], assumptions: list[str], exclusions: list[str], observation: WorkspaceObservation, limits: tuple[int, int]) -> str:
    payload = {
        "root": str(root),
        "intent": normalized(intent),
        "strategy": strategy.value,
        "groups": [group.to_dict() for group in groups],
        "assumptions": list(assumptions),
        "exclusions": list(exclusions),
        "snapshots": {key: value.to_dict() for key, value in observation.target_snapshots.items()},
        "workspace_kind": observation.workspace_kind,
        "limits": list(limits),
    }
    return _workspace_fingerprint(payload)


def _result(status: WorkspaceProposalStatus, error: str, *, observation: WorkspaceObservation | None = None, metadata: dict[str, Any] | None = None) -> WorkspacePlanningResult:
    return WorkspacePlanningResult(status, error, observation, metadata or {})


def _extract_extensions(raw: str) -> list[str]:
    seen: list[str] = []
    for ext in re.findall(r"\.([A-Za-z0-9_]{1,12})\b", raw):
        value = "." + ext.lower()
        if value not in seen:
            seen.append(value)
    known = "txt|json|log|png|jpg|jpeg|md|csv|toml|yaml|yml|py|cs|js|ts"
    for ext in re.findall(rf"\b({known})\b", normalized(raw)):
        value = "." + ext.lower()
        if value not in seen:
            seen.append(value)
    return seen



def _excluded_extensions(raw: str) -> list[str]:
    low = normalized(raw)
    excluded: list[str] = []
    known = "txt|json|log|png|jpg|jpeg|md|csv|toml|yaml|yml|py|cs|js|ts"
    patterns = [
        rf"\b(?:los|las|el|la)?\s*({known})\b\s+(?:ni|no)\s+(?:los\s+|las\s+|lo\s+|la\s+)?(?:toques|tocar|muevas|mover|separes|separar)",
        rf"\b(?:no|ni)\s+(?:los\s+|las\s+|lo\s+|la\s+)?(?:toques|tocar|muevas|mover|separes|separar)\s+(?:los\s+|las\s+|el\s+|la\s+)?({known})\b",
        rf"\b(?:deja|dej[aá]|mantene|manten[eé])\s+(?:los\s+|las\s+|el\s+|la\s+)?({known})\b\s+(?:donde|quietos|quietas|afuera)",
    ]
    for pattern in patterns:
        for match in re.findall(pattern, low):
            value = "." + (match if isinstance(match, str) else next(item for item in match if item)).lower()
            if value not in excluded:
                excluded.append(value)
    return excluded

def _excluded_name_fragments(raw: str) -> list[str]:
    low = normalized(raw)
    fragments: list[str] = []
    for match in re.findall(r"\b(?:deja|dej[aá]|mantene|manten[eé])\s+([a-z0-9_.-]{1,80})(?:\s+donde\s+esta|\s+quiet[oa]|\s+afuera)?", low):
        cleaned = match.strip().strip('"\' ')
        if cleaned and cleaned not in {"los", "las", "el", "la", "uno", "una"}:
            fragments.append(cleaned)
    return fragments


def _filter_excluded_files(files_by_ext: dict[str, list[Path]], excluded_fragments: list[str]) -> tuple[dict[str, list[Path]], list[str]]:
    if not excluded_fragments:
        return files_by_ext, []
    filtered: dict[str, list[Path]] = {}
    excluded: list[str] = []
    for ext, files in files_by_ext.items():
        kept: list[Path] = []
        for path in files:
            stem = path.stem.lower()
            name = path.name.lower()
            if any(fragment in {stem, name} or fragment in stem or fragment in name for fragment in excluded_fragments):
                excluded.append(str(path.resolve(strict=False)))
            else:
                kept.append(path)
        filtered[ext] = kept
    return filtered, excluded
def _files_by_extension(base: Path, extensions: list[str], *, include_protected: bool) -> tuple[dict[str, list[Path]], list[str]]:
    policy = _policy()
    project = _is_project_workspace(base, policy)
    groups: dict[str, list[Path]] = {ext: [] for ext in extensions}
    excluded: list[str] = []
    for child in sorted(base.iterdir(), key=lambda item: item.name.lower()):
        if not child.is_file() or _is_ignored(child, base, policy["ignored_dirs"]):
            continue
        ext = child.suffix.lower()
        if ext not in groups:
            continue
        resolved = child.resolve(strict=False)
        if _is_protected_file(child, project_workspace=project, policy=policy) and not include_protected:
            excluded.append(str(resolved))
            continue
        groups[ext].append(resolved)
    return groups, excluded


def _safe_destination(base: Path, raw_name: str) -> Path | WorkspacePlanningResult:
    name = raw_name.strip().strip('"\' ')
    if not name or any(sep in name for sep in ("/", "\\")):
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "missing or ambiguous destination directory")
    path = resolve_path(name, base_dir=base)
    if not _inside_base(path, base):
        return _result(WorkspaceProposalStatus.BLOCKED, "destination is outside the workspace root")
    return path.resolve(strict=False)


def _make_proposal(root: Path, raw: str, strategy: WorkspaceStrategy, groups: list[WorkspaceGroup], assumptions: list[str], exclusions: list[str], limits: tuple[int, int]) -> WorkspaceBuildResult:
    selected = [Path(path) for group in groups for path in group.files]
    observation = observe_workspace(root, selected_files=selected)
    predicted_changes = len(groups) + sum(len(group.files) for group in groups)
    if predicted_changes <= 0:
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "no matching files found for this strategy", observation=observation)
    fingerprint = _proposal_fingerprint(root, raw, strategy, groups, assumptions, exclusions, observation, limits)
    return WorkspaceProposal(
        proposal_id=uuid.uuid4().hex[:12],
        root=str(root),
        intent=raw,
        strategy=strategy,
        groups=groups,
        predicted_changes=predicted_changes,
        assumptions=assumptions,
        unresolved_questions=[],
        exclusions=exclusions,
        observation=observation,
        fingerprint=fingerprint,
        max_actions_per_plan=limits[0],
        max_files_affected=limits[1],
    )


def is_workspace_planning_intent(prompt: str) -> bool:
    low = normalized(prompt)
    if re.search(r"\b(limpia|limpiame|limpiar|borra|elimina|delete|shell|powershell|ejecuta|instala)\b", low):
        return True
    if re.search(r"\b(organiza|organizame|orden[aá]|ordena|ordenar|ordename|acomoda|acomodame|acomodar|agrupa|agrupame|agrupar|separa|separame|separar|pone|pon[eé]|poner)\b", low):
        return True
    if "como quieras" in low and re.search(r"\b(organiza|ordena|ordename|acomoda|separa|pone)\b", low):
        return True
    if re.search(r"\bbackup\b", low) and re.search(r"\b(config|configs|configuration|\.json)\b", low):
        return True
    if re.search(r"\b(mov[eé]|mueve|mover)\b", low) and re.search(r"\.log\b", low):
        return True
    return False


def build_workspace_proposal(prompt: str, *, base_dir: Path | None = None, include_protected: bool = False, max_actions_per_plan: int | None = None, max_files_affected: int | None = None) -> WorkspaceBuildResult:
    root = (base_dir or ROOT).resolve(strict=False)
    raw = str(prompt or "").strip()
    low = normalized(raw)
    limits = _configured_limits(max_actions_per_plan, max_files_affected)
    observation = observe_workspace(root)
    if not raw:
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "empty workspace planning request", observation=observation)
    if blocked_reason(raw) or "filesystem." in low or re.search(r"\b(limpia|limpiame|limpiar|borra|elimina|delete|shell|powershell|ejecuta|instala)\b", low):
        return _result(WorkspaceProposalStatus.BLOCKED, "workspace planning v1 does not support destructive or execution requests", observation=observation)
    if "como quieras" in low:
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "choose an explicit organization strategy first", observation=observation, metadata={"choices": ["GROUP_BY_EXTENSION", "BACKUP_MATCHING_FILES", "MOVE_MATCHING_FILES"]})
    if re.search(r"\b(organiza|organizame|orden[aá]|ordena|ordenar|ordename|acomoda|acomodame|acomodar)\b", low) and not _extract_extensions(raw) and not re.search(r"\b(extension|tipo|fecha)\b", low):
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "organization criteria are ambiguous", observation=observation, metadata={"choices": ["by extension", "by date", "only temporary files"]})

    if re.search(r"\b(separa|separame|separar|pone|pon[eé]|poner|agrupa|agrupame|agrupar|acomoda|acomodame|acomodar)\b", low) or re.search(r"\b(extension|tipo|aparte)\b", low):
        requested_extensions = _extract_extensions(raw)
        excluded_extensions = _excluded_extensions(raw)
        extensions = [ext for ext in requested_extensions if ext not in excluded_extensions] or [ext for ext, count in observation.extensions.items() if ext.startswith(".") and count > 0 and ext not in excluded_extensions]
        if not extensions:
            return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "no extensions were identified", observation=observation)
        files_by_ext, excluded = _files_by_extension(root, extensions, include_protected=include_protected)
        excluded_fragments = _excluded_name_fragments(raw)
        files_by_ext, name_excluded = _filter_excluded_files(files_by_ext, excluded_fragments)
        excluded.extend(name_excluded)
        if excluded_extensions:
            excluded.extend(str(path) for ext in excluded_extensions for path in _files_by_extension(root, [ext], include_protected=True)[0].get(ext, []))
        groups = []
        for ext in extensions:
            destination = root / ext.removeprefix(".").upper()
            files = [str(path) for path in files_by_ext.get(ext, [])]
            if files:
                groups.append(WorkspaceGroup(ext.removeprefix(".").upper(), ext, str(destination), files, []))
        assumptions = ["Group files by extension into one folder per selected extension."]
        if excluded_extensions:
            assumptions.append("Extensions explicitly marked as no-touch were excluded.")
        if excluded_fragments:
            assumptions.append("Named files explicitly left in place were excluded.")
        if observation.workspace_kind == "project" and not include_protected:
            assumptions.append("Project files are protected by default.")
        return _make_proposal(root, raw, WorkspaceStrategy.GROUP_BY_EXTENSION, groups, assumptions, excluded, limits)

    if re.search(r"\bbackup\b", low):
        dest = _safe_destination(root, "backup")
        if isinstance(dest, WorkspacePlanningResult):
            return dest
        pattern = "config.json" if "config" in low else None
        if pattern is None:
            return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "backup request needs a concrete filename or extension", observation=observation)
        files = [child.resolve(strict=False) for child in sorted(root.iterdir(), key=lambda item: item.name.lower()) if child.is_file() and child.name.lower() == pattern]
        group = WorkspaceGroup("backup", None, str(dest), [str(path) for path in files])
        return _make_proposal(root, raw, WorkspaceStrategy.BACKUP_MATCHING_FILES, [group], ["Copy matching files into backup without overwriting."], [], limits)

    if re.search(r"\b(mov[eé]|mueve|mover)\b", low):
        extensions = _extract_extensions(raw)
        if len(extensions) != 1:
            return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "move request needs exactly one extension in v1", observation=observation)
        dest_match = re.search(r"\b(?:a|hacia|en)\s+([A-Za-z0-9_. -]{1,80})\s*$", raw, flags=re.I)
        if not dest_match:
            return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "move request needs a destination folder", observation=observation)
        dest = _safe_destination(root, dest_match.group(1))
        if isinstance(dest, WorkspacePlanningResult):
            return dest
        files_by_ext, excluded = _files_by_extension(root, extensions, include_protected=include_protected)
        group = WorkspaceGroup(dest.name, extensions[0], str(dest), [str(path) for path in files_by_ext.get(extensions[0], [])])
        return _make_proposal(root, raw, WorkspaceStrategy.MOVE_MATCHING_FILES, [group], ["Move matching files into the requested folder without overwriting."], excluded, limits)

    return _result(WorkspaceProposalStatus.UNSUPPORTED, "workspace planning strategy is not supported in v1", observation=observation)


def _proposal_snapshots_match(proposal: WorkspaceProposal) -> bool:
    return all(snapshot_matches(snapshot) for snapshot in proposal.observation.target_snapshots.values())


def concretize_workspace_proposal(proposal: WorkspaceProposal) -> MultiActionPlan | TransactionResult:
    root = Path(proposal.root).resolve(strict=False)
    if not _proposal_snapshots_match(proposal):
        return TransactionResult(proposal.proposal_id, TransactionStatus.CANCELLED, [], [], "workspace changed after proposal; rebuild workspace proposal", None, {"proposal_id": proposal.proposal_id})
    actions: list[ActionPlan] = []
    destinations: list[Path] = []
    for group in proposal.groups:
        destination_dir = Path(group.destination).resolve(strict=False)
        if not _inside_base(destination_dir, root):
            return TransactionResult(proposal.proposal_id, TransactionStatus.BLOCKED, [], [], "proposal destination is outside workspace", None, {})
        if not destination_dir.exists():
            create = _make_plan("filesystem.create_directory", {"path": str(destination_dir)}, [destination_dir], f"Create directory {destination_dir}", base_dir=root)
            if isinstance(create, ActionResult):
                return TransactionResult(proposal.proposal_id, TransactionStatus.FAILED_BEFORE_EXECUTION, [], [], create.error or "failed to plan directory", None, create.metadata)
            actions.append(create)
        for file_text in group.files:
            source = Path(file_text).resolve(strict=False)
            destination = destination_dir / source.name
            if not _inside_base(source, root) or not _inside_base(destination, root):
                return TransactionResult(proposal.proposal_id, TransactionStatus.BLOCKED, [], [], "proposal source/destination is outside workspace", None, {})
            if destination.exists():
                return TransactionResult(proposal.proposal_id, TransactionStatus.FAILED_BEFORE_EXECUTION, [], [], "destination already exists; overwrite is disabled", None, {"path": str(destination)})
            destinations.append(destination)
            tool = "filesystem.copy_file" if proposal.strategy in {WorkspaceStrategy.BACKUP_MATCHING_FILES, WorkspaceStrategy.COPY_MATCHING_FILES} else "filesystem.move_file"
            action = _make_plan(tool, {"source": str(source), "destination": str(destination)}, [source, destination], f"{tool} {source} to {destination}", base_dir=root)
            if isinstance(action, ActionResult):
                return TransactionResult(proposal.proposal_id, TransactionStatus.FAILED_BEFORE_EXECUTION, [], [], action.error or "failed to plan workspace action", None, action.metadata)
            actions.append(action)
    seen: set[str] = set()
    for destination in destinations:
        key = str(destination).lower()
        if key in seen:
            return TransactionResult(proposal.proposal_id, TransactionStatus.FAILED_BEFORE_EXECUTION, [], [], "destination collision inside workspace plan", None, {"path": str(destination)})
        seen.add(key)
    built = _make_multi(actions, f"Workspace proposal {proposal.proposal_id}: {proposal.strategy.value}", max_actions_per_plan=proposal.max_actions_per_plan, max_files_affected=proposal.max_files_affected)
    return built



def revise_workspace_proposal(proposal: WorkspaceProposal, prompt: str) -> WorkspaceBuildResult | None:
    raw = str(prompt or "").strip()
    if not raw:
        return None
    excluded_fragments = _excluded_name_fragments(raw)
    excluded_ext = _excluded_extensions(raw)
    if not excluded_fragments and not excluded_ext:
        return None
    root = Path(proposal.root).resolve(strict=False)
    new_groups: list[WorkspaceGroup] = []
    new_exclusions = list(proposal.exclusions)
    for group in proposal.groups:
        kept: list[str] = []
        for file_text in group.files:
            path = Path(file_text)
            name = path.name.lower()
            stem = path.stem.lower()
            should_exclude = bool(group.extension and group.extension.lower() in excluded_ext)
            should_exclude = should_exclude or any(fragment in {name, stem} or fragment in name or fragment in stem for fragment in excluded_fragments)
            if should_exclude:
                new_exclusions.append(str(path.resolve(strict=False)))
            else:
                kept.append(file_text)
        if kept:
            new_groups.append(WorkspaceGroup(group.name, group.extension, group.destination, kept, list(group.protected_files)))
    if not new_groups:
        return _result(WorkspaceProposalStatus.NEEDS_CLARIFICATION, "the requested modification would leave no files to organize", observation=observe_workspace(root))
    assumptions = list(proposal.assumptions) + ["Previous workspace proposal was superseded by your modification."]
    return _make_proposal(root, raw, proposal.strategy, new_groups, assumptions, sorted(set(new_exclusions)), (proposal.max_actions_per_plan, proposal.max_files_affected))
__all__ = [
    "WorkspaceBuildResult",
    "WorkspaceGroup",
    "WorkspaceObservation",
    "WorkspacePlanningResult",
    "WorkspaceProposal",
    "WorkspaceProposalStatus",
    "WorkspaceStrategy",
    "build_workspace_proposal",
    "concretize_workspace_proposal",
    "is_workspace_planning_intent",
    "observe_workspace",
    "revise_workspace_proposal",
]

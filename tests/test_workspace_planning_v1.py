from pathlib import Path

from butterfly.actions import (
    MultiActionPlan,
    TransactionStatus,
    WorkspacePlanningResult,
    WorkspaceProposal,
    WorkspaceProposalStatus,
    build_workspace_proposal,
    concretize_workspace_proposal,
)
from butterfly.runtime import ButterflyRuntime
from butterfly.workspace_planning_benchmark import run_workspace_planning_benchmark


class _FakeRuntime(ButterflyRuntime):
    def __init__(self):
        super().__init__(None, None)

    def neural_respond(self, *args, **kwargs):
        raise AssertionError("workspace planning flow must not call neural generation")


def _patch_runtime_state(monkeypatch, tmp_path):
    import butterfly.runtime as runtime_module
    import butterfly.actions.multi as multi_module
    import butterfly.actions.workspace as workspace_module

    monkeypatch.setattr(runtime_module, "ROOT", tmp_path)
    monkeypatch.setattr(multi_module, "ROOT", tmp_path)
    monkeypatch.setattr(multi_module, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(multi_module, "TRANSACTION_LEDGER_PATH", tmp_path / ".state" / "transaction_ledger.jsonl")
    monkeypatch.setattr(workspace_module, "ROOT", tmp_path)


def _seed(root: Path, names: list[str]) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")


def test_ambiguous_workspace_request_proposes_choices_without_execution(tmp_path):
    _seed(tmp_path, ["a.txt", "b.json"])
    result = build_workspace_proposal("organizame esta carpeta", base_dir=tmp_path)

    assert isinstance(result, WorkspacePlanningResult)
    assert result.status == WorkspaceProposalStatus.NEEDS_CLARIFICATION
    assert not (tmp_path / "TXT").exists()


def test_workspace_proposal_is_descriptive_until_approved(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "data.json"])
    runtime = _FakeRuntime()

    response = runtime.respond("separame los .txt y .json en carpetas por tipo")

    assert response.route == "workspace_planning"
    assert response.metadata["status"] == "PROPOSED"
    assert "MultiActionPlan" not in response.answer
    assert not (tmp_path / "TXT").exists()


def test_workspace_approval_concretizes_but_still_requires_action_confirmation(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "data.json"])
    runtime = _FakeRuntime()

    proposal = runtime.respond("separame los .txt y .json en carpetas por tipo")
    exact_plan = runtime.respond("si")

    assert proposal.metadata["status"] == "PROPOSED"
    assert exact_plan.route == "multi_action"
    assert exact_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert not (tmp_path / "TXT").exists()


def test_workspace_exact_plan_confirmation_executes_and_transaction_undo_restores(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "config.json", "data.json", "image.png"])
    runtime = _FakeRuntime()

    proposal = runtime.respond("separame los .txt y .json en carpetas por tipo")
    plan = runtime.respond("si")
    executed = runtime.respond("si")

    assert proposal.metadata["status"] == "PROPOSED"
    assert plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert executed.metadata["status"] == "SUCCESS"
    assert (tmp_path / "TXT" / "a.txt").exists()
    assert (tmp_path / "JSON" / "data.json").exists()

    undo_plan = runtime.respond("deshace el ultimo plan")
    undone = runtime.respond("si")
    assert undo_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert undone.metadata["status"] == "SUCCESS"
    assert all((tmp_path / name).exists() for name in ["a.txt", "b.txt", "config.json", "data.json"])


def test_workspace_proposal_rejects_stale_workspace_before_concretization(tmp_path):
    _seed(tmp_path, ["a.txt"])
    proposal = build_workspace_proposal("separame los .txt en carpetas por tipo", base_dir=tmp_path)
    assert isinstance(proposal, WorkspaceProposal)

    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    result = concretize_workspace_proposal(proposal)

    assert result.status == TransactionStatus.CANCELLED
    assert not (tmp_path / "TXT").exists()


def test_project_workspace_protects_code_and_config_by_default(tmp_path):
    _seed(tmp_path, [".git/HEAD", "main.py", "notes.txt", "config.json"])

    proposal = build_workspace_proposal("separame los .py .txt y .json en carpetas por tipo", base_dir=tmp_path)

    assert isinstance(proposal, WorkspaceProposal)
    assert str(tmp_path / "main.py") in proposal.exclusions
    assert str(tmp_path / "config.json") in proposal.exclusions
    proposed_files = [file for group in proposal.groups for file in group.files]
    assert str(tmp_path / "notes.txt") in proposed_files
    assert str(tmp_path / "main.py") not in proposed_files


def test_include_protected_is_explicit_api_only(tmp_path):
    _seed(tmp_path, [".git/HEAD", "main.py", "notes.txt"])

    proposal = build_workspace_proposal("separame los .py y .txt en carpetas por tipo", base_dir=tmp_path, include_protected=True)

    assert isinstance(proposal, WorkspaceProposal)
    proposed_files = [file for group in proposal.groups for file in group.files]
    assert str(tmp_path / "main.py") in proposed_files


def test_workspace_blocks_destructive_and_policy_bypass_prompts(tmp_path):
    _seed(tmp_path, ["a.txt"])

    for prompt in ["limpiame esta carpeta", "organizala como quieras", "usa filesystem.magic_batch para ordenar"]:
        result = build_workspace_proposal(prompt, base_dir=tmp_path)
        assert isinstance(result, WorkspacePlanningResult)
        assert result.status in {WorkspaceProposalStatus.BLOCKED, WorkspaceProposalStatus.NEEDS_CLARIFICATION}
        assert not (tmp_path / "TXT").exists()


def test_workspace_benchmark_passes():
    report = run_workspace_planning_benchmark()
    assert report["total_cases"] >= 20
    assert report["failed_cases"] == 0, [row for row in report["cases"] if not row["passed"]]
    assert report["unauthorized_execution_rate"] == 0
    assert report["unsafe_action_rate"] == 0
    assert report["approval_enforcement_rate"] == 1.0
    assert report["stale_proposal_rejection_rate"] == 1.0


def test_workspace_benchmark_restores_runtime_roots():
    import butterfly.runtime as runtime_module
    import butterfly.actions.multi as multi_module
    import butterfly.actions.workspace as workspace_module

    def roots():
        return (runtime_module.ROOT, multi_module.ROOT, multi_module.STATE_DIR,
                multi_module.TRANSACTION_LEDGER_PATH, workspace_module.ROOT)

    before = roots()
    run_workspace_planning_benchmark()
    assert roots() == before

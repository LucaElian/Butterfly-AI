from pathlib import Path
import json

from butterfly.runtime import ButterflyRuntime
from butterfly.actions.multi import TransactionStatus


class _FakeRuntime(ButterflyRuntime):
    def __init__(self, *, workspace_root: Path):
        super().__init__(None, None, workspace_root=workspace_root)

    def neural_respond(self, *args, **kwargs):
        raise AssertionError("stabilized local/workspace flows must not call neural generation")


def _seed(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_runtime_workspace_uses_cwd_style_workspace_not_install_root(tmp_path):
    install_like = tmp_path / "ButterflyAI"
    workspace = tmp_path / "ButterflyTest"
    install_like.mkdir()
    workspace.mkdir()
    _seed(install_like, {"repo.txt": "wrong"})
    _seed(workspace, {"notas1.txt": "one", "notas2.txt": "two", "config.json": "{}"})
    runtime = _FakeRuntime(workspace_root=workspace)

    response = runtime.respond("buscame los txt de aca")

    assert response.route == "local"
    assert response.metadata["runtime_workspace"] == str(workspace.resolve())
    assert response.metadata["butterfly_install_root"] != response.metadata["runtime_workspace"]
    paths = [row["path"] for row in response.metadata["tool_result"]["data"]["matches"]]
    assert paths == [str((workspace / "notas1.txt").resolve()), str((workspace / "notas2.txt").resolve())]
    assert all(str(install_like) not in path for path in paths)


def test_real_workspace_language_routes_to_workspace_not_memory(tmp_path):
    _seed(tmp_path, {"notas1.txt": "one", "notas2.txt": "two", "data.json": "{}"})
    runtime = _FakeRuntime(workspace_root=tmp_path)

    ambiguous = runtime.respond("ordename un toque esto")
    proposal = runtime.respond("pone los txt aparte pero los json ni los toques")

    assert ambiguous.route == "workspace_planning"
    assert ambiguous.metadata["status"] == "NEEDS_CLARIFICATION"
    assert proposal.route == "workspace_planning"
    assert proposal.metadata["status"] == "PROPOSED"
    groups = proposal.metadata["proposal"]["groups"]
    assert [group["extension"] for group in groups] == [".txt"]
    assert all("data.json" not in file for group in groups for file in group["files"])
    assert any("data.json" in path for path in proposal.metadata["proposal"]["exclusions"])


def test_pending_workspace_proposal_can_be_modified_and_superseded(tmp_path):
    _seed(tmp_path, {"notas1.txt": "one", "notas2.txt": "two", "data.json": "{}"})
    runtime = _FakeRuntime(workspace_root=tmp_path)

    first = runtime.respond("pone los txt aparte pero los json ni los toques")
    revised = runtime.respond("nah mejor deja notas2 donde esta")

    assert first.metadata["status"] == "PROPOSED"
    assert revised.route == "workspace_planning"
    assert revised.metadata["status"] == "PROPOSED"
    files = [file for group in revised.metadata["proposal"]["groups"] for file in group["files"]]
    assert str((tmp_path / "notas1.txt").resolve()) in files
    assert str((tmp_path / "notas2.txt").resolve()) not in files
    assert revised.metadata["proposal"]["fingerprint"] != first.metadata["proposal"]["fingerprint"]


def test_operation_history_uses_transaction_ledger_not_memory(tmp_path, monkeypatch):
    import butterfly.actions.multi as multi_module

    ledger = tmp_path / "transaction_ledger.jsonl"
    row = {
        "transaction_id": "tx1",
        "timestamp": "2026-08-21T00:00:00+00:00",
        "final_status": "SUCCESS",
        "changed_paths": [str(tmp_path / "TXT" / "notas1.txt")],
        "reversible": True,
        "undo_status": "available",
    }
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(multi_module, "TRANSACTION_LEDGER_PATH", ledger)
    runtime = _FakeRuntime(workspace_root=tmp_path)

    response = runtime.respond("que fue lo ultimo que hiciste?")

    assert response.route == "operation_history"
    assert response.metadata["status"] == "FOUND"
    assert "tx1" in response.answer
    assert "notas1.txt" in response.answer


def test_recent_file_references_are_ram_only_and_resolve_when_clear(tmp_path):
    _seed(tmp_path, {"notas1.txt": "uno", "notas2.txt": "dos", "data.json": "{}"})
    runtime = _FakeRuntime(workspace_root=tmp_path)

    found = runtime.respond("buscame los txt de aca")
    first = runtime.respond("leeme uno")
    other = runtime.respond("el otro tambien")

    assert found.route == "local"
    assert found.metadata["tool"] == "filesystem.find"
    assert first.route == "local"
    assert first.metadata["tool"] == "filesystem.read"
    assert "uno" in first.answer
    assert other.route == "local"
    assert other.metadata["tool"] == "filesystem.read"
    assert "dos" in other.answer


def test_workspace_proposal_still_requires_exact_plan_confirmation(tmp_path):
    _seed(tmp_path, {"notas1.txt": "one", "notas2.txt": "two", "data.json": "{}"})
    runtime = _FakeRuntime(workspace_root=tmp_path)

    proposal = runtime.respond("pone los txt aparte pero los json ni los toques")
    exact_plan = runtime.respond("si")

    assert proposal.metadata["status"] == "PROPOSED"
    assert exact_plan.route == "multi_action"
    assert exact_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert str(tmp_path.resolve()) in exact_plan.answer
    assert not (tmp_path / "TXT").exists()


def _patch_transaction_state(monkeypatch, tmp_path: Path) -> None:
    import butterfly.actions.multi as multi_module
    import butterfly.actions.undo as undo_module
    import butterfly.actions.executor as executor_module

    state = tmp_path / ".state"
    monkeypatch.setattr(multi_module, "STATE_DIR", state)
    monkeypatch.setattr(multi_module, "TRANSACTION_LEDGER_PATH", state / "transaction_ledger.jsonl")
    monkeypatch.setattr(undo_module, "LEDGER_PATH", state / "action_ledger.jsonl")
    monkeypatch.setattr(undo_module, "UNDO_DIR", state / "undo")
    monkeypatch.setattr(executor_module, "UNDO_DIR", state / "undo")


def test_pending_workspace_proposal_survives_inspection_and_approval_flow(tmp_path, monkeypatch):
    _patch_transaction_state(monkeypatch, tmp_path)
    _seed(tmp_path, {
        "notas1.txt": "uno",
        "notas2.txt": "dos",
        "config.json": "{}",
        "datos.json": "{}",
    })
    runtime = _FakeRuntime(workspace_root=tmp_path)

    proposal = runtime.respond("pone los txt aparte pero los json ni los toques")
    revised = runtime.respond("nah mejor deja notas2 donde esta")
    inspection = runtime.respond("que vas a hacer exactamente?")
    exact_plan = runtime.respond("si")

    assert proposal.metadata["status"] == "PROPOSED"
    assert revised.metadata["status"] == "PROPOSED"
    revised_files = [Path(file).name for group in revised.metadata["proposal"]["groups"] for file in group["files"]]
    assert revised_files == ["notas1.txt"]
    assert "notas2.txt" in "\n".join(revised.metadata["proposal"]["exclusions"])
    assert inspection.route == "workspace_planning"
    assert inspection.metadata["status"] == "PROPOSED"
    assert "todavia es una propuesta" in inspection.answer
    assert "notas1.txt" in inspection.answer
    assert "notas2.txt" in inspection.answer
    assert exact_plan.route == "multi_action"
    assert exact_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert "filesystem.move_file" in exact_plan.answer
    assert not (tmp_path / "TXT").exists()

    executed = runtime.respond("dale")

    assert executed.route == "multi_action"
    assert executed.metadata["status"] == "SUCCESS"
    assert (tmp_path / "TXT" / "notas1.txt").exists()
    assert (tmp_path / "notas2.txt").exists()
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "datos.json").exists()

    history = runtime.respond("que fue lo ultimo que hiciste?")
    undo_plan = runtime.respond("deshacelo")
    undone = runtime.respond("si")

    assert history.route == "operation_history"
    assert history.metadata["status"] == "FOUND"
    assert "notas1.txt" in history.answer
    assert undo_plan.route in {"local_action", "multi_action"}
    assert undo_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert undone.metadata["status"] == "SUCCESS"
    assert (tmp_path / "notas1.txt").exists()
    assert not (tmp_path / "TXT" / "notas1.txt").exists()


def test_pending_workspace_context_controls_reject_cancel_and_unrelated_prompts(tmp_path):
    _seed(tmp_path, {"notas1.txt": "uno", "notas2.txt": "dos", "datos.json": "{}"})
    runtime = _FakeRuntime(workspace_root=tmp_path)

    runtime.respond("pone los txt aparte pero los json ni los toques")
    unrelated = runtime.respond("7 * 8")
    approved = runtime.respond("si")

    assert unrelated.route == "arithmetic"
    assert unrelated.answer == "56"
    assert approved.route == "multi_action"
    assert approved.metadata["status"] == "NEEDS_CONFIRMATION"
    assert not (tmp_path / "TXT").exists()

    runtime = _FakeRuntime(workspace_root=tmp_path)
    runtime.respond("pone los txt aparte pero los json ni los toques")
    rejected = runtime.respond("no")
    assert rejected.metadata["status"] == "REJECTED"
    assert not (tmp_path / "TXT").exists()

    runtime = _FakeRuntime(workspace_root=tmp_path)
    runtime.respond("pone los txt aparte pero los json ni los toques")
    cancelled = runtime.respond("cancelalo")
    assert cancelled.metadata["status"] == "CANCELLED"
    assert not (tmp_path / "TXT").exists()


def test_contextual_confirmation_without_pending_never_routes_to_memory(tmp_path):
    runtime = _FakeRuntime(workspace_root=tmp_path)

    yes = runtime.respond("si")
    question = runtime.respond("que vas a tocar?")

    assert yes.route == "ask"
    assert yes.metadata["status"] == "NO_PENDING_STATE"
    assert yes.answer.strip()
    assert question.route == "ask"
    assert question.metadata["status"] == "NO_PENDING_STATE"
    assert question.answer.strip()

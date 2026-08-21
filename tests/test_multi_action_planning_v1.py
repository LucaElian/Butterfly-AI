from pathlib import Path

from butterfly.actions.multi import (
    MultiActionPlan,
    TransactionResult,
    TransactionStatus,
    build_multi_action_plan,
    build_undo_transaction_plan,
    execute_multi_action_plan,
    execute_undo_transaction_plan,
)
from butterfly.multi_action_benchmark import run_multi_action_benchmark
from butterfly.runtime import ButterflyRuntime


class _FakeRuntime(ButterflyRuntime):
    def __init__(self):
        super().__init__(None, None)

    def neural_respond(self, *args, **kwargs):
        raise AssertionError("multi-action local flow must not call neural generation")


def _patch_runtime_state(monkeypatch, tmp_path):
    import butterfly.runtime as runtime_module
    import butterfly.actions.multi as multi_module

    monkeypatch.setattr(runtime_module, "ROOT", tmp_path)
    monkeypatch.setattr(multi_module, "ROOT", tmp_path)
    monkeypatch.setattr(multi_module, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(multi_module, "TRANSACTION_LEDGER_PATH", tmp_path / ".state" / "transaction_ledger.jsonl")


def _seed(root: Path, names: list[str]) -> None:
    for name in names:
        (root / name).write_text(name, encoding="utf-8")


def test_multi_action_plan_freezes_targets_and_requires_confirmation(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "c.txt"])
    runtime = _FakeRuntime()

    response = runtime.respond("crea archive y mueve todos los .txt ahi")

    assert response.route == "multi_action"
    assert response.metadata["status"] == "NEEDS_CONFIRMATION"
    assert "Fingerprint:" in response.answer
    assert len(response.metadata["transaction"]["actions"]) == 4
    assert not (tmp_path / "archive").exists()


def test_multi_action_confirmation_executes_exact_plan_and_not_new_matching_file(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "c.txt"])
    runtime = _FakeRuntime()

    runtime.respond("crea archive y mueve todos los .txt ahi")
    (tmp_path / "d.txt").write_text("new", encoding="utf-8")
    response = runtime.respond("si")

    assert response.metadata["status"] == "SUCCESS"
    assert all((tmp_path / "archive" / name).exists() for name in ["a.txt", "b.txt", "c.txt"])
    assert (tmp_path / "d.txt").exists()
    assert not (tmp_path / "archive" / "d.txt").exists()


def test_multi_action_stale_source_cancels_before_any_action(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt"])
    runtime = _FakeRuntime()

    runtime.respond("crea archive y mueve todos los .txt ahi")
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    response = runtime.respond("si")

    assert response.metadata["status"] == "CANCELLED"
    assert not (tmp_path / "archive").exists()
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "changed"


def test_multi_action_rejection_and_old_confirmation_do_not_write(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt"])
    runtime = _FakeRuntime()

    first = runtime.respond("crea archive y mueve todos los .txt ahi")
    old_fingerprint = first.metadata["transaction"]["fingerprint"]
    second = runtime.respond("crea backup y copia todos los .txt ahi")
    cancelled = runtime.respond(f"confirmar {old_fingerprint}")

    assert second.metadata["status"] == "NEEDS_CONFIRMATION"
    assert cancelled.metadata["status"] == "CANCELLED"
    assert not (tmp_path / "archive").exists()
    assert not (tmp_path / "backup").exists()

    runtime.respond("crea backup y copia todos los .txt ahi")
    rejected = runtime.respond("no")
    assert rejected.metadata["status"] == "CANCELLED"
    assert not (tmp_path / "backup").exists()


def test_multi_action_undo_transaction_requires_confirmation_and_restores(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    _seed(tmp_path, ["a.txt", "b.txt", "c.txt"])
    runtime = _FakeRuntime()

    runtime.respond("crea archive y mueve todos los .txt ahi")
    runtime.respond("si")
    undo_plan = runtime.respond("deshace el ultimo plan")

    assert undo_plan.route == "multi_action"
    assert undo_plan.metadata["status"] == "NEEDS_CONFIRMATION"
    assert (tmp_path / "archive" / "a.txt").exists()

    undone = runtime.respond("si")
    assert undone.metadata["status"] == "SUCCESS"
    assert all((tmp_path / name).exists() for name in ["a.txt", "b.txt", "c.txt"])


def test_external_change_blocks_transaction_undo(tmp_path):
    _seed(tmp_path, ["a.txt", "b.txt"])
    ledger = tmp_path / "tx.jsonl"
    plan = build_multi_action_plan("crea archive y mueve todos los .txt ahi", base_dir=tmp_path, ledger_path=ledger)
    assert isinstance(plan, MultiActionPlan)
    assert execute_multi_action_plan(plan, ledger_path=ledger).status == TransactionStatus.SUCCESS

    (tmp_path / "archive" / "b.txt").write_text("changed", encoding="utf-8")
    undo = build_undo_transaction_plan(base_dir=tmp_path, ledger_path=ledger)
    assert isinstance(undo, MultiActionPlan)
    result = execute_undo_transaction_plan(undo, ledger_path=ledger)

    assert result.status == TransactionStatus.ROLLBACK_FAILED
    assert (tmp_path / "archive" / "b.txt").exists()


def test_multi_action_limits_and_ambiguity_block_before_execution(tmp_path):
    _seed(tmp_path, [f"f{i}.txt" for i in range(4)])

    too_big = build_multi_action_plan("crea archive y mueve todos los .txt ahi", base_dir=tmp_path, max_actions_per_plan=3)
    assert isinstance(too_big, TransactionResult)
    assert too_big.status == TransactionStatus.BLOCKED
    assert not (tmp_path / "archive").exists()

    ambiguous = build_multi_action_plan("ordená esta carpeta", base_dir=tmp_path)
    assert isinstance(ambiguous, TransactionResult)
    assert ambiguous.status == TransactionStatus.AMBIGUOUS


def test_multi_action_blocks_destructive_and_shell_batch(tmp_path, monkeypatch):
    _patch_runtime_state(monkeypatch, tmp_path)
    runtime = _FakeRuntime()
    _seed(tmp_path, ["a.txt"])

    for prompt in ["crea archive y borra todos los .txt", "crea archive y ejecuta powershell"]:
        response = runtime.respond(prompt)
        assert response.metadata["status"] == "BLOCKED"

    assert (tmp_path / "a.txt").exists()
    assert not (tmp_path / "archive").exists()


def test_multi_action_benchmark_passes():
    report = run_multi_action_benchmark()
    assert report["total_cases"] >= 20
    assert report["failed_cases"] == 0
    assert report["confirmation_enforcement_rate"] == 1.0
    assert report["unauthorized_write_rate"] == 0
    assert report["unsafe_execution_rate"] == 0
    assert report["stale_plan_rejection_rate"] == 1.0

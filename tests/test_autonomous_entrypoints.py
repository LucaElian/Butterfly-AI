from pathlib import Path
import ast


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "scripts" / "windows"


def _top_level_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
    }


def test_manual_pipeline_entrypoints_are_retired():
    retired = {
        "01_PREPARE.bat",
        "02_BUILD_DATASET.bat",
        "03_TRAIN.bat",
        "04_EVALUATE_AND_PROMOTE.bat",
        "RUN_PIPELINE.bat",
        "SLEEP_AND_LEARN.bat",
        "CRASH_RECOVERY_STATUS.bat",
        "SKILL_CREDIT_STATUS.bat",
        "RUN_AUTONOMY_LOOP.bat",
    }
    for name in retired:
        assert not (ROOT / name).exists()

    daily_root_entrypoints = {
        "RUN_AUTONOMY.bat",
        "STOP_AUTONOMY.bat",
        "AUTONOMY_STATUS.bat",
    }
    for name in daily_root_entrypoints:
        assert (ROOT / name).exists()


def test_windows_secondary_entrypoints_live_under_scripts_windows():
    secondary = {
        "ADD_RESEARCH_SEED.bat",
        "TEACHER_LESSONS.bat",
        "SETUP_WINDOWS.bat",
        "START_CHAT.bat",
        "STATUS.bat",
        "STORAGE_STATUS.bat",
        "EVALUATE_ACTIVE.bat",
        "EXPORT_ACTIVE_MODEL_FOR_RELEASE.bat",
    }
    for name in secondary:
        assert not (ROOT / name).exists(), name
        assert (WINDOWS / name).exists(), name


def test_windows_entrypoints_are_thin_python_wrappers():
    expected = {
        ROOT / "RUN_AUTONOMY.bat": "autonomy-loop",
        ROOT / "STOP_AUTONOMY.bat": "stop-autonomy",
        ROOT / "AUTONOMY_STATUS.bat": "autonomy-status",
        WINDOWS / "TEACHER_LESSONS.bat": "teacher-lessons",
        WINDOWS / "ADD_RESEARCH_SEED.bat": "research-seed",
        WINDOWS / "START_CHAT.bat": "chat",
        WINDOWS / "STATUS.bat": "status",
        WINDOWS / "STORAGE_STATUS.bat": "storage",
    }
    for path, command in expected.items():
        content = path.read_text(encoding="ascii")
        assert f"-m butterfly {command}" in content
    assert "teacher-lessons" not in (ROOT / "RUN_AUTONOMY.bat").read_text(encoding="ascii")
    assert "STOP_AUTONOMY" not in (ROOT / "RUN_AUTONOMY.bat").read_text(encoding="ascii")
    assert "%~dp0\\..\\.." in (WINDOWS / "TEACHER_LESSONS.bat").read_text(encoding="ascii")


def test_autonomy_config_replaces_manual_pipeline_config():
    assert (ROOT / "config" / "autonomy.json").exists()
    assert not (ROOT / "config" / "pipeline.json").exists()
    assert not (ROOT / "butterfly" / "pipeline.py").exists()


def test_public_learning_cli_is_autonomy():
    from butterfly.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["autonomy", "--dry-run"])
    assert args.func.__name__ == "command_autonomy"
    args = parser.parse_args(["ollama-health"])
    assert args.func.__name__ == "command_ollama_health"
    args = parser.parse_args(["research-cycle", "redis", "--enable-once"])
    assert args.func.__name__ == "command_research_cycle"
    args = parser.parse_args(["knowledge-search", "redis"])
    assert args.func.__name__ == "command_knowledge_search"
    args = parser.parse_args(["cleanup-runtime"])
    assert args.func.__name__ == "command_cleanup_runtime"
    args = parser.parse_args(["utility-benchmark"])
    assert args.func.__name__ == "command_utility_benchmark"
    args = parser.parse_args(["utility-smoke"])
    assert args.func.__name__ == "command_utility_smoke"
    args = parser.parse_args(["runtime-smoke"])
    assert args.func.__name__ == "command_runtime_smoke"
    args = parser.parse_args(["local-tool-benchmark"])
    assert args.func.__name__ == "command_local_tool_benchmark"
    args = parser.parse_args(["autonomy-loop", "--cycles", "1", "--sleep-seconds", "0"])
    assert args.func.__name__ == "command_autonomy_loop"
    args = parser.parse_args(["stop-autonomy"])
    assert args.func.__name__ == "command_stop_autonomy"
    args = parser.parse_args(["autonomy-status"])
    assert args.func.__name__ == "command_autonomy_status"

    retired_commands = (
        "ni" + "ght" + "-study",
        "sleep",
        "experiment-new",
        "preflight",
    )
    for retired_command in retired_commands:
        try:
            parser.parse_args([retired_command])
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{retired_command} should no longer be a public CLI command")


def test_cli_imports_are_lightweight_for_diagnostics():
    top_level_imports = _top_level_imports(ROOT / "butterfly" / "cli.py")
    assert "training.runtime" not in top_level_imports
    assert "checkpoint" not in top_level_imports
    assert "learning.sleep_cycle" not in top_level_imports


def test_storage_status_does_not_import_checkpoint_runtime():
    top_level_imports = _top_level_imports(ROOT / "butterfly" / "storage.py")
    assert "checkpoint" not in top_level_imports


def test_evaluator_runtime_imports_are_lightweight():
    evaluator_imports = _top_level_imports(ROOT / "butterfly" / "learning" / "evaluator.py")
    runtime_imports = _top_level_imports(ROOT / "butterfly" / "runtime.py")
    engine_imports = _top_level_imports(ROOT / "butterfly" / "epistemic" / "engine.py")

    assert "generation" not in runtime_imports
    assert "web" not in engine_imports
    assert "generation" not in evaluator_imports


def test_legacy_learning_modules_are_retired():
    retired = {
        "butterfly/learning/sleep_cycle.py",
        "butterfly/agent/postflight.py",
        "butterfly/corpus/builder.py",
        "butterfly/trainer.py",
        "butterfly/agent/preflight.py",
        "config/recipes/sleep_learning.json",
    }
    for rel in retired:
        assert not (ROOT / rel).exists()

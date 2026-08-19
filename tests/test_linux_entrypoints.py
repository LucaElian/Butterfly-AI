from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINUX = ROOT / "scripts" / "linux"
SCRIPTS = [
    "SETUP_LINUX.sh",
    "RUN_AUTONOMY.sh",
    "STOP_AUTONOMY.sh",
    "TEACHER_LESSONS.sh",
    "ADD_RESEARCH_SEED.sh",
    "AUTONOMY_STATUS.sh",
    "INSTALL_AUTONOMY_SERVICE.sh",
]


def test_linux_entrypoints_live_under_scripts_linux_and_use_lf():
    for name in SCRIPTS:
        root_copy = ROOT / name
        assert not root_copy.exists(), name

        data = (LINUX / name).read_bytes()
        assert data.startswith(b"#!/usr/bin/env bash\n"), name
        assert b"\r\n" not in data, name


def test_linux_cloud_service_uses_self_managed_autonomy():
    service_installer = (LINUX / "INSTALL_AUTONOMY_SERVICE.sh").read_text(encoding="utf-8")
    run_script = (LINUX / "RUN_AUTONOMY.sh").read_text(encoding="utf-8")

    assert "scripts/linux/RUN_AUTONOMY.sh" in service_installer
    assert "RUN_AUTONOMY_LOOP.sh" not in service_installer
    assert "BUTTERFLY_AUTONOMY_CONSOLE=compact" in service_installer
    assert "-m butterfly autonomy-loop" in run_script
    assert "teacher-lessons" not in run_script


def test_linux_entrypoints_are_thin_python_wrappers():
    expected = {
        "RUN_AUTONOMY.sh": "autonomy-loop",
        "STOP_AUTONOMY.sh": "stop-autonomy",
        "AUTONOMY_STATUS.sh": "autonomy-status",
        "TEACHER_LESSONS.sh": "teacher-lessons",
        "ADD_RESEARCH_SEED.sh": "research-seed",
    }
    for filename, command in expected.items():
        content = (LINUX / filename).read_text(encoding="utf-8")
        assert f"-m butterfly {command}" in content
        assert "ROOT_DIR" in content
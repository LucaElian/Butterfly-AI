"""Real Windows lifecycle smoke test; no UI or Ollama required."""
import os
import sys
import time

import pytest

from butterfly.computer_use.windows_process import OwnedWindowsProcess


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Objects required")
def test_owned_job_accepts_actual_venv_interpreter_and_cleans_up(tmp_path):
    import win32api
    import win32con
    import win32event

    path = tmp_path / "child.pid"
    code = ("import os, pathlib, sys, time; "
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)")
    handle = None
    try:
        with OwnedWindowsProcess([sys.executable, "-c", code, str(path)]) as child:
            deadline = time.monotonic() + 10
            while not path.exists() or not path.read_text().strip():
                if child.poll() is not None or time.monotonic() >= deadline:
                    pytest.fail("Owned interpreter did not publish its PID")
                time.sleep(0.05)
            pid = int(path.read_text())
            assert child.owns_live_pid(pid)
            assert not child.owns_live_pid(os.getpid())
            handle = win32api.OpenProcess(win32event.SYNCHRONIZE, False, pid)
        assert win32event.WaitForSingleObject(handle, 5000) == win32event.WAIT_OBJECT_0
    finally:
        if handle is not None:
            handle.Close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Objects required")
def test_owned_job_wait_returns_child_exit_code():
    with OwnedWindowsProcess([sys.executable, "-c", "raise SystemExit(7)"]) as child:
        assert child.wait(10) == 7

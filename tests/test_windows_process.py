import json
import os
import subprocess
import sys

import pytest

from butterfly.computer_use.windows_process import OwnedWindowsProcess


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Requires Windows jobs")


def test_owned_python_preserves_environment_and_process_identity(tmp_path):
    pytest.importorskip("win32job")
    output = tmp_path / "python.json"
    script = (
        "import json, os, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps([os.getpid(), sys.prefix]), encoding='utf-8')"
    )
    with OwnedWindowsProcess.python(["-B", "-c", script, str(output)]) as owned:
        assert owned.wait(10) == 0
        pid, prefix = json.loads(output.read_text(encoding="utf-8"))
        assert pid == owned.pid
        assert os.path.samefile(prefix, sys.prefix)
        assert not owned.owns_live_pid(pid)


def test_owned_job_rejects_other_processes_and_cleans_up_on_timeout():
    pytest.importorskip("win32job")
    import win32api
    import win32con
    import win32event

    args = ["-B", "-c", "import time; time.sleep(30)"]
    with OwnedWindowsProcess.python(args) as other:
        with OwnedWindowsProcess.python(args) as owned:
            handle = win32api.OpenProcess(win32con.SYNCHRONIZE, False, owned.pid)
            try:
                assert owned.owns_live_pid(owned.pid)
                assert not owned.owns_live_pid(other.pid)
                assert not owned.owns_live_pid(os.getpid())
                with pytest.raises(subprocess.TimeoutExpired):
                    owned.wait(0)
            except BaseException:
                handle.Close()
                raise
        try:
            assert win32event.WaitForSingleObject(handle, 1000) == win32event.WAIT_OBJECT_0
            assert other.owns_live_pid(other.pid)
        finally:
            handle.Close()


def test_owned_job_wait_returns_child_exit_code():
    pytest.importorskip("win32job")
    with OwnedWindowsProcess([sys.executable, "-c", "raise SystemExit(7)"]) as child:
        assert child.wait(10) == 7

"""Windows-owned process tree with fail-closed lifecycle management."""
from __future__ import annotations

import os
import subprocess
import sys
import time


def _create_anonymous_job(handle_type):
    import ctypes
    from ctypes import wintypes

    # The pywin32 binding for CreateJobObject rejects a null name.
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateJobObjectW
    create.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    handle = create(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle_type(handle)


class OwnedWindowsProcess:
    """Assign the suspended launcher to a private job before it can spawn.

    Descendants (including the Windows venv interpreter) inherit the job.
    No unrelated process is assigned, terminated, or accepted as a member.
    """

    @classmethod
    def python(cls, args):
        """Run the current CPython image directly with its venv configuration."""
        import win32api

        executable = win32api.GetModuleFileName(0)
        env = os.environ.copy()
        if os.path.normcase(executable) != os.path.normcase(sys.executable):
            # CPython consumes this variable to locate the original pyvenv.cfg.
            env["__PYVENV_LAUNCHER__"] = sys.executable
        return cls([executable, *args], env=env)

    def __init__(self, argv, *, env=None):
        if sys.platform != "win32":
            raise RuntimeError("Windows process jobs require Windows")
        import win32api
        import win32con
        import win32event
        import win32job
        import win32process
        import pywintypes

        self.api, self.con, self.event, self.job_api, self.process_api = (
            win32api, win32con, win32event, win32job, win32process)
        self.argv = list(argv)
        self.win_error = pywintypes.error
        self.job = self.process = None
        thread = None
        try:
            self.job = _create_anonymous_job(pywintypes.HANDLE)
            limits = win32job.QueryInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation)
            limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation, limits)
            self.process, thread, self.pid, _ = win32process.CreateProcess(
                self.argv[0], subprocess.list2cmdline(self.argv), None, None, False,
                win32con.CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW, env, None,
                win32process.STARTUPINFO())
            win32job.AssignProcessToJobObject(self.job, self.process)
            win32process.ResumeThread(thread)
        except BaseException as exc:
            # If assignment itself failed, the still-suspended launcher is
            # not yet covered by the job. Terminate only our created handle.
            try:
                if self.process is not None:
                    win32process.TerminateProcess(self.process, 1)
            finally:
                if self.job is not None:
                    self.job.Close()
                    self.job = None
                if self.process is not None:
                    self.process.Close()
                    self.process = None
            if isinstance(exc, self.win_error):
                raise RuntimeError(f"Could not start owned Windows process: {exc}") from exc
            raise
        finally:
            if thread is not None:
                thread.Close()

    def poll(self):
        if self.event.WaitForSingleObject(self.process, 0) == self.event.WAIT_TIMEOUT:
            return None
        return self.process_api.GetExitCodeProcess(self.process)

    def wait(self, timeout):
        result = self.event.WaitForSingleObject(self.process, int(timeout * 1000))
        if result == self.event.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        if result != self.event.WAIT_OBJECT_0:
            raise RuntimeError("Unexpected Windows process wait result")
        return self.process_api.GetExitCodeProcess(self.process)

    def owns_live_pid(self, pid):
        if type(pid) is not int or pid <= 0:
            return False
        try:
            handle = self.api.OpenProcess(
                self.con.PROCESS_QUERY_INFORMATION | self.con.SYNCHRONIZE, False, pid)
        except (OSError, self.win_error):
            return False
        try:
            return (self.job_api.IsProcessInJob(handle, self.job)
                    and self.event.WaitForSingleObject(handle, 0) == self.event.WAIT_TIMEOUT)
        finally:
            handle.Close()

    def close(self):
        try:
            if self.job is not None:
                # Terminate this private process tree, not a process selected
                # by a filename, window title, or untrusted reported PID.
                self.job_api.TerminateJobObject(self.job, 1)
                deadline = time.monotonic() + 5
                while True:
                    accounting = self.job_api.QueryInformationJobObject(
                        self.job, self.job_api.JobObjectBasicAccountingInformation)
                    if accounting["ActiveProcesses"] == 0:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Owned process tree cleanup timed out")
                    time.sleep(0.05)
        finally:
            try:
                if self.job is not None:
                    self.job.Close()
                    self.job = None
            finally:
                if self.process is not None:
                    self.process.Close()
                    self.process = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

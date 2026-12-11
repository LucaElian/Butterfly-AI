# Computer practice: real owned Windows fixture

```bash
python -m butterfly computer-practice --model llama3.1:8b
```

Requires Windows, existing computer-use dependencies and installed local Ollama.
Run with Autonomy idle. The command launches its own temporary non-activating
Win32 fixture with two buttons and a counter, chooses a random goal from 2
through 5, observes the controls with UI Automation, asks the model for a
structured choice among observed IDs, invokes the permitted control, and
verifies the resulting counter via fixture-owned state. Maximum five model
actions. No physical input, arbitrary window access, external effects,
screenshots, shell execution by the model, or new model downloads.
Each UI operation uses a bounded subprocess, verifies the fixture token,
process, window and control identity, and rejects overshoots. Foreground
window is sampled and fixture activation checked; this is not proof that
focus never changed between samples. Failure stops the exercise. The fixture
is terminated and temporary state cleaned up. Report contains synthetic
observations and results only. No weights or memory lessons are modified;
this is the first real action loop, not an autonomous training cycle.
Windows integration must be tested on the user's host. The pure tests
exercise only the bounded loop, not the real UIA implementation.

```bash
python -m pytest tests/test_computer_practice.py -q
```

## Activation and identity diagnostics

The fixture is shown with SetWindowPos and SWP_NOACTIVATE rather than
the first ShowWindow call, whose behavior can depend on startup settings.
Fixture and UIA subprocesses do not create a console window. Identity
validation reports individual invariant failures (token, process, HWND,
class, title, activation, or counter). Window class comparison is
case-insensitive; the title and ownership remain exact. Before Invoke,
the selected control's ownership, class, ID, name and availability are
checked again. Any activation remains a hard stop. No input fallback.
These changes address plausible startup causes, but the actual cause of
a prior generic identity error cannot be determined retrospectively.

## Windows venv launcher ownership

A Windows virtual environment may launch a second Python process. The
launcher PID is not necessarily the process that owns the window. The
fixture and each UIA subprocess now start suspended, are assigned to
their own private Windows Job Object, and resume only after assignment.
The actual PID reported by the fixture is accepted only if the OS confirms
it is a live member of the fixture job, and the original token, HWND,
window PID, title, class, and activation checks still pass. Job closure
terminates the owned tree, including descendants on timeout. There is no
fallback to trusting a reported PID or killing processes by name.
A failure to establish job membership blocks the exercise. This change
has not been validated on the target Windows host. The older standalone
selftest is unchanged; use computer-practice for this integration.


## Attempt reporting

Run only one practice attempt at a time. The command atomically replaces
`reports/computer-practice-latest.json` at startup with a unique attempt ID
and status `running`. A normal final report is published only after the
model identity check and owned-process and temporary-directory cleanup.
If an exception occurs, the report records status `error`, the last
operation phase reached and the exception class, without persisting raw
exception messages or tracebacks. The original exception still reaches the
CLI. A successful episode followed by a cleanup failure is not a successful
attempt (the separate `episode_status` may still say `goal_verified`).
An abrupt interruption may leave status `running`; it is never proof of
success. A report write failure can prevent the update; consult the command
exit status and attempt ID as well. Phase names identify the last operation
entered, not necessarily the root cause. Only completed episode evidence is
retained; a mid-episode exception does not reconstruct partial steps.

For local validation with Autonomy idle:

```bash
python -m pytest tests/test_windows_process.py tests/test_computer_practice.py -q
python -m butterfly computer-practice --model llama3.1:8b
```

Check the command exit status and the current attempt report. The Windows
lifecycle tests and the real UI exercise must run on the target Windows
machine; simulated reporting tests alone do not validate UI integration.

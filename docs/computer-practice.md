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

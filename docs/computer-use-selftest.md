# Computer Use — Windows integration self-test

Run with the existing virtual environment and optional Windows dependencies:

```bash
python -m butterfly.computer_use.selftest
```

No Calculator, HWND selection, or manual clicks are needed. The command creates
a temporary native test window without requesting activation, looks for its
own test button through UI Automation, invokes it once through InvokePattern,
and verifies that the independent fixture counter changed from 0 to 1. It
also checks whether the fixture reported activation and whether foreground
handles were identical at the two samples. The foreground samples cannot
prove that no transient focus change occurred elsewhere. Do not interact with
the test window or switch focus while the short probe runs.

The fixture and probe are separate processes with bounded startup, invocation
and verification waits. The fixture is terminated on exit and its temporary
state is deleted. No screenshots, existing application interactions, model
training, or changes to the main runtime are performed.

The self-test reports failure if UIA does not expose the test button or does
not support the Invoke pattern. It must be validated on Windows; unit tests
only check result evaluation. A pass proves one controlled native UI scenario,
not general desktop control or compatibility with games. Application-specific
accessibility gaps require separate adapters or an isolated desktop.

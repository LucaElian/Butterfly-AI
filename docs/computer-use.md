# Computer Use — Phase 1 (observation only)

This experimental module is independent from the existing BrainBackend, runtime,
memory database, action executor and model promotion policy. It does not click,
type, change focus, execute programs, or train models. No changes to the existing
base requirements are needed.

## Windows setup

From the activated ButterflyAI virtual environment:

```bash
python -m pip install -r requirements-computer-use.txt
python -m butterfly.computer_use monitors
python -m butterfly.computer_use windows
python -m butterfly.computer_use inspect --hwnd 123456 --max-depth 3 --max-nodes 80
python -m pytest tests/test_computer_use_observation.py -q
python -m pytest -q
```

Replace 123456 with the HWND of an open test window, e.g. Calculator.
Leave it visible and put the terminal on another monitor. The windows command
reports focus separately. The accessibility tree may expose buttons, labels,
automation IDs, bounds and visibility, depending on the application.

Optional explicit screenshot (local only, no automatic saving or upload):

```bash
python -m butterfly.computer_use capture --monitor 3 --output screen-test.png
```

The output file must not exist. Monitor indices are enumerated at runtime.
Screenshots reflect visible desktop pixels, not hidden or occluded windows.
DPI scaling may cause differences in window versus screen coordinates.
Inspection is limited by depth and number of visited controls; slow UIA
providers may still block individual calls. UIA may return very few elements
for custom-rendered apps or games. No password values or editable text values
are queried; window titles, labels and screenshots can still contain personal
information. Use test windows, inspect output before sharing, do not commit
screenshots, and do not run elevated.

The fake-backend tests validate CLI and bounded observation logic, not Windows
COM or capture compatibility. Validate against the actual Windows/Python
environment before adding any execution capability.

Next phase: explicit, narrowly scoped, independently verified UI actions in a
test application, with authorization and no global input fallback.


## Automatic target selection and fallback

```bash
python -m butterfly.computer_use inspect --title Calculator --max-depth 5 --max-nodes 150
```

Open the target application first. Exact title matches take priority over
substring matches; ambiguous matches are rejected instead of guessing.
When UIA exposes only an outer container, the observer also tries up to
seven visible native descendant window handles, scoped to the selected
window. The JSON includes the chosen source handle, attempted roots, and
a limited-tree status when no richer accessibility tree is found.
This does not guarantee support for every application, and it does not
perform OCR or issue inputs. Each root has its own bounded traversal.


For duplicate window titles, run a read-only diagnostic without selecting HWNDs:

```bash
python -m butterfly.computer_use inspect --title Calculator --all-matches --max-depth 5 --max-nodes 150
```

This reports up to five matching windows, accessible control counts, a small
sample of enabled visible interactive controls, and errors for individual
windows. No target is selected for execution. Review window titles and
control labels for private information before sharing output.

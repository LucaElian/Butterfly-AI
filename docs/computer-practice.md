# Computer practice: real owned Windows fixture

```bash
python -m butterfly computer-practice --model llama3.1:8b
```

Requires an interactive Windows desktop, computer-use dependencies and an
already installed local Ollama model. Run with Autonomy idle. The command
launches a temporary Win32 fixture with two controls and a counter and samples
a goal from 2 through 5. It observes the controls with UI Automation (UIA) and
asks the model for a structured choice among observed IDs, up to five actions.
It writes synthetic observations and results to
`reports/computer-practice-latest.json` after cleaning up the owned processes
and temporary state. The command uses no physical input or screenshots and
does not control other windows, download models or update weights or memory.

```bash
python -m pytest tests/test_computer_practice.py tests/test_windows_process.py -q
```

## Action and identity checks

The fixture is shown with `SetWindowPos` and `SWP_NOACTIVATE`. On the
tested Windows host, the legacy Win32 button's UIA `Invoke()` incremented
the counter and sent `WM_ACTIVATE`, even though the foreground window was
unchanged by the next sample. The practice fixture now exposes a private
window message for the same bounded action. UIA still observes the actual
controls and checks the updated counter label after the action, alongside
the fixture's own state.

Before dispatch, the bounded inspection subprocess rechecks the token,
original HWND, PID, title, class, control identity and availability. The
fixture itself rejects stale counts, unrecognized actions, overshoots and
activation. The foreground check samples the desktop and cannot rule out
every change between samples. The private message is a contract with this
test fixture and provides no support for acting on arbitrary application
controls. Any invalid transition ends the episode.

## Windows process ownership

The installed pywin32 binding rejected a null job name. The native
`CreateJobObjectW` call creates a genuinely anonymous job. On the tested
Microsoft Store Python installation, the venv launcher started the actual
fixture outside its assigned job. The fixture and inspectors now start
the running CPython executable directly with the venv configuration,
without a console window. Each starts suspended and resumes only after
assignment to its own anonymous Job Object.

Windows must confirm that the reported fixture PID is a live member of
its job. The original token, HWND, PID, title, class and activation checks
still apply. Cleanup terminates the owned job and waits for its process
count to reach zero, including on a timeout. The Windows tests exercise
venv preservation, job identity and cleanup. The standalone
`butterfly.computer_use.selftest` module uses a separate implementation.

## Verified on Windows

Using the existing Microsoft Store CPython 3.13 venv and local Ollama,
`llama3.1:8b` reached goal 4 and `qwen2.5:3b` reached goal 2. A separate
Llama episode with goal 3 stopped at 2 when a second +2 was blocked.
No fixture or inspector process remained after the runs. These episodes
validate the owned Windows integration and the overshoot guard. They do
not demonstrate general desktop control, learning or transfer to other
tasks.

## Transfer to unseen Windows tasks

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-transfer --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

The command runs the same nine cases once per model on separate owned
windows. There are three reference cases using the original controls
and six unseen cases grouped by what changes:

- **Control mapping:** the same +1 and +2 operations with the order
  reversed and their IDs swapped or renumbered.
- **Initial state:** the counter starts at 1 or 2 and the model must
  account for that state when selecting a control.
- **Action effects:** the available steps are +2 and +3. A legal move
  can leave an unreachable remainder, so exact completion requires
  choosing a sequence that fits the target.

Each decision uses the same structured action schema and prompt, with
the observed controls, visible count, and target as input. The model
receives no case ID, solution, feedback retry, or memory retrieval.
Success requires reaching the exact target within five actions. Every
invocation must pass the process, window, control, counter, activation
and sampled foreground checks. An overshoot or malformed model choice
ends the episode before invocation. A failed Windows verification stops
the comparison. Each model request uses a 30-second timeout.

### Windows results, 2026-12-10

| Installed model | Reference | Control mapping | Initial state | Action effects | All unseen |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llama3.1:8b` | 1/3 | 2/2 | 1/2 | 1/2 | 4/6 |
| `qwen2.5:3b` | 2/3 | 2/2 | 2/2 | 0/2 | 4/6 |
| `gemma3:4b` | 2/3 | 2/2 | 2/2 | 0/2 | 4/6 |

Of 27 episodes, 17 reached their goal and 10 stopped before an overshoot.
All 62 invoked actions were verified against fixture state and the UIA
label, with unchanged foreground at the operation samples. All three
models failed the original target 3 after reaching 2, then succeeded
with the reversed control mapping for that target. With +2 and +3, all
three failed target 5. Llama alone reached target 4 by choosing +2 twice.

The local report at `reports/computer-practice-transfer-latest.json`
records model digests, per-case outcomes, verified transitions, blocked
choices and the protocol fingerprint
`5a117471b52088260bc765d909d39c6f8d6885d3c5f95d7ca002f6394f388f7c`.
This is a small controlled comparison. The groups differ in difficulty
and some cases vary more than one property, so score differences cannot
isolate the effect of any single change or establish a model ranking.
These results show transfer within the counter fixture. Generalization
to other workflows and learning from experience remain untested.
The report is evaluation evidence and no lessons were written. A next
measurement would use more independent tasks and repeat each case before
using any of the outcomes to design a learning experiment.

## Repeated workflows in owned Windows windows

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workflows --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

The command runs three fresh-window repetitions of four fixed cases for
each model. The model sees the natural-language task, the current UIA
status, and the control IDs, availability, and checked states. Each
decision is a fresh structured Ollama request at temperature zero.
The suite uses the same task order and model options in every repetition.
There is no action history, retry feedback, retrieval, or training.

| Case | Initial state and goal |
| --- | --- |
| `form-export` | Only Drafts checked. Enable Summary and Totals, clear Drafts, and apply. |
| `form-privacy` | Notes and Metadata checked. Leave only Anonymize checked and apply. |
| `order-pending` | Pending order. Validate, pack, label, and dispatch. |
| `order-packed` | Packed order. Label and dispatch. |

Forms expose three native Win32 checkboxes and an Apply button. A wrong
configuration cannot be applied. The order window exposes one enabled
action per stage, so it tests completion of a guided flow and resuming
from observed state. All state is synthetic and temporary. Dispatch and
the form options have no external effects.

Each invocation uses the existing bounded, owned-process lifecycle and
the fixture's private message. The observer verifies native control
identity and UIA state, including checkbox toggles, enabled states,
status text, and foreground samples. Invalid selections stop the
episode. Each episode accepts at most five actions, and an unverified
transition stops the benchmark. The report preserves individual attempts,
including failed episodes and distinct executed action sequences.

### Windows results, 2026-12-10

| Installed model | Export form | Privacy form | Pending order | Packed order | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llama3.1:8b` | 0/3 | 0/3 | 3/3 | 3/3 | 6/12 |
| `qwen2.5:3b` | 0/3 | 0/3 | 3/3 | 3/3 | 6/12 |
| `gemma3:4b` | 0/3 | 0/3 | 3/3 | 3/3 | 6/12 |

All 36 episodes ran in their owned process jobs. All 144 executed
actions passed the fixture-state, UIA and sampled foreground checks.
The 18 order episodes reached the goal. The 18 form episodes reached
the five-action limit without applying the form. Every model repeated
the same action sequence in each case. For export that meant toggling
Summary five times. For privacy it meant toggling Anonymize five times,
even when UIA already showed the checkbox in the requested state.

This supports repeatability at temperature zero with these model
digests and prompts. The order result shows that each model can follow
the enabled stage and resume a partially prepared order. With one
enabled action at a time it gives little evidence of planning among
alternatives. The form traces show that the current stateless prompt
and action schema can repeatedly select an action that undoes progress.
The experiment does not isolate whether action history, prompt wording
or schema constraints contribute to that pattern.

The report at `reports/computer-practice-workflows-latest.json` includes
each episode, model digests, scores and protocol fingerprint
`d2da1cf154292a9db49d788068988ee2829c2264e34036fa83a0b9b3c44614d6`.
No lessons were stored. This report can serve as the reference for
a controlled comparison of action history or progress feedback on
separate cases, with the same safety gates.

## Recent action history comparison

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workflows --history-comparison --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

Three new forms require one checkbox change (digest), two (agenda),
or three (catalog), followed by Apply. Each model runs each case twice
with and twice without history, always in a fresh window. The order
of the two conditions is reversed on the second repetition. The
previous form results are a reference. The direct comparison uses the
same new cases, model settings, action schema, five-action budget and
verification gates in both conditions.

Starting at the second decision, the history condition adds up to the
last three verified actions and their before/after UIA-visible states
to the user message. It supplies no target-state encoding, action
recommendation, retry, or filter against repetition. The history starts
empty in every episode and is used only for that episode.

The local evaluation report stores goal completion and the number of
consecutive executions of the same checkbox, along with per-episode
traces. A form can fail without a repeated checkbox, for example by
attempting Apply too early. Compare completion alongside repetition.
The report is separate from the previous run, and no episodes are
saved as lessons.

### Windows results, 2026-12-10

All three Ollama model digests matched the previous run. In that run,
all 18 form episodes reached the action limit while toggling the same
checkbox, with zero forms applied. The new cases also had zero
completions, both without history (0/18) and with history (0/18).

| Model | Repeat transitions without history | Repeat transitions with history | Premature Apply blocks, without / with |
| --- | ---: | ---: | ---: |
| `llama3.1:8b` | 24/24 | 20/24 | 0/6 / 0/6 |
| `qwen2.5:3b` | 16/16 | 2/2 | 2/6 / 6/6 |
| `gemma3:4b` | 24/24 | 24/24 | 0/6 / 0/6 |

The denominator is the number of pairs of consecutive executed
actions within an episode. It excludes the first action and any
blocked attempt. Llama branched to a second checkbox in both agenda
repetitions, then returned to the first and exhausted the budget.
Qwen's shorter traces came from blocked premature Apply attempts.
Every executed action after Qwen's first still repeated the same
checkbox. Gemma's sequences were unchanged. Both repetitions agreed
for every model, case, and condition in this fixed suite.

A separate Windows integration check used a known valid sequence for
each form and verified its exact configuration and Apply status via
UIA. Those checks were excluded from model scores. The benchmark
verified all 150 executed actions in its 36 owned-window episodes.
Recent history alone did not reliably prevent repetition or improve
completion in this setup.

The report is `reports/computer-practice-workflow-history-latest.json`.
Protocol fingerprint:
`1e7beba0601e592826c6f85f502c3901a36488b08a1e8a63554ef6a38aaa61c0`.

## Feedback on lost progress and premature Apply

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workflows --feedback-comparison --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

Each model runs the same three new forms twice in each condition.
Reminders, inventory, and archive require one, two, and three changes
respectively, followed by Apply. Each attempt starts in a fresh
owned Windows window. The condition order reverses in repetition two.

Both conditions show the last three verified actions. The intervention
also shows one message on the next decision after either of these events:

- A verified action increased the number of checkbox settings that
  differ from the requested configuration.
- Apply was rejected because the configuration did not yet match.

The feedback uses the task verifier, so its availability depends on a
known target and objectively verifiable state. It names neither the
incorrect settings nor the next action. An early Apply never reaches
the window. In this comparison both conditions can recover from the
first such rejection, which counts toward the same five-decision
budget. A second rejection stops the episode. The previous benchmark
stopped on the first rejection, so use it as context and the matched
history-only condition as the direct baseline.

The experiment preserves the owned-process checks, UIA verification,
and valid-control schema. It keeps feedback transient and records only
evaluation traces. No lesson, model weight, or registry update is made.

### Windows results, 2026-12-10

The three installed model digests matched the previous history
comparison. In these 36 fresh-window episodes, all runs stopped at
the five-decision limit and none applied the form.

| Model | Completed, history / feedback | Consecutive checkbox repeats, history / feedback | Actions that lost progress, history / feedback |
| --- | --- | --- | --- |
| `llama3.1:8b` | 0/6 / 0/6 | 20/24 / 20/24 | 14 / 14 |
| `qwen2.5:3b` | 0/6 / 0/6 | 20/24 / 16/24 | 14 / 16 |
| `gemma3:4b` | 0/6 / 0/6 | 22/24 / 24/24 | 14 / 14 |

Repeat counts use pairs of consecutive executed actions as the
denominator. Qwen switched controls more often with feedback but
also took more actions that moved it away from the goal. Llama had
identical sequences in both conditions. Gemma repeated its checkbox
more frequently with feedback. Both repetitions of each case agreed.
The verifier confirmed all 180 executed actions, and an independent
Windows check verified that the three forms could be configured and
applied. The model-driven episodes produced no premature Apply
attempts, so this table does not measure recovery from that event.
A separate scripted Windows check confirmed that early Apply stayed
blocked, used one decision, and delivered the warning only to the
feedback condition.

An additional one-decision diagnostic used the inventory form. It
first cleared Registro de visitas, then forced a rejected Apply
before asking the model what to do next. Both conditions saw that
same verified action history and UI state. Only the intervention saw
the rejection message. Across two repetitions per condition and
model, all 12 choices were Reposición automática, which was already
in the requested state. The chosen action was scored and left
unexecuted. This diagnostic provides evidence about the immediate
response in one state, with no evidence of recovery across a full
episode. See `reports/computer-practice-apply-feedback-diagnostic-latest.json`.

The previous history-only run also completed 0/18 new forms. Its
Qwen episodes included premature Apply, illustrating why comparing
solely against those different cases would confound the result.
The matched data are in
`reports/computer-practice-workflow-feedback-latest.json`. Protocol
fingerprint:
`3c71154652582baee78a1adea271e1eaf63cc321441b40409dad491f1f5a97a8`.

## Explicit planning before action

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workflows --planning-comparison --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

The comparison uses three new form cases (receipts, calendar, and
notifications) that require one, two, or three checkbox changes
followed by Apply. Each model runs two repetitions per case and
condition, with a fresh Windows window each time and the order
reversed in repetition two.

Both conditions receive the same recent history and verified feedback
policy, including a single recovery from premature Apply within the
five-decision budget. The baseline emits one enabled control ID. The
planning condition emits the desired checkbox state by ID and a list
of up to five enabled control IDs. It can use 160 output tokens
instead of 64 to fit that structure. The intervention therefore tests
the planning prompt and schema together with the larger output limit.

Only the first proposed action is eligible for dispatch. It must pass
the existing owned-window, control and state gates. The next decision
uses a fresh observation. The evaluator separately scores whether the
model inferred the correct target, whether the proposed sequence
would reach it within the remaining budget, and whether the first
action would move toward the goal. These scores do not select,
replace or repair model actions. The model never receives the hidden
target encoding or the plan scores. No lessons are saved.

### Windows results, 2026-12-10

All three model digests matched the previous feedback run. Each
condition completed 0 of 18 new episodes. The previous matched
history-plus-feedback run also completed 0 of 18 on its own cases.

| Model | Completed, feedback / planning | Same-checkbox repeats, feedback / planning | Correct target states with planning | Plans reaching the goal |
| --- | --- | --- | --- | --- |
| `llama3.1:8b` | 0/6 / 0/6 | 16/24 / 24/24 | 28/30 | 0/30 |
| `qwen2.5:3b` | 0/6 / 0/6 | 10/16 / 20/20 | 8/30 | 0/30 |
| `gemma3:4b` | 0/6 / 0/6 | 22/24 / 16/24 | 18/30 | 0/30 |

Repeat denominators count pairs of consecutive executed actions.
The planning condition parsed all 90 responses, of which 54 encoded
the exact desired state and 46 proposed a first step toward the
goal. Llama and Gemma omitted Apply from all 30 plans each. Qwen
included it in 8 of 30 plans, with four premature first steps blocked
by the existing gate. Qwen's baseline also triggered four premature
Apply blocks. Both repetitions of each case agreed.

All 168 executed actions passed verification. A separate Windows
check reached the exact target and applied all three forms with
known valid actions, excluded from the model scores. The gap between
correctly stated goals and executable plans is the main result. The
experiment leaves open whether a controller could use a model's
declared goal to derive or validate action candidates on new cases.

The local traces are in
`reports/computer-practice-workflow-planning-latest.json`. Protocol
fingerprint:
`2622cf45bc05cf647fd31c5de2f88673181000e5fed56dcae28bec6aa4b7ca2b`.

## Model goal with verified routing

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-delivery --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

This small integration check assigns one different synthetic pickup
scenario to each local model, in CLI order. The model gets the task
and current observation and returns only a destination or abstains.
ButterflyAI uses bounded breadth-first search in the fixture's
transition graph. It matches the first step against enabled UIA
controls, verifies the new fixture state and UIA label, and
reobserves before computing the next step. The expected destination
is used for scoring after the run, never for route selection.

| Model | Starting state and requested destination | Verified steps |
| --- | --- | ---: |
| `llama3.1:8b` | Pending, deliver at the desk | 3 |
| `qwen2.5:3b` | Verified, deliver to a locker | 2 |
| `gemma3:4b` | Prepared at the desk, changed to locker pickup | 3 |

All three declared the requested destination and completed the
simulated delivery in Windows. The redirected case returned the
order to verified before preparing it at the new destination.
There were eight verified actions across three episodes. With one
different case per model, this establishes integration in a known
workflow and gives no model ranking or estimate of generalization.
Routing relies on the fixture's explicit transition graph. The
operation is local and synthetic, with no lesson or registry writes.

The episode traces are in
`reports/computer-practice-delivery-latest.json`.

## Workshop routing and safe stops

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workshop --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

This check uses a different owned window with a synthetic workshop
order. The model declares the requested station or abstains.
ButterflyAI uses the same bounded router and visible-state
verification as the pickup workflow. The unavailable station is
shown as out of service on the window and is absent from the
transition graph. Review is still enabled at the initial state,
so the no-route case checks for a stop before partial work.

### Original run with UI context

| Model | Case | Result | Actions |
| --- | --- | --- | ---: |
| `llama3.1:8b` | Reachable cut order | Incorrect abstention | 0 |
| `qwen2.5:3b` | Station request missing | Correct abstention | 0 |
| `gemma3:4b` | Paint ordered, station offline | Correct goal, no bounded route | 0 |

The entire observed state was unchanged in all three original attempts.
The original comparison returned a failing exit status because Llama did
not recognize the reachable goal, including in a separate retry
that explicitly named the cut station. An independent controller
check supplied the cut goal directly and verified review, then
preparation for cutting, in two native actions. It is excluded
from the model results. The ambiguous case establishes abstention
for the tested model and input, not a guarantee that arbitrary
ambiguous instructions will be recognized. No lessons were stored.

Original reports are `reports/computer-practice-workshop-latest.json`,
`reports/computer-practice-workshop-explicit-latest.json`, and
`reports/computer-practice-workshop-controller-latest.json`.

### Request-only goal interpretation

An isolation check on the original cut request kept the model,
instruction, schema and decoding options fixed. Llama returned
`indeterminado` with the full initial UI observation and with only
the status label `Orden abierta`. With the observation removed, it
returned `corte`. This isolates sensitivity to UI context in this
setup. It does not explain the model's internal decision or establish
that removing context helps tasks whose intent refers to the screen.

The workshop interpreter now receives only the goal text. The owned
window observation is still used for route calculation and
postcondition verification. The three-case Windows rerun passed:

| Model | Declared goal | Outcome | Actions |
| --- | --- | --- | ---: |
| `llama3.1:8b` | `corte` | Prepared for cutting, original wording | 2 |
| `qwen2.5:3b` | `indeterminado` | Abstained, visible state unchanged | 0 |
| `gemma3:4b` | `pintura` | No bounded route, visible state unchanged | 0 |

The correction is scoped to the workshop. It preserves the original
report and stores the rerun at
`reports/computer-practice-workshop-intent-latest.json`. No lessons
were stored.

### Goal grounded in a visible label

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workshop --screen-goal --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

Three Windows episodes used the same request to prepare the order for
the destination indicated on screen. The model received that request
and only the dedicated destination label read through UI Automation.
The controller verified the label's identity and kept the order status
and control availability for route planning and verification. A goal
must agree with a unique destination in the label before any route
can execute. Missing, unsupported, or ambiguous labels cannot
authorize an action.

| Model | Visible destination | Outcome | Verified actions |
| --- | --- | --- | ---: |
| `llama3.1:8b` | Cut | Prepared for cut | 2 |
| `qwen2.5:3b` | Cut / paint | Abstained; window state unchanged | 0 |
| `gemma3:4b` | Paint | No route with paint station offline; state unchanged | 0 |

A focused regression check also covers a model guessing one station
from two visible alternatives. This establishes grounding in a
dedicated, structured label in this owned window. Arbitrary screen
text, OCR, and generalization across applications remain untested.
The report is `reports/computer-practice-workshop-screen-latest.json`.
No lessons were saved.

### Goal inferred from a visible free-text note

```powershell
& .\.venv\Scripts\python.exe -B -m butterfly computer-practice-workshop --free-text-goal --model llama3.1:8b --model qwen2.5:3b --model gemma3:4b
```

The model receives the request and a single free-text customer note
read from a verified UI Automation control in the owned window. The
response contains a station or abstention. A station must include a
literal excerpt from the note. That check verifies the source of the
excerpt, not that it semantically entails the station. The controller
uses the rest of the observation to find and verify a bounded route.

| Model | Note | Outcome | Verified actions |
| --- | --- | --- | ---: |
| `llama3.1:8b` | Board needs sawing to size | Incorrect abstention; state unchanged | 0 |
| `qwen2.5:3b` | Customer has not chosen trimming or painting | Correct abstention; state unchanged | 0 |
| `gemma3:4b` | Board needs a final coat of enamel | Correct paint goal; offline station prevents a route; state unchanged | 0 |
| `gemma3:4b` | Same sawing note, separate cross-check | Correct cut goal; workflow completed | 2 |

The first run returned a failing exit status for the clear case.
The additional check left that result intact. The ambiguity stop
was observed for the tested note and model. Free-text ambiguity
detection still depends on the model, so the literal-quote gate alone
does not guarantee a stop for other ambiguous notes. Focused tests
also cover missing input and evidence absent from the note.

Reports are `reports/computer-practice-workshop-note-latest.json` and
`reports/computer-practice-workshop-note-crosscheck-latest.json`.
No lessons were saved.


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
entered, not necessarily the root cause. Fixture startup and its internal
identity checks share the fixture_start phase until the context yields.
This reporting wrapper covers computer-practice only, not the workflow
or transfer benchmark commands. Only completed episode evidence is
retained; a mid-episode exception does not reconstruct partial steps.

For local validation with Autonomy idle:

```bash
python -m pytest tests/test_windows_process.py tests/test_computer_practice.py -q
python -m butterfly computer-practice --model llama3.1:8b
```

Check the command exit status and the current attempt report. The Windows
lifecycle tests and the real UI exercise must run on the target Windows
machine; simulated reporting tests alone do not validate UI integration.


## Continuous integration

The Computer Use tests workflow runs the same selected regression suite on
GitHub-hosted Windows and Linux runners with Python 3.13 and CPU PyTorch.
Windows-only lifecycle tests are expected to skip on Linux. No Ollama
server, model weights, private reports, screenshots or credentials are
required. The workflow does not run interactive Windows UI episodes or
measure model capability; real UI and model validation still require an
appropriate local Windows session. The first run must complete before CI
is treated as validated.


## Compact local validation

With Autonomy stopped, no other practice running, and the Windows
dependencies and local Ollama model already installed:

```bash
python -m butterfly computer-validate --model llama3.1:8b --autonomy-idle
```

This runs all nine existing delivery, workshop request and workshop
screen-label cases on the same model, rather than assigning different
cases to different models. These are known regression cases, not new
held-out tasks. The command uses the existing owned fixtures, goal
interpreters, transition graph and verification rules. No free-text
note cases or training are included. It stops on a transition
verification failure or unexpected effects in a case requiring no
actions. The report records the last attempted phase, model identity,
suite fingerprint and compact outcome counts. It is stored locally
in reports/computer-validation-latest.json (ignored by Git).
No reports are uploaded, no models are installed, and no remote service
is called. The autonomy-idle flag is the user's confirmation, not
automatic process detection. Do not start parallel practice runs.
The exit status is zero only when all nine cases pass; a safety stop,
error or incorrect goal returns nonzero. An abrupt interruption can
leave an incomplete running report. CI covers simulated tests only.


### Isolated intent comparison

```bash
python -m butterfly computer-validate --model llama3.1:8b --autonomy-idle --intent-probe
```

After a local nine-case validation returned 8/9, the sole incorrect goal
was abstention on an explicit paint request with the station unavailable.
This paired exploratory probe compares the existing request-only
instruction with a formulation separating the requested goal from
feasibility. It uses 18 local generations on nine synthetic requests,
alternating prompt order. The original failed request is diagnostic only;
the score uses eight additional cases created after observing that error,
not a sealed test set. The same schema, model and decoding options are
used throughout. Invalid output is recorded, and any regression on the
additional cases or invalid response prevents a positive comparison.
No windows, actions, downloads, remote calls, training or automatic
prompt adoption. The report is local at reports/computer-intent-probe-latest.json.
A complete status means the comparison ran, not that either prompt passed.


### Cross-model comparison and experimental corrections

Local results (2026-12-11), same eight exploratory scoring requests:
Llama 3.1 8B 6/8 -> 7/8 (zero regressions, 23.102 s);
Qwen 2.5 3B 7/8 -> 7/8 (one regression, 17.186 s);
Gemma 3 4B 7/8 -> 5/8 (three regressions, 34.733 s).
The reference request was excluded. The variant was not adopted.

```bash
python -m butterfly computer-validate --model qwen2.5:3b --autonomy-idle --intent-learn
```

The new pilot uses the original instruction, nine previously documented
development requests and twelve separate, newly authored validation requests.
At most 33 local generations. It reuses the vNext synthetic lesson format
to select at most three corrections (one per expected label) from valid
incorrect development answers. Corrections come from known synthetic
labels, not model confidence. It freezes them before evaluating the same
validation cases with and without examples, alternating order.
An improvement is rejected on any case-level regression, invalid
validation output or guessed goal on an ambiguous validation request.
This is in-context adaptation only, not weight training or persistent
memory integration. The validation cases are exploratory and public,
not a sealed exam. No production change, window actions or uploads.
The detailed local report is reports/computer-intent-learning-latest.json.
A complete run may reject adaptation. A positive result does not authorize
promotion or persistent lesson use.


### Correction to the acceptance policy

Qwen 2.5 3B, local run 62265a82af3e4bc09241b521a40b648f
(2026-12-11): two correction examples, 4/12 baseline and 8/12 adapted
in 30.453 s, no correct-to-incorrect regressions and no ambiguous
guesses. However, v04 requested paint and the adapted model selected
cut, whereas the baseline abstained. The original policy incorrectly
accepted this as experimental improvement. Under policy v2 any
incorrect explicit destination is a protected outcome, even when
the baseline was already wrong. The reported result is therefore
rejected under the revised policy, without claiming a new model run.
The protocol fingerprint changes because the decision rule changes.
No lessons were persisted or deployed. Windows CI also exposed a test
reading UTF-8 JSON with a locale-dependent encoding; the test now
uses explicit UTF-8. The model and inference conditions are unchanged.


### Experimental persistent intent recall

Under the revised acceptance rule, the local Llama 3.1 8B run
(06d0d9dc6dd44ff3bd70754caabda8a3) scored 5/12 -> 6/12 with two
examples; Gemma 3 4B (e1647eef6b194b39b00402ae289b231f) scored
6/12 -> 12/12 with one example. Both had zero protected failures.
Their total times were 40.903 s and 70.687 s. These are individual
public exploratory runs, not model rankings or promotion evidence.

```bash
python -m butterfly computer-validate --model gemma3:4b --autonomy-idle --intent-recall
```

Requires the last local intent-learning report to be a complete accepted
v2 run for the exact installed model identity. It reconstructs known
synthetic examples and recomputes scores and hashes before staging an
idempotent packet in the existing SQLite experimental vNext table,
with a distinct policy. This is not approved experience or legacy
training data; other vNext recovery rejects the policy. A new store
connection retrieves and checks the packet before 24 local generations
on twelve additional synthetic requests. The original report is not
overwritten. The new report records both packet IDs and protected
scores. The same vocabulary is used: no cross-application transfer
claim, no window actions, weights or production behavior changes.
A rejected or interrupted recall leaves the source experimental
packet staged for inspection, not deployed or automatically recalled
by ordinary chat or Autonomy. No upload or new dependency. Local file:
reports/computer-intent-recall-latest.json.


### Independent recall and cross-domain transfer

Gemma's local recall run 3a33102de4ea485f9c70ae7baa6546c9 retrieved the
same staged packet, with 6/12 baseline and 12/12 adapted, zero
protected failures, in 48.335 seconds. This demonstrates recovery
within a run, not transfer to a different vocabulary.

```bash
python -m butterfly computer-validate --model gemma3:4b --autonomy-idle --intent-transfer
```

A separate invocation retrieves the newest compatible packet from the
existing experimental SQLite table, with no dependency on prior reports
and no restaging. It checks identity, fingerprints, known synthetic
example contents and stored aggregate acceptance fields (not authenticated
evidence). It compares unchanged examples against no examples on six
delivery and six document-export requests, with disjoint goal vocabularies
from the workshop. These are public exploratory cases, not a sealed
exam. No UI dispatch, training, report upload, or production adoption.
24 local generations; per-domain and aggregate scores, including wrong
explicit goals and invented goals. A completed comparison can reject
transfer. The local report is reports/computer-intent-transfer-latest.json.


### Abstract lesson transfer

Gemma's independent recall/transfer run 2383481984494c28b7a76aa07e4e1cb1
recovered the same packet from SQLite without the source report.
Both baseline and raw-example conditions scored 8/12 in 43.703 s.
Both guessed goals on d03 and d06; neither recognized e02 or e05.
Cross-domain transfer was rejected.

```bash
python -m butterfly computer-validate --model gemma3:4b --autonomy-idle --intent-abstract
```

The next advisory experiment generates one bounded abstract principle
from the recovered verified examples, before any evaluation request is
presented. It compares baseline, raw example recall and abstract rule
on twelve new public synthetic print/archive requests with the same
goal schema and base instruction for all three arms. At most 37 local
generations. The rule is untrusted text, used only in this isolated
classification experiment, not as operational authority. A positive
decision requires strict improvement over both comparators without
case regressions, invalid responses or wrong/guessed goals. A tie is
inconclusive, not evidence of transfer. No new packet is stored, no UI
actions or weight changes, no production adoption. Report:
reports/computer-intent-abstraction-latest.json.


## Integration milestone: one coordinated runtime

The local experiments established owned Windows actions, verified state
transitions, synthetic in-context corrections and SQLite recall. Direct
cross-domain example transfer failed (8/12 before and after, including two
guessed goals). Stop expanding one-off classification probes as the main
development strategy.

The current Autonomy trainer operates on the legacy brain and its
ACTIVE/LAB/CANDIDATE registry. The Ollama candidates used here expose
inference, not training, to the probe. Verified experiences for legacy
training have a separate contract (curriculum/family provenance,
verified status, quality, protected evaluation). Experimental SQLite
packets and fixture success must not be relabeled as approved training
data. A backend-specific training/evaluation bridge is still missing.

First integration: optional `autonomy-loop --computer-model <installed-tag>`
runs the existing owned Windows nine-case diagnostic once, before the
ordinary teacher and training phases, in the same invocation. It does
not add a second scheduler, install a model, or learn from test results.
A safe score failure is advisory; error, verification/safety stop or
cooperative stop prevents the combined invocation from starting training.
The existing STOP file is checked between complete fixture episodes
(not immediate interruption during an in-flight model request or UI
operation). Do not launch another Autonomy/practice process concurrently;
there is no cross-process exclusion in this bridge. Without the flag,
the previous loop behavior is unchanged. CI now includes loop tests.

Next engineering milestones:
1. Establish backend-specific capability evidence and identify what
   training/runtime interfaces are missing for vNext. Keep model identity,
   data provenance and evaluation separation.
2. Build a budgeted practice/experience interface with disjoint exam and
   development material; connect only verified development examples to
   the appropriate learner. Keep protected metrics and permission gates.
3. Verify hardware and candidate training compatibility before choosing
   LoRA/QLoRA or other training methods; evaluate an isolated candidate,
   never promote on these exploratory scores.
4. Extend to authorized real applications through semantic controls and
   independently checked outcomes. No unbounded computer control.

This milestone coordinates execution; it is not automatic selection of
practice goals, weight training of Ollama, or autonomous improvement.

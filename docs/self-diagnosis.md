# Self-diagnosis (first increment)

```bash
python -m butterfly self-diagnose
```

Run when the Autonomy loop is idle (do not run a concurrent training session).
This command reuses Autonomy's existing dry-run, strict baseline, dynamic
diagnostic and lesson selection. It does not train, recover an experiment,
change weights or promote a model. The reused functions may create or refresh
diagnostic caches, curriculum assessments, memory schema and plan reports;
this is not a filesystem-read-only command. Valid existing benchmark caches
are reused according to the existing evaluator's rules. Missing caches require
local inference and can take substantially longer.

The JSON report identifies ACTIVE/LAB/CANDIDATE, the actual evaluated learning
seed (LAB preferred), registered backends, evaluator identity, hard gate gaps,
critical failures, measured neural-only scores versus system scores,
dynamic curriculum results and the next existing planner action. It does not
export model paths, raw benchmark prompts, answers or memory contents.
The ACTIVE model is not independently evaluated if LAB is the seed.
Unmeasured gates are labeled as such, never counted as passed.
A completed diagnostic does not imply that the brain passed all gates.
No safe lesson selected does not mean all skills have been mastered.

Progress from the existing dry-run goes to stderr, and the report is emitted
as JSON on stdout. Exit 1 means missing/inconsistent evidence or a runtime
failure, not simply that some skill scores are below threshold.

```bash
python -m pytest tests/test_self_diagnosis.py -q
python -m pytest -q
python -m butterfly audit-hardcodes
```

The first increment explains and exposes the decision already made by the
learning system. It is not a new evaluator or a new autonomous training loop.
Next: compare ACTIVE, LAB and a future vNext on a common held-out evaluation
and use evidence to decide which capability or architecture to improve.

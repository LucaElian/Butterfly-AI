# vNext learning — bounded in-context pilot

Run with Autonomy idle, using an existing local model:

```bash
python -m butterfly vnext-learn --model llama3.1:8b
```

This is an actual intervention experiment, not fine-tuning. The cycle creates
six synthetic development tasks and nine fresh validation tasks. It detects
development failures using an exact, deterministic check, constructs verified
examples from those failures, freezes them, and compares the unchanged model
on validation tasks with and without examples. Each family is known from the
synthetic generator (an experimental oracle, not semantic routing).
All tasks use generated filenames, no real filesystem or personal data.
A random seed is recorded; pass --seed to reproduce the task set.

At most 33 local generations (24 without recovered examples), no Groq calls. If there are no development
failures the cycle does not invent a lesson. A packet is staged only when
validation correct count improves and no family loses correct answers.
This is a small exploratory acceptance rule, not statistical proof or
production promotion. It saves accepted experimental packets in a separate
table of the existing SQLite memory database; they cannot appear in the
legacy approved_experiences query. Repeated packet IDs are idempotent.
The packet is not automatically injected into ordinary conversations or
used by any weight-training system. No actual model weights, registry
slots, safety policies or chat behavior are changed. The next cycle retrieves up to 32 staged packets for the exact model digest,
rechecks packet hashes and synthetic solutions, excludes overlapping task
entities, and uses at most two examples per family. It compares baseline,
recalled examples, and any new adaptation on the same fresh validation tasks.
When prior examples alone improve results, it reports retained_experimental
without staging another copy. New material must also outperform recovered
material without family-level regression. A retention failure is reported;
old packets are preserved for inspection, not automatically deleted.
The original experiment's packet format remains readable.

The report with raw synthetic evidence is saved locally in
reports/vnext-learning-latest.json. No real model-generated answer becomes a
verified training target merely because the model produced it. The exact
expected answer comes from the task generator. This does not establish
generalization outside the public task templates.

```bash
python -m pytest tests/test_vnext_learning.py -q
```

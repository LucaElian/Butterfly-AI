# Generation diagnostic

Run with Autonomy idle:

```bash
python -m butterfly generation-diagnostic
```

Uses the existing ten dialogue cases and both registered slots, CPU only.
Four fixed profiles: original greedy baseline, two sampling seeds with top_k=20,
and greedy without history. All retain the existing prompt renderer, answer
extractor, token budget and repetition penalty. No training, network requests,
judge API, promotion or runtime default changes. This is an advisory
diagnostic, not a held-out exam or semantic quality score.

For each profile the report counts unique nonblank answers, blanks, exact
duplicate groups across questions, and near-duplicate nonidentical pairs.
It records context token limits and decoded prompt-prefix mismatches to flag
possible extraction issues, not fix them silently. History ablation compares
only cases that actually had history. Unchanged answers suggest insensitivity
to history, not proof of its cause; changed answers may still be wrong.
Sampling diversity alone is not evidence of intelligence. The current
generated dialogue curriculum template is audited for duplicate targets,
but that is not a reconstruction of historical checkpoint training data.

Detailed synthetic questions and outputs are saved locally in
reports/generation-diagnostic-latest.json. The CLI prints summary counts.
The baseline and sampling results should be inspected together before
choosing a new brain backend. Existing evaluator and promotion gates are
unchanged.

```bash
python -m pytest tests/test_generation_diagnostic.py -q
python -m butterfly audit-hardcodes
```

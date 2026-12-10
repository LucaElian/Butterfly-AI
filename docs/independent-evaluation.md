# Independent evaluation — advisory pilot

Run with Autonomy idle:

```bash
python -m butterfly independent-evaluate
```

Uses the existing Ollama teacher connection settings and installed model inventory.
Selects a local GGUF model from a different reported model family and digest
than the configured teacher (the teacher must also be installed). A judge can
be explicitly selected with `--judge-model NAME`. No downloads, remote API
calls, model updates, or model promotions are requested. If no suitable judge
exists, install a separate family in Ollama using its normal model management.
Different reported families/digests are a practical separation check, not
proof of independent training data or unbiased judgment.

The judge must pass nine calibration cases before scoring ACTIVE and LAB
without system assistance, using the existing dialogue prompts. Each answer
receives five 0–4 scores and evidence-based explanations. Reports include
judge and teacher identities, digests, rubric and exam fingerprints, and
per-answer evidence. The model slot/version is not supplied to the judge.
The report is advisory only; no aggregate promotion score is calculated.
The existing evaluator and promotion gates remain unchanged.

The report is saved locally in reports/independent-evaluation-latest.json.
It contains synthetic benchmark questions and generated answers, not user
memory. Only local loopback Ollama is supported. No external cloud provider
is configured. The existing dialogue exam is not a sealed external test;
calibration is a small smoke test, not a validation of judge accuracy.
Next: independently curated held-out cases, human calibration, a second
judge, disagreement analysis, and stronger isolation of exam custody.

```bash
python -m pytest tests/test_independent_evaluation.py -q
python -m butterfly audit-hardcodes
```

The Ollama adapter requests a strict JSON Schema in the generate API's format
field and separately validates each score and explanation. Malformed output
gets one retry; valid low scores are never retried. A calibration protocol
failure or incomplete exam is reported explicitly and cannot count as a
completed evaluation. A saved report may include partial results; consult
its status before interpreting scores.


Protocol revision 2 (following a failed real-world calibration): the rating
dimension is named repetition_control (higher means less unnecessary repetition,
not more repetition). The candidate answer is placed in a separate structured
envelope with exact text, character count and a blank flag. The original
calibration thresholds remain unchanged; five additional cases probe different
content, whitespace-only answers, relevance and instruction following.
These are public development checks, not a sealed validation set. Calibration
failures are not retried for better scores. If the judge credits a blank answer
during the actual exam, the report is incomplete. No scores are silently
corrected or inverted. Revision 2 ratings must not be pooled with revision 1.

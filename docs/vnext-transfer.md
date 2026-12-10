# vNext memory transfer

```bash
python -m butterfly vnext-transfer --model llama3.1:8b
```

Recovers integrity-checked staged examples for the installed model digest.
A local selector sees only the history, current request, and available
examples, not the task group or expected answer. It can abstain. Selection
is frozen before scoring; invalid output is recorded, not silently retried.
Fifteen synthetic cases include six ordered-format problems in new domains
with varied delimiters, six single-value controls and three unrelated
controls. Compare no examples against selected examples. A case-level
regression or retrieval on an unrelated control prevents a positive result.
At most 45 local requests, no Groq, no weight training or runtime changes.
No selected example is installed in chat. Public synthetic templates and
exact matches limit generalization claims. The selector and generator use
the same model, but expected answers are computed externally to it.
Reports are saved locally in reports/vnext-transfer-latest.json.

```bash
python -m pytest tests/test_vnext_transfer.py -q
```

## Independent embedding selector

```bash
ollama pull bge-m3
python -m butterfly vnext-transfer --model llama3.1:8b --embedding-model bge-m3
```

The alternate method embeds current requests and verified example prompts
using a local installed encoder. A separate 15-prompt relevance calibration
sets per-example thresholds before validation prompts are embedded; at least
two positives must exceed every calibration negative. No threshold is changed
using evaluation outcomes. If separation fails, the example is disabled for
that run. A valid empty selection is expected, not an error. At most two
examples are retrieved. Calibration relevance labels are development data,
not a sealed benchmark, and were designed after observing the first transfer
failure; the fresh-seed transfer cases remain exploratory. Prompt-only
retrieval does not yet resolve context-dependent references and topic
similarity is not guaranteed to imply procedural usefulness.

No default runtime changes or weight training. The old selector and its
report are preserved. The alternative writes
reports/vnext-transfer-embedding-latest.json and uses at most 30 local chat
generations plus two bounded embedding batches. It does not download a model
automatically. Use a separate seed to compare with the earlier experiment;
do not infer controlled comparative accuracy across different seeds.

## Verifier-first retry (objective tasks only)

```bash
python -m butterfly vnext-transfer --model llama3.1:8b --embedding-model bge-m3 --verified-retry
```

Preserve any passing initial answer. Only after a failure, compare a normal
retry with a memory-assisted retry (when the calibrated selector supplies
examples), using identical coarse feedback from the independent exact
checker. Distinguish capitalization/trailing period errors from other
content failures and truncation without relaxing the original score.
An unverified answer is never marked accepted. The guarded final count is
a capability of the model plus an objective verifier, not a new measure of
unassisted model intelligence. The verifier uses the synthetic expected
answers, which ordinary conversations do not provide. Selection thresholds
and test templates are unchanged; no answer key is included in the model
prompt. No staging, weight training or production routing changes. At
most 45 chat generations plus two embedding batches when using the encoder.
Output is saved to reports/vnext-verified-retry-latest.json; prior reports
are preserved.

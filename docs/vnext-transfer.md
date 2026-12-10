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

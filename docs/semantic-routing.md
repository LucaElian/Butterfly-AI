# Semantic routing — shadow evaluation

```bash
python -m butterfly semantic-routing --model llama3.1:8b
```

The installed local candidate predicts a closed set of existing route labels.
No predicted route is executed; no tools, memory retrieval, web requests,
action plans, training, promotion or chat-policy changes. The existing
25 held-out routing prompts and ten separately labeled contextual regression
prompts are scored against their expected labels, alongside the legacy and
current native router functions. These are public development cases, not
sealed external evaluation or an end-to-end runtime safety test. Baseline
routers do not receive history, while the semantic predictor does; the
comparison measures practical contextual routing, not equal-input inference.
ASK misses and unnecessary retrieval are separately reported, not hidden by
aggregate accuracy. An invalid model response is recorded as a failed case.
Model digest is checked before and after the run. Reports remain local at
reports/semantic-routing-latest.json. No Groq calls.

A high score does not authorize execution. Any subsequent integration must
retain independent permission, scope, validation and confirmation gates.

```bash
python -m pytest tests/test_semantic_routing.py -q
```

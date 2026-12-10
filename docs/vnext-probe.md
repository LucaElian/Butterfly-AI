# vNext pre-trained reference probe

Run with Autonomy idle, using a model already installed in local Ollama:

```bash
python -m butterfly vnext-probe --model llama3.1:8b
```

Optional independent grading using the same configured Groq model and original
calibration (explicit remote transmission of synthetic prompts and generated
answers; same privacy and billing caveats as independent-evaluation.md):

```bash
python -m butterfly vnext-probe --model llama3.1:8b --judge-with-groq
```

This is a reference experiment, not the production vNext BrainBackend.
No downloads, training, registration, promotion, tools or memory access.
The local chat API uses its native template, a deterministic generation
configuration, and a 160-token response limit. The legacy diagnostic uses
a different template and 90-token budget; this is a practical capability
comparison, not a controlled equal-compute architecture ablation.
The ten existing dialogue questions are not a sealed holdout. Model identity
and local digest are recorded. Answers, diversity, stop reasons and timing
are saved in reports/vnext-probe-latest.json before any optional remote grading.
The optional judge reuses the same rubric, nine calibration cases and
provider-variation reporting, and only evaluates the pretrained reference,
not ACTIVE or LAB again. Separate runs are exploratory rather than a
statistically controlled comparison. No policy thresholds change.

```bash
python -m pytest tests/test_vnext_probe.py -q
```

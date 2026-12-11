# vNext CPU training feasibility

This is a two-optimizer-step LoRA smoke test, not a model-quality
benchmark. It checks whether an isolated small pretrained causal model
can actually be adapted and an adapter saved on CPU. It does not train
Ollama's GGUF artifacts, update the registry, feed Autonomy, deploy the
adapter or prove generalization. It uses one training-only dialogue.

With all Autonomy and practice processes stopped, use a separate
environment under the ignored .venv folder. Windows Git Bash:

```bash
python -m venv .venv/lora &&
.venv/lora/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu &&
.venv/lora/Scripts/python.exe -m pip install -r requirements-vnext-train.txt &&
.venv/lora/Scripts/hf.exe download Qwen/Qwen2.5-0.5B-Instruct --local-dir .venv/lora-model &&
.venv/lora/Scripts/python.exe -m butterfly vnext-train-smoke --model-dir .venv/lora-model --autonomy-idle
```

The first setup downloads a separate CPU PyTorch distribution and the
official Qwen checkpoint from Hugging Face (requires internet and several
GB of disk). No training-time network access is requested by the model
loader. Only local safetensors and the expected architecture are
accepted; remote custom model code is disabled. A minimum of 6 GiB
available RAM is a conservative preflight, not a guarantee against OOM.
The trial uses four or fewer threads, FP32, a 256-token cap, rank four
LoRA on query/value projections, and two steps on one example. It reports
loss, timing, adapter parameter change, and a local adapter hash.
The source checkpoint is not overwritten. The pilot adapter is stored
under ignored training_state/vnext-smoke/<attempt>. No model promotion.
The report is reports/vnext-train-smoke-latest.json. CI exercises only
the optimizer invariants with a tiny model, not the pretrained checkpoint.
A lower loss on this example is not evidence of improved general ability.

The next step after feasibility is a backend-specific learning interface
using verified development experiences and disjoint evaluation material.


## Supervised pilot on generated dialogue

Local smoke attempt 513d284b6da64208bf44346eda0e2063 completed with
7.46 GiB available RAM, 494032768 base parameters and 270336 trainable
parameters. Loss 1.110949 -> 0.901775, two steps in 0.757 and 0.753 s,
6.812 s total. Adapter changed and was saved; no generalization claim.

```bash
.venv/lora/Scripts/python.exe -m butterfly vnext-train-smoke --model-dir .venv/lora-model --autonomy-idle --pilot
```

Reuses the vNext dialogue generator, exact-match evaluator and protected
family metrics. A fresh adapter is trained on 24 development cases from
four generated banks (one step per case); a fifth bank supplies nine
validation cases with disjoint synthetic identifiers. Compare greedy
generation with the adapter disabled before training and enabled afterward,
without retrieved examples or answer hints. Validation is not used for
updates. Accept experimentally only strict improvement with no individual
or family regression. Public templates are not a sealed independent exam;
this is not Computer Use training or proof of general intelligence.
The adapter is retained as an isolated experimental artifact regardless
of score, never promoted; the source model file is hashed before/after.
The report preserves the seed, fingerprints, scores and rows locally.
A Ctrl+C stops the pilot without changing the registered brain. No new
packages or downloads. The original two-step smoke mode remains available.

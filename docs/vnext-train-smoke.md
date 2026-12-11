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

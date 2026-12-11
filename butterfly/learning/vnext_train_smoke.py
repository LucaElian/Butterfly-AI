"""CPU LoRA feasibility test; isolated adapter, no registry or production changes."""
import hashlib
import math
from pathlib import Path
import time
import uuid

from ..config import ROOT, save_json
from .independent_evaluation import fingerprint

# Tiny bounded training-only demonstration, not an evaluation or release dataset.
MESSAGES = [
    {"role": "system", "content": "Respondé únicamente el nombre del archivo solicitado."},
    {"role": "user", "content": "Tengo informe.txt y resumen.txt. Elegí el segundo archivo."},
]
ANSWER = "resumen.txt"
STEPS = 2
MAX_TOKENS = 256


def train_steps(model, batch, *, steps=STEPS):
    import torch

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or not 1 <= steps <= STEPS:
        raise ValueError("Invalid trainable parameter set or step count")
    before = [p.detach().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    model.train()
    losses, times = [], []
    for _ in range(steps):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not math.isfinite(float(loss.detach().item())):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not math.isfinite(float(norm.item())):
            raise RuntimeError("Nonfinite gradient")
        optimizer.step()
        losses.append(float(loss.detach().item()))
        times.append(round(time.monotonic() - start, 3))
    changed = any(not torch.equal(old, new.detach()) for old, new in zip(before, trainable))
    if not changed or any(not torch.isfinite(p).all().item() for p in trainable):
        raise RuntimeError("Adapter did not change or contains nonfinite parameters")
    return {"losses": losses, "step_seconds": times, "adapter_parameters_changed": changed}


def make_batch(tokenizer):
    import torch

    prefix = tokenizer.apply_chat_template(MESSAGES, tokenize=True, add_generation_prompt=True,
                                           return_dict=False)
    full = tokenizer.apply_chat_template([*MESSAGES, {"role": "assistant", "content": ANSWER}],
                                         tokenize=True, add_generation_prompt=False, return_dict=False)
    if (not isinstance(prefix, list) or not isinstance(full, list) or full[:len(prefix)] != prefix
            or not len(prefix) < len(full) <= MAX_TOKENS):
        raise ValueError("Unexpected chat template or token budget")
    return {"input_ids": torch.tensor([full], dtype=torch.long),
            "attention_mask": torch.ones((1, len(full)), dtype=torch.long),
            "labels": torch.tensor([[-100] * len(prefix) + full[len(prefix):]], dtype=torch.long)}


def run(model_dir, *, autonomy_idle=False):
    if not autonomy_idle:
        raise SystemExit("Stop all Autonomy/practice processes before passing --autonomy-idle.")
    path = ROOT / "reports" / "vnext-train-smoke-latest.json"
    attempt = uuid.uuid4().hex
    report = {"schema_version": 1, "attempt_id": attempt, "status": "running",
              "advisory_only": True, "registry_changed": False, "base_weights_changed": False,
              "runtime_changed": False, "device": "cpu", "phase": "preflight",
              "saved_path": path.relative_to(ROOT).as_posix()}
    save_json(path, report)
    started = time.monotonic()
    try:
        import psutil
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model

        model_dir = Path(model_dir).resolve()
        if not model_dir.is_dir():
            raise ValueError("Local checkpoint required")
        available = psutil.virtual_memory().available
        report["available_ram_gib"] = round(available / 2**30, 2)
        if available < 6 * 2**30:
            raise RuntimeError("At least 6 GiB available RAM required for pilot")
        torch.manual_seed(41)
        torch.set_num_threads(min(4, max(1, psutil.cpu_count(logical=True) or 1)))
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        if (config.model_type != "qwen2" or config.hidden_size != 896 or config.num_hidden_layers != 24
                or config.vocab_size != 151936 or config.intermediate_size != 4864
                or config.num_attention_heads != 14 or config.num_key_value_heads != 2):
            raise ValueError("Pilot requires Qwen2.5 0.5B architecture")
        report["phase"] = "load"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                  trust_remote_code=False, use_safetensors=True,
                                                  torch_dtype=torch.float32)
        total = sum(p.numel() for p in base.parameters())
        if not 450_000_000 <= total <= 550_000_000:
            raise ValueError("Unexpected base parameter count")
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4,
                                               lora_alpha=8, lora_dropout=0,
                                               target_modules=["q_proj", "v_proj"], bias="none"))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n for n, _ in trainable):
            raise RuntimeError("Unexpected unfrozen base parameters")
        report.update(base_parameters=total, trainable_parameters=sum(p.numel() for _, p in trainable),
                      training_example_sha256=fingerprint([MESSAGES, ANSWER]), phase="train")
        save_json(path, report)
        report.update(train_steps(model, make_batch(tokenizer)))
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Unexpected frozen parameter gradient")
        report["phase"] = "save_adapter"
        adapter = ROOT / "training_state" / "vnext-smoke" / attempt
        model.save_pretrained(adapter, safe_serialization=True)
        weights = adapter / "adapter_model.safetensors"
        report["adapter_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
        report["adapter_path"] = adapter.relative_to(ROOT).as_posix()
        report["status"] = "complete"
        report["phase"] = "complete"
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__)
    report["seconds"] = round(time.monotonic() - started, 3)
    save_json(path, report)
    return report

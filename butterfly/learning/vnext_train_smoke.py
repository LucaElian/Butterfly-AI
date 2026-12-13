"""CPU LoRA feasibility test; isolated adapter, no registry or production changes."""
import hashlib
import math
import json
import re
import secrets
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
PILOT_BATCHES = 24
PILOT_NEW_TOKENS = 48
MAX_TOKENS = 256


def train_steps(model, batch, *, steps=STEPS):
    if not 1 <= steps <= STEPS:
        raise ValueError("Invalid smoke step count")
    return train_batches(model, [batch] * steps)


def train_batches(model, batches, *, progress=None, learning_rate=1e-4):
    import torch

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or not 1 <= len(batches) <= PILOT_BATCHES:
        raise ValueError("Invalid trainable parameter set or batch count")
    before = [p.detach().clone() for p in trainable]
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1e-4:
        raise ValueError("Invalid study learning rate")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    model.train()
    losses, times = [], []
    for batch in batches:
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
        if progress is not None:
            progress(len(losses), losses[-1])
    changed = any(not torch.equal(old, new.detach()) for old, new in zip(before, trainable))
    if not changed or any(not torch.isfinite(p).all().item() for p in trainable):
        raise RuntimeError("Adapter did not change or contains nonfinite parameters")
    return {"losses": losses, "step_seconds": times, "adapter_parameters_changed": changed}


def make_batch(tokenizer, messages=MESSAGES, answer=ANSWER):
    import torch

    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=False)
    full = tokenizer.apply_chat_template([*messages, {"role": "assistant", "content": answer}],
                                         tokenize=True, add_generation_prompt=False, return_dict=False)
    if (not isinstance(prefix, list) or not isinstance(full, list) or full[:len(prefix)] != prefix
            or not len(prefix) < len(full) <= MAX_TOKENS):
        raise ValueError("Unexpected chat template or token budget")
    return {"input_ids": torch.tensor([full], dtype=torch.long),
            "attention_mask": torch.ones((1, len(full)), dtype=torch.long),
            "labels": torch.tensor([[-100] * len(prefix) + full[len(prefix):]], dtype=torch.long)}


def pilot_cases(seed):
    from .vnext_learning import build_cases, _names

    banks = [build_cases(seed + offset) for offset in range(5)]
    development = [case for bank in banks[:4] for case in bank["development"]]
    validation = banks[4]["validation"]
    if len(development) != PILOT_BATCHES or _names(development) & _names(validation):
        raise ValueError("Training and validation data must be disjoint")
    return development, validation


def case_messages(case):
    from .vnext_learning import SYSTEM

    messages = [{"role": "system", "content": case.get("system", SYSTEM)}]
    for user, assistant in case["history"]:
        messages.extend([{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}])
    messages.append({"role": "user", "content": case["prompt"]})
    return messages


def assess_model(model, tokenizer, cases, *, progress=None):
    import torch
    from .vnext_learning import assess

    model.eval()

    def generate(case, _lessons):
        ids = tokenizer.apply_chat_template(case_messages(case), tokenize=True,
                                             add_generation_prompt=True, return_dict=False)
        if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_TOKENS:
            raise ValueError("Evaluation prompt exceeds token budget")
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    max_new_tokens=12 if case["family"].startswith(("route_", "intent_"))
                                    else PILOT_NEW_TOKENS, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id, use_cache=True)
        generated = output[0, len(ids):].tolist()
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        reason = "stop" if generated and generated[-1] in eos else "length"
        if progress is not None:
            progress()
        return tokenizer.decode(generated, skip_special_tokens=True), reason

    return assess(cases, generate, {})


def pilot_decision(baseline, adapted):
    from .vnext_learning import decide, score

    before = score(baseline)
    after = score(adapted)
    if [(r["case_id"], r["family"], r["expected"]) for r in baseline] != [
            (r["case_id"], r["family"], r["expected"]) for r in adapted]:
        raise ValueError("Unpaired evaluation")
    regressions = [a["case_id"] for b, a in zip(baseline, adapted)
                   if b["correct"] and not a["correct"]]
    return {"baseline": before, "adapted": after, "regressions": regressions,
            "decision": "rejected_case_regression" if regressions else decide(before, after)}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pilot_source(source, root, base_sha256):
    """Reconstruct the original canary and validate local artifact provenance."""
    from .vnext_learning import is_correct

    if (source.get("status") != "complete" or source.get("training_mode") != "bounded_supervised_lora"
            or source.get("base_sha256") != base_sha256
            or source.get("base_weights_changed") is not False
            or source.get("registry_changed") is not False):
        raise ValueError("Incompatible source pilot")
    attempt = source["attempt_id"]
    if not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt):
        raise ValueError("Invalid source attempt ID")
    relative = Path("training_state") / "vnext-pilot" / attempt
    if source["adapter_path"] != relative.as_posix():
        raise ValueError("Unexpected adapter location")
    adapter = (root / relative).resolve()
    if not adapter.is_relative_to((root / "training_state" / "vnext-pilot").resolve()):
        raise ValueError("Adapter path outside experimental artifacts")
    if hash_file(adapter / "adapter_model.safetensors") != source["adapter_sha256"]:
        raise ValueError("Source adapter hash mismatch")
    development, anchor = pilot_cases(source["seed"])
    if (fingerprint(development) != source["training_example_sha256"]
            or fingerprint(anchor) != source["validation_sha256"]):
        raise ValueError("Source exam fingerprint mismatch")
    for rows in (source["baseline_rows"], source["adapted_rows"]):
        if len(rows) != len(anchor):
            raise ValueError("Incomplete source exam")
        for case, row in zip(anchor, rows):
            if ((row["case_id"], row["family"], row["expected"]) !=
                    (case["id"], case["family"], case["expected"])
                    or row["correct"] != (row["done_reason"] == "stop" and is_correct(row["answer"], case))):
                raise ValueError("Inconsistent source exam result")
    scores = pilot_decision(source["baseline_rows"], source["adapted_rows"])
    if scores != source["evaluation"] or scores["decision"] != "accepted_experimental":
        raise ValueError("Source pilot not accepted")
    return adapter, development, anchor


def select_development(cases, rows):
    """Only verified failures plus at most one correct rehearsal per family."""
    if len(cases) != len(rows):
        raise ValueError("Incomplete development diagnosis")
    selected = []
    rehearsal = set()
    failures = 0
    for case, row in zip(cases, rows):
        if (case["id"], case["family"], case["expected"]) != (
                row["case_id"], row["family"], row["expected"]):
            raise ValueError("Unpaired development diagnosis")
        if not row["correct"]:
            selected.append(case)
            failures += 1
        elif case["family"] not in rehearsal:
            rehearsal.add(case["family"])
            selected.append(case)
    return (selected, failures) if failures else ([], 0)


def retention_regressions(before, after):
    if [(r["case_id"], r["family"], r["expected"]) for r in before] != [
            (r["case_id"], r["family"], r["expected"]) for r in after]:
        raise ValueError("Unpaired retention evaluation")
    return [b["case_id"] for b, a in zip(before, after) if b["correct"] and not a["correct"]]


def continuation_cycle(model, tokenizer, source, anchor, old_development, report, path):
    import torch
    from .vnext_learning import _names, score

    def assess_visible(cases, label):
        print(label + ": ", end="", flush=True)
        rows = assess_model(model, tokenizer, cases, progress=lambda: print(".", end="", flush=True))
        print()
        return rows

    report["phase"] = "source_retention"
    anchor_before = assess_visible(anchor, "Retained adapter")
    report["source_retention"] = score(anchor_before)
    if retention_regressions(source["adapted_rows"], anchor_before):
        report["continuation_decision"] = "source_retention_failed"
        return
    excluded = _names(old_development) | _names(anchor)
    report["accepted_cycles"] = 0
    report["cycles"] = []
    for index in range(2):
        seed = secrets.randbits(32)
        development, validation = pilot_cases(seed)
        names = _names(development) | _names(validation)
        if names & excluded:
            raise ValueError("Repeated development or evaluation entities")
        excluded |= names
        # The generator reuses IDs across development banks; qualify them
        # here without changing the original pilot fingerprint.
        development = [{**case, "id": f"cycle-{index}-dev-{i}-{case['id']}"}
                       for i, case in enumerate(development)]
        record = {"cycle": index + 1, "seed": seed,
                  "development_sha256": fingerprint(development),
                  "validation_sha256": fingerprint(validation)}
        report["cycles"].append(record)
        report["phase"] = "diagnosis"
        save_json(path, report)
        diagnosed = assess_visible(development, "Development diagnosis")
        selected, failures = select_development(development, diagnosed)
        record.update(development=score(diagnosed), failures=failures,
                      selected_examples=len(selected), selected_sha256=fingerprint(selected))
        if not failures:
            record["decision"] = "no_development_failures"
            report["continuation_decision"] = record["decision"]
            save_json(path, report)
            break
        # Freeze training material before evaluating the fresh holdout.
        batches = [make_batch(tokenizer, case_messages(case), case["expected"]) for case in selected]
        report["phase"] = "baseline"
        baseline = assess_visible(validation, "Current adapter")
        if all(row["correct"] for row in baseline):
            record.update(decision="no_validation_headroom", baseline=score(baseline))
            report["continuation_decision"] = record["decision"]
            save_json(path, report)
            break
        params = [p for p in model.parameters() if p.requires_grad]
        snapshot = [p.detach().clone() for p in params]
        report["phase"] = "train"
        save_json(path, report)
        record["training"] = train_batches(model, batches, progress=lambda step, loss:
                                           print(f"Training {step}/{len(batches)} loss={loss:.4f}", flush=True)
                                           if step % 6 == 0 or step == len(batches) else None)
        report["phase"] = "evaluation"
        adapted = assess_visible(validation, "Candidate")
        anchor_after = assess_visible(anchor, "Retention canary")
        record["evaluation"] = pilot_decision(baseline, adapted)
        record["retention_regressions"] = retention_regressions(anchor_before, anchor_after)
        if (record["evaluation"]["decision"] != "accepted_experimental"
                or record["retention_regressions"]):
            with torch.no_grad():
                for param, old in zip(params, snapshot):
                    param.copy_(old)
            record["decision"] = "rejected_and_rolled_back"
            report["continuation_decision"] = record["decision"]
            save_json(path, report)
            break
        record["decision"] = "accepted_experimental"
        report["accepted_cycles"] += 1
        report["continuation_decision"] = record["decision"]
        anchor_before = anchor_after
        save_json(path, report)


def run(model_dir, *, autonomy_idle=False, pilot=False, continuation=False, study=False,
        stop_requested=None):
    if not autonomy_idle:
        raise SystemExit("Stop all Autonomy/practice processes before passing --autonomy-idle.")
    path = ROOT / "reports" / ("vnext-study-latest.json" if study
                              else "vnext-train-continuation-latest.json" if continuation
                              else "vnext-train-pilot-latest.json" if pilot
                              else "vnext-train-smoke-latest.json")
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
        from peft import LoraConfig, TaskType, PeftModel, get_peft_model

        report["training_mode"] = ("bounded_broad_study_lora" if study
                                   else "bounded_continual_lora" if continuation
                                   else "bounded_supervised_lora" if pilot else "smoke")
        model_dir = Path(model_dir).resolve()
        if not model_dir.is_dir():
            raise ValueError("Local checkpoint required")
        available = psutil.virtual_memory().available
        report["available_ram_gib"] = round(available / 2**30, 2)
        if available < 6 * 2**30:
            report["stop_reason"] = "insufficient_ram"
            report["required_ram_gib"] = 6
            raise RuntimeError("At least 6 GiB available RAM required for pilot")
        torch.manual_seed(41)
        torch.set_num_threads(min(4, max(1, psutil.cpu_count(logical=True) or 1)))
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        if (config.model_type != "qwen2" or config.hidden_size != 896 or config.num_hidden_layers != 24
                or config.vocab_size != 151936 or config.intermediate_size != 4864
                or config.num_attention_heads != 14 or config.num_key_value_heads != 2):
            raise ValueError("Pilot requires Qwen2.5 0.5B architecture")
        report["base_sha256"] = hash_file(model_dir / "model.safetensors")
        if continuation or study:
            source = json.loads((ROOT / "reports" / "vnext-train-pilot-latest.json").read_text(encoding="utf-8"))
            source_adapter, old_development, anchor = validate_pilot_source(source, ROOT, report["base_sha256"])
            report.update(source_attempt_id=source["attempt_id"],
                          source_adapter_sha256=source["adapter_sha256"],
                          source_adapter_path=source["adapter_path"])
            source_digest = source["adapter_sha256"]
            previous = None
            if study:
                from .vnext_study import accepted_source
                recovered = accepted_source(ROOT, source, anchor)
                if recovered is not None:
                    source_adapter, previous = recovered
                    source_digest = previous["adapter_sha256"]
                    report.update(source_attempt_id=previous["attempt_id"],
                                  source_adapter_sha256=source_digest,
                                  source_adapter_path=previous["adapter_path"])
        if stop_requested is not None and stop_requested():
            raise KeyboardInterrupt()
        report["phase"] = "load"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                  trust_remote_code=False, use_safetensors=True,
                                                  dtype=torch.float32, low_cpu_mem_usage=True)
        total = sum(p.numel() for p in base.parameters())
        if not 450_000_000 <= total <= 550_000_000:
            raise ValueError("Unexpected base parameter count")
        base.config.use_cache = False
        model = (PeftModel.from_pretrained(base, source_adapter, is_trainable=True, local_files_only=True)
                 if continuation or study else get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4,
                                               lora_alpha=8, lora_dropout=0,
                                               target_modules=["q_proj", "v_proj"], bias="none")))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n for n, _ in trainable):
            raise RuntimeError("Unexpected unfrozen base parameters")
        report.update(base_parameters=total, trainable_parameters=sum(p.numel() for _, p in trainable),
                      training_example_sha256=fingerprint([MESSAGES, ANSWER]), phase="train")
        save_json(path, report)
        if study:
            from .vnext_study import cycle
            cycle(model, tokenizer, source, anchor, previous, report, path, stop_requested)
        elif continuation:
            continuation_cycle(model, tokenizer, source, anchor, old_development, report, path)
        elif pilot:
            seed = secrets.randbits(32)
            development, validation = pilot_cases(seed)
            batches = [make_batch(tokenizer, case_messages(case), case["expected"])
                       for case in development]
            report.update(seed=seed, training_examples=len(batches),
                          training_example_sha256=fingerprint(development),
                          validation_sha256=fingerprint(validation),
                          phase="baseline")
            save_json(path, report)
            def progress_eval():
                print(".", end="", flush=True)
            print("Baseline: ", end="", flush=True)
            with model.disable_adapter():
                baseline = assess_model(model, tokenizer, validation, progress=progress_eval)
            print()
            report["baseline_rows"] = baseline
            report["phase"] = "train"
            save_json(path, report)
            def progress_train(step, loss):
                if step % 6 == 0:
                    print(f"Training {step}/{len(batches)} loss={loss:.4f}", flush=True)
            report.update(train_batches(model, batches, progress=progress_train))
            report["phase"] = "evaluation"
            save_json(path, report)
            print("Adapted: ", end="", flush=True)
            adapted = assess_model(model, tokenizer, validation, progress=progress_eval)
            print()
            report["adapted_rows"] = adapted
            report["evaluation"] = pilot_decision(baseline, adapted)
        else:
            report.update(train_steps(model, make_batch(tokenizer)))
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Unexpected frozen parameter gradient")
        report["phase"] = "save_adapter"
        if stop_requested is not None and stop_requested():
            raise KeyboardInterrupt()
        if not (continuation or study) or report.get("accepted_cycles", 0):
            adapter = ROOT / "training_state" / ("vnext-study" if study
                                                 else "vnext-continuation" if continuation
                                                 else "vnext-pilot" if pilot else "vnext-smoke") / attempt
            model.save_pretrained(adapter, safe_serialization=True)
            weights = adapter / "adapter_model.safetensors"
            report["adapter_sha256"] = hash_file(weights)
            report["adapter_path"] = adapter.relative_to(ROOT).as_posix()
        else:
            report["adapter_path"] = None
            report["adapter_sha256"] = None
        if (continuation or study) and hash_file(source_adapter / "adapter_model.safetensors") != source_digest:
            raise RuntimeError("Source adapter changed during experiment")
        if hash_file(model_dir / "model.safetensors") != report["base_sha256"]:
            raise RuntimeError("Base checkpoint changed during experiment")
        report["status"] = "complete"
        report["phase"] = "complete"
    except KeyboardInterrupt:
        report.update(status="stopped", error_type="KeyboardInterrupt")
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__)
    report["seconds"] = round(time.monotonic() - started, 3)
    save_json(path, report)
    if study and report["status"] == "complete" and report.get("accepted_cycles") == 1:
        # Commit the accepted pointer only after artifact and report are complete.
        save_json(ROOT / "reports" / "vnext-study-v2-accepted.json", report)
    return report

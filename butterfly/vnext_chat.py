"""Opt-in native conversation adapter; separate from legacy checkpoint training."""
from __future__ import annotations

import math

from .learning.vnext_probe import LocalChatCandidate

CONTEXT_TOKENS = 4096
SYSTEM = (
    "Tu nombre es Butterfly. Eres un asistente local. Respondé al turno actual en español salvo "
    "que el usuario pida otro idioma. Usá el historial cuando corresponda. "
    "Si falta un referente, pedí una aclaración específica. "
    "No afirmes haber leído archivos, ejecutado acciones o consultado herramientas "
    "si no consta en la conversación. No inventes resultados. Sé claro y conciso. "
    "Si el usuario corrige una respuesta, reconsiderá el contexto y reconocé la incertidumbre; "
    "no presentes su corrección como verificada sin evidencia. No inventes la fecha ni datos actuales."
)


class OllamaChatBackend:
    def __init__(self, candidate: LocalChatCandidate):
        self.candidate = candidate

    @classmethod
    def from_config(cls, model):
        from .learning.teacher import load_teacher_config

        teacher = load_teacher_config()
        return cls(LocalChatCandidate(model, teacher["ollama"]["base_url"]))

    def model_metadata(self):
        return {**self.candidate.identity(), "backend_id": "vnext_native_chat_experimental",
                "supports_training": False, "supports_generation": True,
                "context_limit_requested": CONTEXT_TOKENS, "registry_managed": False,
                "token_counting": "not_available_via_this_adapter"}

    def chat(self, prompt, history, *, max_new_tokens, temperature, top_k,
             repetition_penalty, min_new_tokens):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Chat prompt must be nonblank text")
        if (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024
                or type(top_k) is not int or not 1 <= top_k <= 100
                or not math.isfinite(temperature) or not 0 <= temperature <= 2
                or not math.isfinite(repetition_penalty) or not 1 <= repetition_penalty <= 2
                or min_new_tokens != 1):
            raise ValueError("Unsupported native chat generation settings")
        messages = [{"role": "system", "content": SYSTEM}]
        for user, answer in history[-4:]:
            if not isinstance(user, str) or not isinstance(answer, str):
                raise ValueError("History must contain text pairs")
            messages.extend([{"role": "user", "content": user},
                             {"role": "assistant", "content": answer}])
        messages.append({"role": "user", "content": prompt})
        # Conservative input-size bound, not an exact tokenizer or proof that
        # every chat template fits. Reject rather than silently drop history.
        content_bytes = sum(len(item["content"].encode("utf-8")) for item in messages)
        if content_bytes + max_new_tokens + 512 > CONTEXT_TOKENS:
            raise ValueError("Experimental chat input too long; start a new chat or shorten the prompt")
        self.candidate.assert_unchanged()
        data = self.candidate._request("/api/chat", {
            "model": self.candidate.model,
            "messages": messages, "stream": False, "keep_alive": "2m",
            "options": {"num_ctx": CONTEXT_TOKENS, "num_predict": max_new_tokens,
                        "temperature": temperature, "top_k": top_k,
                        "repeat_penalty": repetition_penalty},
        })
        message = data.get("message")
        if (data.get("model") != self.candidate.model or data.get("done") is not True
                or data.get("done_reason") not in {"stop", "length"}
                or not isinstance(message, dict) or message.get("tool_calls")
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise RuntimeError("Invalid native chat response")
        self.candidate.assert_unchanged()
        return {"answer": message["content"].strip(), "done_reason": data["done_reason"],
                "prompt_tokens": data.get("prompt_eval_count"),
                "output_tokens": data.get("eval_count")}


class LocalLoraChatBackend:
    """Opt-in inference using the locally accepted dialogue pilot adapter.

    The unified runtime still owns routing, tools and confirmations.
    This backend only produces text; it cannot dispatch actions.
    """
    CONTEXT_LIMIT = 1024

    def __init__(self, model, tokenizer, metadata):
        self.model = model
        self.tokenizer = tokenizer
        self.metadata = dict(metadata)

    @classmethod
    def from_pilot(cls, model_dir, *, precision="fp32", use_study=False):
        import json
        import time
        from pathlib import Path

        import psutil
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        from .config import ROOT
        from .learning.vnext_train_smoke import hash_file, validate_pilot_source

        model_dir = Path(model_dir).resolve()
        if precision not in {"fp32", "bf16"}:
            raise ValueError("Unknown CPU inference precision")
        minimum = 4 if precision == "bf16" else 6
        available = psutil.virtual_memory().available
        if available < minimum * 2**30:
            raise RuntimeError(f"At least {minimum} GiB available RAM required for {precision} CPU chat")
        process = psutil.Process()
        before_rss = process.memory_info().rss
        started = time.monotonic()
        source = json.loads((ROOT / "reports" / "vnext-train-pilot-latest.json").read_text(encoding="utf-8"))
        digest = hash_file(model_dir / "model.safetensors")
        adapter, _, anchor = validate_pilot_source(source, ROOT, digest)
        pilot = source
        if use_study:
            from .learning.vnext_study import accepted_source
            recovered = accepted_source(ROOT, source, anchor)
            if recovered is not None:
                adapter, source = recovered
        torch.set_num_threads(min(4, max(1, psutil.cpu_count(logical=True) or 1)))
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                   trust_remote_code=False, use_safetensors=True,
                                                   low_cpu_mem_usage=True,
                                                   dtype=torch.bfloat16 if precision == "bf16" else torch.float32)
        if sum(p.numel() for p in base.parameters()) != source["base_parameters"]:
            raise ValueError("Base parameter count mismatch")
        model = PeftModel.from_pretrained(base, adapter, is_trainable=False,
                                          local_files_only=True)
        model.requires_grad_(False)
        model.eval()
        if hash_file(model_dir / "model.safetensors") != digest or hash_file(
                adapter / "adapter_model.safetensors") != source["adapter_sha256"]:
            raise RuntimeError("Experimental model files changed during load")
        if precision == "bf16":
            from .learning.vnext_train_smoke import assess_model, retention_regressions
            observed = assess_model(model, tokenizer, anchor)
            if retention_regressions(pilot["adapted_rows"], observed):
                raise RuntimeError("BF16 failed pilot retention; use fp32")
        memory = process.memory_info()
        return cls(model, tokenizer, {
            "backend_id": "vnext_lora_chat_experimental", "model_version": "Qwen2.5-0.5B + experimental LoRA",
            "precision": precision, "load_seconds": round(time.monotonic() - started, 3),
            "ram_available_before_mib": round(available / 2**20),
            "rss_before_mib": round(before_rss / 2**20),
            "rss_loaded_mib": round(memory.rss / 2**20),
            "peak_working_set_mib": round(memory.peak_wset / 2**20) if hasattr(memory, "peak_wset") else None,
            "base_sha256": digest, "adapter_sha256": source["adapter_sha256"],
            "source_attempt_id": source["attempt_id"], "supports_training": False,
            "supports_generation": True, "registry_managed": False,
            "context_limit_requested": cls.CONTEXT_LIMIT, "device": "cpu",
        })

    def model_metadata(self):
        return dict(self.metadata)

    def chat(self, prompt, history, *, max_new_tokens, temperature, top_k,
             repetition_penalty, min_new_tokens):
        import copy
        import time
        import torch

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Chat prompt must be nonblank text")
        if (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256
                or type(top_k) is not int or not 1 <= top_k <= 100
                or not math.isfinite(temperature) or not 0 <= temperature <= 2
                or not math.isfinite(repetition_penalty) or not 1 <= repetition_penalty <= 2
                or min_new_tokens != 1):
            raise ValueError("Unsupported experimental CPU chat settings")
        messages = [{"role": "system", "content": SYSTEM}]
        for user, answer in history[-4:]:
            if not isinstance(user, str) or not isinstance(answer, str):
                raise ValueError("History must contain text pairs")
            messages.extend([{"role": "user", "content": user},
                             {"role": "assistant", "content": answer}])
        messages.append({"role": "user", "content": prompt})
        if sum(len(item["content"]) for item in messages) > 8192:
            raise ValueError("Experimental chat input too long; start a new chat")
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
                                                 add_generation_prompt=True, return_dict=False)
        if not isinstance(ids, list) or not ids or len(ids) + max_new_tokens > self.CONTEXT_LIMIT:
            raise ValueError("Experimental chat input exceeds token budget; start a new chat")
        config = copy.deepcopy(self.model.generation_config)
        config.do_sample = temperature > 0
        config.temperature = temperature if temperature > 0 else 1.0
        config.top_k = top_k if temperature > 0 else 50
        config.top_p = 1.0
        config.repetition_penalty = repetition_penalty
        config.max_new_tokens = max_new_tokens
        config.pad_token_id = self.tokenizer.eos_token_id
        inputs = torch.tensor([ids], dtype=torch.long)
        started = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         generation_config=config, use_cache=True)
        generated = output[0, len(ids):].tolist()
        eos = config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError("Experimental model produced an empty answer")
        return {"answer": answer,
                "done_reason": "stop" if generated and generated[-1] in eos else "length",
                "prompt_tokens": len(ids), "output_tokens": len(generated),
                "seconds": round(time.monotonic() - started, 3)}

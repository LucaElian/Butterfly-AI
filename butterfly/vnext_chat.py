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
    "si no consta en la conversación. No inventes resultados. Sé claro y conciso."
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

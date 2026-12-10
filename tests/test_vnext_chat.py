import pytest

from butterfly.vnext_chat import OllamaChatBackend
from butterfly.runtime import ButterflyRuntime


class Candidate:
    model = "test:latest"
    def __init__(self, *, done_reason="stop", tool_calls=None):
        self.calls = []
        self.checks = 0
        self.done_reason = done_reason
        self.tool_calls = tool_calls

    def identity(self):
        return {"model_version": self.model, "digest": "test"}

    def assert_unchanged(self):
        self.checks += 1

    def _request(self, endpoint, body):
        self.calls.append((endpoint, body))
        return {"model": self.model, "done": True, "done_reason": self.done_reason,
                "message": {"content": "Respuesta", "tool_calls": self.tool_calls}}


def generate(backend, prompt="Pregunta", history=None):
    return backend.chat(prompt, history or [], max_new_tokens=160, temperature=0,
                        top_k=1, repetition_penalty=1.18, min_new_tokens=1)


def test_native_chat_uses_roles_and_does_not_offer_tools():
    candidate = Candidate()
    backend = OllamaChatBackend(candidate)
    result = generate(backend, history=[("Antes", "Previo")])
    endpoint, body = candidate.calls[0]
    assert endpoint == "/api/chat"
    assert body["messages"][1:] == [
        {"role": "user", "content": "Antes"},
        {"role": "assistant", "content": "Previo"},
        {"role": "user", "content": "Pregunta"},
    ]
    assert "tools" not in body
    assert result["answer"] == "Respuesta"
    assert candidate.checks == 2
    assert not backend.model_metadata()["supports_training"]


def test_native_chat_rejects_tool_call():
    with pytest.raises(RuntimeError, match="Invalid"):
        generate(OllamaChatBackend(Candidate(tool_calls=[{"function": {"name": "delete"}}])))


def test_native_chat_bounds_input():
    candidate = Candidate()
    with pytest.raises(ValueError, match="too long"):
        generate(OllamaChatBackend(candidate), "a" * 5000)
    assert not candidate.calls


def test_runtime_native_respond_uses_answer_without_legacy_extraction():
    backend = OllamaChatBackend(Candidate(done_reason="length"))
    runtime = ButterflyRuntime(native_chat_backend=backend)
    answer = runtime.neural_respond("Pregunta")
    assert answer.answer == "Respuesta"
    assert answer.route == "neural"
    assert answer.metadata["generation"]["done_reason"] == "length"


def test_runtime_rejects_dual_brain():
    with pytest.raises(ValueError, match="either"):
        ButterflyRuntime(brain_backend=object(), native_chat_backend=OllamaChatBackend(Candidate()))

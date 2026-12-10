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


@pytest.mark.parametrize("prompt", ["hola", "pero nomas te dije hola", "buenas tardes", "gracias por la ayuda"])
def test_native_conversation_does_not_query_knowledge(monkeypatch, prompt):
    def unexpected(*args, **kwargs):
        pytest.fail("ordinary conversation should not instantiate KnowledgeStore")
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", unexpected)
    candidate = Candidate()
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate))
    result = runtime.respond(prompt)
    assert result.route == "neural"
    assert result.answer == "Respuesta"
    assert result.metadata["tool_route"]["route"] == "ANSWER"
    assert candidate.calls[0][1]["messages"][-1]["content"] == prompt


@pytest.mark.parametrize("prompt,mode", [("/memory Ruby", "memory"), ("/search Ruby", "web")])
def test_native_explicit_retrieval_keeps_knowledge_route(monkeypatch, prompt, mode):
    store = object()
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", lambda: store)
    calls = []
    def retrieve(query, *, mode, store):
        calls.append((query, mode, store))
        return {"answer": "Resultado de consulta", "route": mode}
    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", retrieve)
    candidate = Candidate()
    result = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate)).respond(prompt)
    assert result.answer == "Resultado de consulta"
    assert calls == [("Ruby", mode, store)]
    assert not candidate.calls


def test_native_keeps_deterministic_calculation(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("calculation should not invoke knowledge or native model")
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", unexpected)
    candidate = Candidate()
    result = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate)).respond("2 + 2")
    assert "4" in result.answer
    assert not candidate.calls


def test_native_keeps_unsupported_action_guard(monkeypatch):
    candidate = Candidate()
    result = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate)).respond("manda un mail")
    assert result.route != "neural"
    assert not candidate.calls

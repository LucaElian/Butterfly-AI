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


def test_lora_backend_uses_only_text_generation_and_respects_budget():
    import torch
    from types import SimpleNamespace
    from butterfly.vnext_chat import LocalLoraChatBackend

    class Tokenizer:
        eos_token_id = 9
        def apply_chat_template(self, messages, **kwargs):
            assert messages[-1]["role"] == "user"
            return [1, 2]
        def decode(self, tokens, **kwargs):
            assert tokens == [3, 9]
            return "Respuesta"

    class Model:
        generation_config = SimpleNamespace(eos_token_id=9)
        def generate(self, **kwargs):
            assert kwargs["input_ids"].tolist() == [[1, 2]]
            assert kwargs["generation_config"].do_sample is False
            assert not torch.is_grad_enabled()
            return torch.tensor([[1, 2, 3, 9]])

    backend = LocalLoraChatBackend(Model(), Tokenizer(), {"registry_managed": False})
    assert generate(backend)["answer"] == "Respuesta"
    assert generate(backend)["done_reason"] == "stop"
    with pytest.raises(ValueError, match="too long"):
        generate(backend, "x" * 9000)


def test_lora_backend_uses_existing_runtime_guard():
    from butterfly.vnext_chat import LocalLoraChatBackend

    backend = LocalLoraChatBackend(None, None, {"registry_managed": False})
    runtime = ButterflyRuntime(native_chat_backend=backend)
    assert runtime.respond("manda un mail").route != "neural"
    assert "4" in runtime.respond("2 + 2").answer


@pytest.mark.parametrize("prompt", ["en que anio estamos?", "¿En qué año estamos?", "cual es el año actual", "en que mes estamos"])
def test_native_calendar_question_uses_clock(prompt):
    from datetime import datetime
    candidate = Candidate()
    result = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate)).respond(prompt)
    assert result.metadata["tool"] == "system.time"
    assert str(datetime.now().year) in result.answer
    assert not candidate.calls


@pytest.mark.parametrize("prompt", ["quien es el presidente actual de Argentina?", "¿Cuál es el tipo de cambio vigente?"])
def test_native_current_fact_uses_existing_search(monkeypatch, prompt):
    from butterfly.knowledge import TEMPORAL_RE
    candidate = Candidate()
    store = object()
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", lambda: store)
    calls = []
    def retrieve(query, *, mode, store):
        calls.append((query, mode))
        return {"answer": "Consulta sin evidencia suficiente", "route": "web_search", "grounded": False}
    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", retrieve)
    result = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate)).respond(prompt)
    assert result.route == "web_search"
    assert calls == [(prompt, "web")]
    assert TEMPORAL_RE.search(prompt)
    assert not candidate.calls


@pytest.mark.parametrize("prompt", ["no", "si", "ok"])
def test_native_feedback_without_pending_plan_is_conversation(prompt):
    candidate = Candidate()
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate))
    result = runtime.respond(prompt, [("Pregunta", "Respuesta anterior")])
    assert result.route == "neural"
    assert result.metadata["routing_policy"] == "native_feedback_without_pending_action"
    assert candidate.calls[-1][1]["messages"][-1]["content"] == prompt


def test_explicit_confirmation_without_plan_still_blocked():
    candidate = Candidate()
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate))
    result = runtime.respond("confirmar deadbeef", [("Pregunta", "Respuesta anterior")])
    assert result.metadata["status"] == "NO_PENDING_STATE"
    assert not candidate.calls


def test_native_implicit_fact_lookup_offers_verification_without_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("advisory classification must not make a web request")
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", unexpected)
    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", unexpected)
    candidate = Candidate()
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate))
    result = runtime.respond("quien es el presidente de argentina?")
    assert result.metadata["status"] == "VERIFICATION_SUGGESTED"
    assert result.metadata["verification_advice"]["route"] == "SEARCH"
    assert not candidate.calls


def test_verification_advice_does_not_override_offline_or_ordinary_chat():
    from butterfly.tool_router import determine_tool_route, suggest_native_verification

    for prompt in ["hola bebe", "no busques, quien es el presidente de argentina?",
                   "quien es mi jefe", "explicame que es un presidente"]:
        decision = determine_tool_route(prompt, use_learned=False)
        assert suggest_native_verification(prompt, decision) is None


def test_verification_advice_cannot_dispatch_other_learned_routes(monkeypatch):
    from butterfly.tool_decision import ToolDecision, ToolRoute
    from butterfly.tool_router import suggest_native_verification
    monkeypatch.setattr("butterfly.learned_tool_router.learned_tool_decision",
                        lambda _: ToolDecision(ToolRoute.LOCAL, 0.99, "mock", "learned"))
    fallback = ToolDecision(ToolRoute.ANSWER, 0.45, "low_confidence_default_answer", "fallback")
    assert suggest_native_verification("quien es el titular del cargo?", fallback) is None


def test_native_verification_offer_can_be_confirmed_once(monkeypatch):
    calls = []
    monkeypatch.setattr("butterfly.runtime.KnowledgeStore", lambda: object())
    def retrieve(query, *, mode, store):
        calls.append((query, mode))
        return {"answer": "No encontre evidencia suficiente", "route": "web_search", "grounded": False}
    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", retrieve)
    candidate = Candidate()
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(candidate))
    question = "quien es el presidente de argentina?"
    offer = runtime.respond(question)
    assert offer.metadata["status"] == "VERIFICATION_SUGGESTED"
    assert not calls
    result = runtime.respond("verificar", [(question, offer.answer)])
    assert result.metadata["trigger"] == "confirmed_verification"
    assert calls == [(question, "web")]
    assert not candidate.calls
    assert runtime._pending_verification_query is None


def test_native_verification_offer_declined_or_expired(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("No web request is authorized")
    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", unexpected)
    runtime = ButterflyRuntime(native_chat_backend=OllamaChatBackend(Candidate()))
    question = "quien es el presidente de argentina?"
    runtime.respond(question)
    assert runtime.respond("no").metadata["status"] == "VERIFICATION_DECLINED"
    runtime.respond(question)
    assert "4" in runtime.respond("2 + 2").answer
    assert runtime._pending_verification_query is None

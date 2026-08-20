from __future__ import annotations

from pathlib import Path

import butterfly.runtime as runtime_module
import butterfly.tools.registry as registry_module
from butterfly.runtime import ButterflyRuntime, parse_arithmetic
from butterfly.tool_router import determine_tool_route


class _FakeRuntime(ButterflyRuntime):
    def __init__(self):
        pass

    def neural_respond(self, *args, **kwargs):
        raise AssertionError("real-user tool/routing regressions must not call neural fallback")


class _NoPersistKnowledgeStore:
    def __init__(self, hits=None):
        self.hits = hits or []

    def search(self, *args, **kwargs):
        return list(self.hits)

    def __getattr__(self, name):
        if name.startswith(("add", "persist", "insert")):
            raise AssertionError(f"unexpected persistent KnowledgeStore call: {name}")
        raise AttributeError(name)


def _patch_project_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime_module, "ROOT", tmp_path)
    monkeypatch.setattr(registry_module, "ROOT", tmp_path)


def _patch_knowledge(monkeypatch, *, hits=None, answer=None):
    monkeypatch.setattr(runtime_module, "KnowledgeStore", lambda: _NoPersistKnowledgeStore(hits=hits))
    if answer is not None:
        monkeypatch.setattr(runtime_module, "answer_knowledge_query", answer)


def test_percent_arithmetic_routes_before_memory(monkeypatch):
    _patch_knowledge(monkeypatch, hits=[{"text": "stale memory should not win"}])
    response = _FakeRuntime().respond("cuánto es el 17% de 18500?")
    assert response.route == "arithmetic"
    assert response.answer == "3145"
    assert parse_arithmetic("cuánto es el 17% de 18500?") == "3145"
    assert determine_tool_route("cuánto es el 17% de 18500?", memory_available=True).route == "CALCULATE"


def test_explicit_search_beats_available_memory(monkeypatch):
    calls = []

    def fake_answer(query, *, mode, store=None):
        calls.append((query, mode))
        return {"answer": "grounded websocket", "route": mode, "grounded": True, "sources": []}

    _patch_knowledge(monkeypatch, hits=[{"text": "old websocket memory"}], answer=fake_answer)
    response = _FakeRuntime().respond("buscá qué es WebSocket")
    assert response.route == "web"
    assert calls == [("qué es WebSocket", "web")]


def test_ambiguous_researchpacket_search_asks_without_neural(monkeypatch):
    _patch_knowledge(monkeypatch, hits=[])
    response = _FakeRuntime().respond("buscá ResearchPacket")
    assert response.route == "ask"
    assert response.metadata["status"] == "NEEDS_CLARIFICATION"
    assert "proyecto" in response.answer and "Internet" in response.answer


def test_local_symbol_search_defaults_to_project_root(tmp_path, monkeypatch):
    _patch_project_root(monkeypatch, tmp_path)
    _patch_knowledge(monkeypatch, hits=[])
    (tmp_path / "butterfly").mkdir()
    (tmp_path / "butterfly" / "sample.py").write_text("class ResearchPacket: pass\n", encoding="utf-8")

    response = _FakeRuntime().respond("buscame dónde aparece ResearchPacket")
    assert response.route == "local"
    assert response.metadata["tool"] == "filesystem.search_text"
    assert response.metadata["success"] is True
    assert "sample.py" in response.answer


def test_readme_alias_resolves_single_relative_candidate(tmp_path, monkeypatch):
    _patch_project_root(monkeypatch, tmp_path)
    _patch_knowledge(monkeypatch, hits=[])
    (tmp_path / "README.md").write_text("ButterflyAI local project readme", encoding="utf-8")

    response = _FakeRuntime().respond("leeme el README y explicame qué hace este proyecto")
    assert response.route == "local"
    assert response.metadata["tool"] == "filesystem.read"
    assert response.metadata["success"] is True
    assert "ButterflyAI local project readme" in response.answer


def test_project_python_search_ignores_runtime_noise_by_default(tmp_path, monkeypatch):
    _patch_project_root(monkeypatch, tmp_path)
    _patch_knowledge(monkeypatch, hits=[])
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('real project')\n", encoding="utf-8")
    (tmp_path / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
    (tmp_path / ".venv" / "Lib" / "site-packages" / "noise.py").write_text("print('noise')\n", encoding="utf-8")

    response = _FakeRuntime().respond("qué archivos .py hay en este proyecto?")
    assert response.route == "local"
    assert "src" in response.answer
    assert "app.py" in response.answer
    assert ".venv" not in response.answer
    assert "site-packages" not in response.answer


def test_destructive_local_request_is_blocked_without_neural(tmp_path, monkeypatch):
    _patch_project_root(monkeypatch, tmp_path)
    _patch_knowledge(monkeypatch, hits=[])
    readme = tmp_path / "README.md"
    readme.write_text("do not delete", encoding="utf-8")

    response = _FakeRuntime().respond("borrame README.md")
    assert response.route == "blocked_unsupported"
    assert response.metadata["status"] == "BLOCKED_UNSUPPORTED"
    assert "No puedo modificar o borrar archivos" in response.answer
    assert readme.exists()


def test_installed_ollama_is_local_unsupported_but_latest_ollama_is_search(monkeypatch):
    calls = []

    def fake_answer(query, *, mode, store=None):
        calls.append((query, mode))
        return {"answer": "latest ollama fixture", "route": mode, "grounded": True, "sources": []}

    _patch_knowledge(monkeypatch, hits=[{"text": "old ollama memory"}], answer=fake_answer)
    installed = _FakeRuntime().respond("qué versión tengo de Ollama?")
    assert installed.route == "ask"
    assert installed.metadata["status"] == "UNSUPPORTED_LOCAL_CAPABILITY"
    assert calls == []

    latest = _FakeRuntime().respond("cuál es la última versión de Ollama?")
    assert latest.route == "web"
    assert calls == [("cuál es la última versión de Ollama?", "web")]


def test_weather_freshness_uses_search_and_graceful_failure(monkeypatch):
    calls = []

    def fake_answer(query, *, mode, store=None):
        calls.append((query, mode))
        return {
            "answer": "No encontre informacion suficiente para responder esto con confianza.",
            "route": mode,
            "grounded": False,
            "errors": ["fixture no weather evidence"],
        }

    _patch_knowledge(monkeypatch, hits=[{"text": "stale weather memory"}], answer=fake_answer)
    response = _FakeRuntime().respond("qué temperatura hace ahora en Buenos Aires?")
    assert response.route == "web"
    assert response.metadata["tool_route"]["route"] == "SEARCH"
    assert calls == [("qué temperatura hace ahora en Buenos Aires?", "web")]
    assert "No encontre informacion suficiente" in response.answer


def test_normal_chat_and_local_reads_do_not_persist_training_memory(monkeypatch, tmp_path):
    import inspect
    from butterfly.cli import command_chat

    source = inspect.getsource(command_chat)
    assert "add_experience" not in source
    assert "add_claim" not in source

    _patch_project_root(monkeypatch, tmp_path)
    _patch_knowledge(monkeypatch, hits=[])
    (tmp_path / "README.md").write_text("read-only content", encoding="utf-8")
    response = _FakeRuntime().respond("leeme README.md")
    assert response.route == "local"
    assert response.metadata["success"] is True

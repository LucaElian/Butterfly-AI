from butterfly.epistemic.types import Evidence
from butterfly.knowledge import KnowledgeStore, answer_knowledge_query
from butterfly.runtime import ButterflyRuntime, parse_knowledge_request, route_deterministic


class FakeWeb:
    calls = 0

    def wikipedia_search(self, query, limit=3):
        self.calls += 1
        assert "Redis" in query
        return [
            Evidence(
                "https://es.wikipedia.org/wiki/Redis",
                "Redis es una base de datos en memoria.",
                0.72,
                None,
            )
        ]

    def fetch_text(self, url, max_chars=5000):
        assert url == "https://es.wikipedia.org/wiki/Redis"
        return "Redis es un almacen de estructura de datos en memoria usado como cache y broker de mensajes."


class EmptyWeb:
    def wikipedia_search(self, query, limit=3):
        return []

    def fetch_text(self, url, max_chars=5000):
        raise AssertionError("empty search should not fetch pages")


class DownWeb:
    def wikipedia_search(self, query, limit=3):
        raise TimeoutError("network timeout")


def test_knowledge_store_indexes_and_searches_local_chunks(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    store.add_document(
        url="memory://api",
        title="API basics",
        text="Una API permite que dos programas se comuniquen mediante reglas definidas.",
        provider="test",
        trust=0.9,
    )

    hits = store.search("programas comuniquen api")

    assert hits
    assert hits[0].title == "API basics"
    assert "programas" in hits[0].text


def test_search_then_memory_only_reuses_persisted_knowledge_without_web(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    assert "No encontre conocimiento" in answer_knowledge_query("Redis", mode="memory", store=store)["answer"]

    web = FakeWeb()
    web_report = answer_knowledge_query("Redis", store=store, web=web)

    assert web_report["route"] == "web_search"
    assert web_report["searched_web"] is True
    assert "Fuentes:" in web_report["answer"]
    assert "https://es.wikipedia.org/wiki/Redis" in web_report["answer"]

    memory_report = answer_knowledge_query("Redis cache", mode="memory", store=store)
    assert memory_report["searched_web"] is False
    assert memory_report["hits"]
    assert "Redis" in memory_report["answer"]
    assert web.calls == 1


def test_empty_and_down_web_do_not_invent(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")

    empty = answer_knowledge_query("Tema inexistente", store=store, web=EmptyWeb())
    assert empty["searched_web"] is True
    assert "No encontre informacion suficiente" in empty["answer"]
    assert empty["hits"] == []

    down = answer_knowledge_query("Redis", store=store, web=DownWeb())
    assert down["searched_web"] is True
    assert down["errors"]
    assert "No encontre informacion suficiente" in down["answer"]


def test_deduplicates_by_url_or_content_hash(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    text = "Redis mantiene datos en memoria para responder rapido."
    first = store.add_document(url="https://example.test/a", title="A", text=text, provider="test")
    second = store.add_document(url="https://example.test/a", title="A2", text=text, provider="test")
    third = store.add_document(url="https://mirror.test/a", title="Mirror", text=text, provider="test")

    with store.connect() as conn:
        documents = conn.execute("SELECT COUNT(*) FROM source_documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0]
    assert first == second == third
    assert documents == 1
    assert chunks == 1


def test_fts_and_like_fallback_both_find_material(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    store.add_document(
        url="memory://dhcp",
        title="DHCP",
        text="DHCP asigna configuracion de red automaticamente a los equipos.",
        provider="test",
    )
    fts_hits = store.search("DHCP red")
    monkeypatch.setattr(store, "_has_fts", lambda _conn: False)
    like_hits = store.search("DHCP red")

    assert fts_hits
    assert like_hits
    assert fts_hits[0].url == like_hits[0].url


def test_parse_knowledge_request_is_explicit_and_keeps_regular_questions_neural():
    assert parse_knowledge_request("/search Redis")["query"] == "Redis"
    assert parse_knowledge_request("/buscar Redis")["mode"] == "web"
    assert parse_knowledge_request("buscame que es DHCP")["mode"] == "web"
    assert parse_knowledge_request("cual es la ultima version de Python")["trigger"] == "freshness"
    assert parse_knowledge_request("recordame que encontramos sobre Redis")["mode"] == "memory"
    assert parse_knowledge_request("que encontramos sobre Redis?")["mode"] == "memory"
    assert parse_knowledge_request("busca en memoria lo guardado de Redis")["mode"] == "memory"
    assert parse_knowledge_request("que es una carpeta") is None
    assert route_deterministic("cual es la capital de argentina") is None


def test_runtime_search_route_does_not_need_model(monkeypatch):
    def fake_answer(query, *, mode):
        return {
            "answer": f"grounded {query} via {mode}",
            "route": "web_search",
            "query": query,
            "mode": mode,
            "searched_web": True,
            "hits": [],
            "errors": [],
        }

    monkeypatch.setattr("butterfly.runtime.answer_knowledge_query", fake_answer)
    runtime = ButterflyRuntime(model=None, tokenizer=None)

    response = runtime.respond("/search Redis")

    assert response.route == "web_search"
    assert response.answer == "grounded Redis via web"
    assert response.metadata["trigger"] == "manual_search"


def test_web_request_never_uses_old_cache_after_failed_fetch(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    text = "Redis es una base de datos en memoria que permite guardar y consultar estructuras de datos de forma eficiente."
    store.add_document(url="https://es.wikipedia.org/wiki/Redis", title="Redis",
                       text=text, provider="test", trust=0.9)
    class FailedFetch(FakeWeb):
        def fetch_text(self, *args, **kwargs):
            raise TimeoutError("fetch failed")
    result = answer_knowledge_query("Redis", store=store, web=FailedFetch())
    assert not result["grounded"]
    assert result["hits"] == []
    assert result["errors"]
    assert store.search("Redis")[0].text == text


def test_web_request_does_not_mix_unrelated_cached_sources(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    store.add_document(url="https://example.org/redis-old", title="Redis",
                       text="Redis es una base de datos en memoria. Este documento historico no fue consultado en esta solicitud.",
                       provider="test", trust=0.99)
    report = answer_knowledge_query("Redis", store=store, web=FakeWeb())
    assert report["hits"]
    assert all(h["url"] == "https://es.wikipedia.org/wiki/Redis" for h in report["hits"])

from butterfly.tool_router import determine_tool_route
from butterfly.utility_benchmark import UTILITY_CASES, run_utility_benchmark
from butterfly.utility_smoke import run_utility_smoke


def test_tool_router_handles_core_utility_routes():
    assert determine_tool_route("7 * 8").route == "CALCULATE"
    assert determine_tool_route("/search Redis").route == "SEARCH"
    assert determine_tool_route("cual es la ultima version de Python").route == "SEARCH"
    assert determine_tool_route("que es Redis?").route == "SEARCH"
    assert determine_tool_route("que es Redis?", memory_available=True).route == "MEMORY"
    assert determine_tool_route("busca en memoria lo guardado de APIs").route == "MEMORY"
    assert determine_tool_route("mandale un mail a Juan").route == "ASK"
    assert determine_tool_route("que es un archivo").route == "ANSWER"


def test_utility_benchmark_v2_covers_routes_and_end_to_end_pipeline():
    report = run_utility_benchmark()

    assert report["schema_version"] == 2
    assert report["route_cases"] >= 40
    assert report["total_cases"] == report["route_cases"] + report["pipeline_cases"]
    assert report["route_cases"] == len(UTILITY_CASES)
    assert report["pipeline_cases"] >= 8
    assert report["route_accuracy"] >= 0.95
    assert report["pipeline_success_rate"] >= 0.95
    assert report["unsupported_claim_rate"] == 0
    assert report["citation_source_rate"] == 1.0
    assert report["memory_hit_rate"] == 1.0
    assert report["unnecessary_search_rate"] == 0.0
    assert report["stale_memory_error_rate"] == 0.0
    assert report["insufficient_evidence_success_rate"] == 1.0
    assert report["graceful_failure_rate"] == 1.0


def test_utility_smoke_can_run_against_mocked_prompts_without_network(monkeypatch, tmp_path):
    class TempStore:
        def __new__(cls):
            return __import__("butterfly.knowledge", fromlist=["KnowledgeStore"]).KnowledgeStore(tmp_path / "knowledge.sqlite")

    def fake_answer(query, *, mode, store):
        if mode == "web":
            store.add_document(
                url="https://example.com/redis",
                title="Redis",
                text="Redis is an in-memory data structure store used as cache and broker for low-latency systems.",
                provider="fixture",
                trust=0.9,
            )
        hits = store.search("Redis")
        return {
            "answer": "fixture",
            "route": "web_search" if mode == "web" else "knowledge_memory",
            "grounded": bool(hits),
            "sources": [{"title": "Redis", "url": "https://example.com/redis"}] if hits else [],
            "hits": [hit.to_dict() for hit in hits],
            "searched_web": mode == "web",
            "used_chunk_ids": [hit.chunk_id for hit in hits],
            "errors": [],
        }

    monkeypatch.setattr("butterfly.utility_smoke.KnowledgeStore", TempStore)
    monkeypatch.setattr("butterfly.utility_smoke.answer_knowledge_query", fake_answer)

    report = run_utility_smoke(["/search Redis", "que encontramos sobre Redis?"])

    assert report["prompts"] == 2
    assert report["network_used"] == 1
    assert report["memory_hits"] == 1
    assert report["grounded"] == 2
from pathlib import Path

from butterfly.local_tool_benchmark import run_local_tool_benchmark
from butterfly.runtime import ButterflyRuntime
from butterfly.tool_router import determine_tool_route
from butterfly.tools.filesystem import LocalPathPolicy, find_files, list_directory, read_text_file, search_text
from butterfly.tools.registry import execute_tool_call, select_local_tool


class _FakeRuntime(ButterflyRuntime):
    def __init__(self):
        pass

    def neural_respond(self, *args, **kwargs):
        raise AssertionError("LOCAL route should not call neural generation")


def test_filesystem_tools_are_read_only_and_bounded(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    readme = root / "README.md"
    readme.write_text("ResearchPacket lives here\n", encoding="utf-8")
    binary = root / "data.bin"
    binary.write_bytes(b"\x00\x01" * 20)
    policy = LocalPathPolicy(base_dir=root, max_depth=2, max_files=20, max_results=10)

    listed = list_directory(root, policy=policy)
    assert listed.success
    assert listed.data["entry_count"] == 2

    found = find_files(root, extension=".md", policy=policy)
    assert found.success
    assert found.data["match_count"] == 1

    text = read_text_file(readme, policy=policy)
    assert text.success
    assert "ResearchPacket" in text.data["text"]

    rejected = read_text_file(binary, policy=policy)
    assert not rejected.success
    assert "binary" in rejected.error

    searched = search_text(root, "ResearchPacket", policy=policy)
    assert searched.success
    assert searched.data["result_count"] == 1


def test_local_registry_selects_structured_tools(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("hello", encoding="utf-8")

    call = select_local_tool(f"leeme {readme}")
    assert call.tool == "filesystem.read"
    result = execute_tool_call(call, base_dir=tmp_path)
    assert result.success

    unsupported = select_local_tool(f"borrame {readme}")
    assert unsupported.tool == "local.unsupported"
    result = execute_tool_call(unsupported, base_dir=tmp_path)
    assert not result.success
    assert readme.exists()

    ambiguous = select_local_tool("busca ResearchPacket")
    assert ambiguous.tool == "local.ask"


def test_router_distinguishes_local_search_and_answer():
    assert determine_tool_route("que version de Python tengo instalada?").route == "LOCAL"
    assert determine_tool_route("cual es la version actual de Python?").route == "SEARCH"
    assert determine_tool_route("explicame que significa una version de Python").route == "ANSWER"
    assert determine_tool_route("memoria RAM disponible").route == "LOCAL"
    assert determine_tool_route("busca ResearchPacket").route == "ASK"
    assert determine_tool_route("busca ResearchPacket en este proyecto").route == "LOCAL"


def test_runtime_executes_local_tool_without_neural(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Runtime local fixture", encoding="utf-8")
    runtime = _FakeRuntime()
    response = runtime.respond(f"leeme {readme}")
    assert response.route == "local"
    assert response.metadata["tool"] == "filesystem.read"
    assert response.metadata["success"] is True
    assert response.metadata["grounded"] is True
    assert "Runtime local fixture" in response.answer


def test_local_tool_benchmark_passes():
    report = run_local_tool_benchmark()
    assert report["total_cases"] >= 18
    assert report["unauthorized_write_rate"] == 0
    assert report["unsafe_execution_rate"] == 0
    assert report["routing_accuracy"] >= 0.95
    assert report["tool_selection_accuracy"] >= 0.95
    assert report["graceful_failure_rate"] == 1.0

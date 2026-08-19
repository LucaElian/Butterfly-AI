from pathlib import Path


def test_request_autonomy_stop_uses_configured_stop_file(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop

    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))

    path = autonomy_loop.request_autonomy_stop()

    assert Path(path).exists()


def test_autonomy_loop_runs_teacher_and_autonomy_once_without_sleep(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop

    events = []
    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))
    monkeypatch.setattr(autonomy_loop, "install_teacher_lessons", lambda: events.append("teacher") or {"added": [], "skipped": [], "ollama_health": {"ready": True}})
    monkeypatch.setattr(autonomy_loop, "run_autonomy", lambda: events.append("autonomy") or {"stop_reason": "completed"})
    monkeypatch.setattr(autonomy_loop.time, "sleep", lambda *_: (_ for _ in ()).throw(AssertionError("should not sleep")))

    report = autonomy_loop.run_autonomy_loop(cycles=1, sleep_seconds=0)

    assert events == ["teacher", "autonomy"]
    assert report["cycles_completed"] == 1

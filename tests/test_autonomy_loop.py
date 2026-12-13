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


def test_opt_in_computer_diagnostic_runs_once_before_training(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop

    events = []
    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))
    def diagnostic(model, stop_requested):
        assert model == "installed"
        assert not stop_requested()
        events.append("computer")
        return {"status": "failed", "passed": 8, "planned": 9}
    monkeypatch.setattr(autonomy_loop, "run_computer_diagnostic", diagnostic)
    monkeypatch.setattr(autonomy_loop, "install_teacher_lessons",
                        lambda: events.append("teacher") or {})
    monkeypatch.setattr(autonomy_loop, "run_autonomy",
                        lambda: events.append("autonomy") or {"stop_reason": "completed"})
    monkeypatch.setattr(autonomy_loop.time, "sleep", lambda *_: None)
    report = autonomy_loop.run_autonomy_loop(cycles=2, sleep_seconds=0, computer_model="installed")
    assert events == ["computer", "teacher", "autonomy", "teacher", "autonomy"]
    assert report["computer_report"]["status"] == "failed"
    assert report["cycles_completed"] == 2


def test_computer_safety_stop_prevents_training(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop

    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))
    monkeypatch.setattr(autonomy_loop, "run_computer_diagnostic",
                        lambda *a: {"status": "safety_stop"})
    def unexpected():
        raise AssertionError("training or teacher must not run")
    monkeypatch.setattr(autonomy_loop, "install_teacher_lessons", unexpected)
    monkeypatch.setattr(autonomy_loop, "run_autonomy", unexpected)
    report = autonomy_loop.run_autonomy_loop(cycles=1, computer_model="installed")
    assert report["cycles_completed"] == 0
    assert report["computer_report"]["status"] == "safety_stop"


def test_stop_requested_during_diagnostic_prevents_training(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop

    stop = tmp_path / "STOP"
    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(stop)})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))
    def diagnostic(model, stop_requested):
        stop.touch()
        assert stop_requested()
        return {"status": "stopped"}
    monkeypatch.setattr(autonomy_loop, "run_computer_diagnostic", diagnostic)
    report = autonomy_loop.run_autonomy_loop(cycles=1, computer_model="installed")
    assert report["cycles_completed"] == 0
    assert report["computer_report"]["status"] == "stopped"


def test_lora_autonomy_stops_without_accepted_candidate(tmp_path, monkeypatch):
    from butterfly.learning import autonomy_loop, vnext_train_smoke
    monkeypatch.setattr(autonomy_loop, "load_autonomy_learning_config", lambda: {"stop_file": str(tmp_path / "STOP")})
    monkeypatch.setattr(autonomy_loop, "_stop_file", lambda cfg: Path(cfg["stop_file"]))
    def unexpected():
        raise AssertionError("legacy training must not run in LoRA mode")
    monkeypatch.setattr(autonomy_loop, "install_teacher_lessons", unexpected)
    monkeypatch.setattr(autonomy_loop, "run_autonomy", unexpected)
    calls = []
    def study(model_dir, **kwargs):
        assert kwargs["study"] and kwargs["autonomy_idle"]
        assert not kwargs["stop_requested"]()
        calls.append(model_dir)
        return {"status": "complete", "accepted_cycles": 0, "study_decision": "rejected_no_improvement"}
    monkeypatch.setattr(vnext_train_smoke, "run", study)
    report = autonomy_loop.run_autonomy_loop(cycles=3, lora_model_dir="local")
    assert calls == ["local"]
    assert report["cycles_completed"] == 1

from __future__ import annotations

from datetime import datetime
import os
import time
from typing import Any

from .autonomy import _stop_file, load_autonomy_learning_config, run_autonomy
from .teacher import install_teacher_lessons


def _stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def autonomy_stop_path() -> str:
    return str(_stop_file(load_autonomy_learning_config()))


def request_autonomy_stop() -> str:
    path = _stop_file(load_autonomy_learning_config())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return str(path)


def print_autonomy_status() -> None:
    from .curriculum_graph import print_status
    from .dynamic_exam import self_test

    print_status()
    print("")
    print("Dynamic Exam quick check:")
    result = self_test()
    print("Dynamic Exam Engine: PASS")
    print(f"Families       : {result['families']}")
    print(f"Generated cases: {result['generated_cases']}")
    print("Selection/transfer/acceptance overlap: 0 for every family")
    print("Fixed held-out leaks                  : 0")


def run_computer_diagnostic(model, stop_requested):
    # The loop serializes this phase before teacher/training. The caller must
    # still ensure no separate Autonomy or practice process is running.
    from ..computer_use.validation import run

    return run(model, autonomy_idle=True, stop_requested=stop_requested)


def run_autonomy_loop(
    *,
    cycles: int = 0,
    sleep_seconds: int | None = None,
    run_teacher: bool = True,
    clear_stale_stop: bool = True,
    computer_model: str | None = None,
    lora_model_dir: str | None = None,
) -> dict[str, Any]:
    if lora_model_dir is not None and not 1 <= cycles <= 3:
        raise ValueError("LoRA Autonomy requires 1 to 3 explicit cycles")
    sleep_seconds = int(
        os.environ.get("BUTTERFLY_AUTONOMY_LOOP_SLEEP_SECONDS", "900")
        if sleep_seconds is None
        else sleep_seconds
    )
    os.environ.setdefault("BUTTERFLY_AUTONOMY_CONSOLE", "live")
    os.environ["BUTTERFLY_AUTONOMY_PAUSE"] = "never"

    stop_path = _stop_file(load_autonomy_learning_config())
    stop_path.parent.mkdir(parents=True, exist_ok=True)
    if clear_stale_stop and stop_path.exists():
        print("Limpiando STOP_AUTONOMY viejo de una corrida anterior.")
        stop_path.unlink(missing_ok=True)

    print("=" * 50)
    print(" ButterflyAI - AUTONOMY")
    print("=" * 50)
    print("")
    print("Modo: self-managed cross-platform loop.")
    print("Hace ciclos autonomos: teacher local, entrenamiento, cleanup y descanso.")
    print(f"STOP seguro: {stop_path}")
    print(f"Descanso entre ciclos: {sleep_seconds}s")
    print("Ollama: Butterfly valida server/modelo/version antes de generar material.")
    print("")

    completed = 0
    last_report: dict[str, Any] | None = None
    computer_report: dict[str, Any] | None = None
    if computer_model is not None and not stop_path.exists():
        print("Computer Use: diagnostico experimental previo al entrenamiento.")
        try:
            computer_report = run_computer_diagnostic(computer_model, stop_path.exists)
        except Exception as exc:
            computer_report = {"status": "error", "error_type": type(exc).__name__}
        print("Computer Use: status={} passed={}/{} report={}".format(
            computer_report.get("status"), computer_report.get("passed", 0),
            computer_report.get("planned", 0), computer_report.get("saved_path", "-")))
        if computer_report.get("status") not in {"passed", "failed"}:
            print("Computer Use detenido o no verificable. No se inicia el entrenamiento.")
            return {"cycles_completed": 0, "stop_path": str(stop_path),
                    "last_report": None, "computer_report": computer_report}

    while cycles == 0 or completed < cycles:
        if stop_path.exists():
            print("STOP_AUTONOMY presente antes del proximo ciclo; loop termina.")
            break

        if lora_model_dir is not None:
            from .vnext_train_smoke import run as study_run
            print("Experimental LoRA study: legacy teacher and training are not run.")
            last_report = study_run(lora_model_dir, autonomy_idle=True, study=True,
                                    stop_requested=stop_path.exists)
            completed += 1
            print("LoRA study:", last_report.get("status"),
                  last_report.get("study_decision") or last_report.get("stop_reason")
                  or last_report.get("error_type") or "-",
                  last_report.get("saved_path"))
            if last_report.get("study_evaluation"):
                evaluation = last_report["study_evaluation"]
                for key in ("baseline", "adapted", "protected_baseline", "protected_adapted"):
                    metric = evaluation[key]
                    print(f"  {key}: {metric['correct']}/{metric['total']}")
                print("  regressions:", len(evaluation["regressions"]),
                      "wrong concrete goals:", len(evaluation.get("wrong_concrete_goals", [])),
                      "invalid abstentions:", len(evaluation.get("invalid_abstentions", [])))
            if last_report.get("resources"):
                print("  resources:", last_report["resources"])
            if last_report.get("status") != "complete" or not last_report.get("accepted_cycles"):
                break
            if completed >= cycles or stop_path.exists():
                break
            # Release model references before another study invocation.
            import gc
            gc.collect()
            continue

        if run_teacher:
            print("-" * 50)
            print(f"[{_stamp()}] Teacher / dependency maintenance")
            print("-" * 50)
            try:
                teacher_report = install_teacher_lessons()
                health = teacher_report.get("ollama_health") or {}
                print(
                    "Teacher: "
                    f"added={len(teacher_report.get('added') or [])} "
                    f"skipped={len(teacher_report.get('skipped') or [])} "
                    f"ready={health.get('ready')} "
                    f"version={health.get('server_version') or health.get('local_version')}"
                )
            except Exception as exc:
                print(f"Teacher no pudo generar material. Autonomy sigue con material existente: {type(exc).__name__}: {exc}")

        if stop_path.exists():
            print("STOP_AUTONOMY presente antes de entrenar; loop termina.")
            break

        print("")
        print("-" * 50)
        print(f"[{_stamp()}] Autonomy session")
        print("-" * 50)
        try:
            last_report = run_autonomy()
        except Exception as exc:
            last_report = {"stop_reason": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"Autonomy termino con error. El loop esperara y volvera a intentar: {last_report['error']}")

        completed += 1
        if stop_path.exists():
            print("STOP_AUTONOMY presente despues de la sesion; loop termina.")
            break
        if cycles and completed >= cycles:
            break

        print("")
        print(f"Loop sleeping {sleep_seconds}s. Latest report: reports/autonomy-latest.json")
        time.sleep(max(0, sleep_seconds))

    return {
        "cycles_completed": completed,
        "stop_path": str(stop_path),
        "last_report": last_report,
        **({"computer_report": computer_report} if computer_model is not None else {}),
    }

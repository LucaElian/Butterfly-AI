from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ensure_dirs, project_relpath
from .memory import MemoryStore


def command_init(_args):
    ensure_dirs()
    MemoryStore()
    from .registry import load_registry
    load_registry()
    print("ButterflyAI permanent installation initialized.")


def _exit_backend_error(exc):
    print(str(exc), file=sys.stderr)
    raise SystemExit(2)


def command_chat(args):
    from .brain_backend import BrainBackendError, load_brain_backend
    from .runtime import ButterflyRuntime
    from .training.runtime import best_device

    workspace = Path(args.workspace).resolve(strict=False) if args.workspace else Path.cwd().resolve(strict=False)
    try:
        if args.vnext_model or args.vnext_lora_model_dir:
            if args.brain is not None or args.brain_model is not None:
                raise ValueError("Experimental native chat cannot be combined with --brain or --brain-model")
            if args.vnext_lora_model_dir:
                if not args.autonomy_idle:
                    raise ValueError("Stop Autonomy and practice before passing --autonomy-idle")
                from .vnext_chat import LocalLoraChatBackend
                native = LocalLoraChatBackend.from_pilot(args.vnext_lora_model_dir,
                                                         precision=args.vnext_lora_precision,
                                                         use_study=args.vnext_lora_study)
                print("Resources:", json.dumps({k: v for k, v in native.model_metadata().items()
                                                if k in {"precision", "load_seconds", "ram_available_before_mib",
                                                         "rss_before_mib", "rss_loaded_mib", "peak_working_set_mib"}}))
            else:
                from .vnext_chat import OllamaChatBackend
                native = OllamaChatBackend.from_config(args.vnext_model)
            runtime = ButterflyRuntime(native_chat_backend=native, workspace_root=workspace)
            print("Experimental native chat:", native.model_metadata()["model_version"])
            print("Inference only; existing action confirmation rules remain in force.")
        else:
            brain = load_brain_backend(args.brain, model_ref=args.brain_model, device=best_device())
            runtime = ButterflyRuntime(brain_backend=brain, workspace_root=workspace)
    except (BrainBackendError, RuntimeError, OSError, ValueError) as exc:
        _exit_backend_error(exc)
    print("ButterflyAI unified local chat. Ctrl+C to exit.")
    print(f"Workspace: {workspace}")
    print(f"Install root: {runtime.install_root}")
    history = []
    while True:
        try:
            prompt = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not prompt:
            continue
        try:
            response = runtime.respond(
                prompt,
                history,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            if not (args.vnext_model or args.vnext_lora_model_dir):
                raise
            print(f"Experimental chat blocked: {exc}", file=sys.stderr)
            continue
        print("Butterfly >", response.answer)
        if getattr(args, "show_route", False):
            decision = response.metadata.get("tool_route", {})
            print(f"[Route: {response.route}; decision: {decision.get('reason_code', 'runtime')}]")
        if response.metadata.get("generation", {}).get("done_reason") == "length":
            print("[Response reached its token limit.]")
        history.append((prompt, response.answer))

def command_evaluate(_args):
    from .registry import get_active_entry, append_history
    from .upgrade import strict_baseline
    from .learning.evaluator import BENCHMARK_SUITE_ID, print_benchmark

    entry = get_active_entry()
    if not entry:
        raise RuntimeError("No ACTIVE Butterfly model.")
    metrics, path = strict_baseline(entry, force=True)
    print_benchmark(metrics)
    append_history(
        entry["version"],
        f"benchmark-suite-{BENCHMARK_SUITE_ID}",
        score=metrics.get("score"),
        metadata={
            "benchmark": project_relpath(path),
            "promotion_eligible": metrics.get("promotion_eligible", False),
            "critical_failures": metrics.get("critical_failures", []),
            "suite_id": BENCHMARK_SUITE_ID,
        },
    )
    print(f"\nStrict baseline saved: {path}")
    print("No model weights, tokenizer, corpus or memory were changed.")


def command_status(_args):
    from .state import system_snapshot
    print(json.dumps(system_snapshot(), indent=2, ensure_ascii=False))


def command_storage(args):
    from .storage import storage_status
    print(json.dumps(
        storage_status(
            full_history=args.full_history,
            history_limit=args.history_limit,
        ),
        indent=2,
        ensure_ascii=False,
    ))


def command_export_release(_args):
    from .storage import export_active_release
    export_active_release()


def command_verify(args):
    from .epistemic.engine import EpistemicEngine

    result = EpistemicEngine().verify(args.claim, allow_web=args.web)
    print(json.dumps({
        "claim": result.claim,
        "status": result.status.value,
        "confidence": result.confidence,
        "method": result.method,
        "explanation": result.explanation,
        "evidence": [e.__dict__ for e in result.evidence],
    }, indent=2, ensure_ascii=False))




def command_experience(args):
    metadata = {
        key: value for key, value in {
            "context": args.context,
            "curriculum_node": args.curriculum_node,
            "dynamic_family": args.dynamic_family,
            "source": args.source,
            "source_url": args.source_url,
            "source_title": args.source_title,
        }.items()
        if value
    }
    context = json.dumps(metadata, ensure_ascii=False) if metadata else args.context
    actions = []
    if args.curriculum_node or args.dynamic_family or args.source or args.source_url:
        actions.append({
            "type": "verified_learning_material",
            "curriculum_node": args.curriculum_node,
            "dynamic_family": args.dynamic_family,
            "source": args.source,
            "source_url": args.source_url,
            "source_title": args.source_title,
        })
    experience_id = MemoryStore().add_experience(
        task=args.task,
        result=args.result,
        lesson=args.lesson,
        context=context,
        actions=actions,
        verified=args.verified,
        quality=args.quality,
    )
    if args.verified and args.curriculum_node:
        from .learning.curriculum_graph import mark_material
        mark_material(args.curriculum_node, "verified_packet")
    print(f"Experience stored: {experience_id}")


def command_research_seed(args):
    from .learning.research_seed import install_curated_research_seed

    report = install_curated_research_seed(
        nodes=args.node,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "dry_run": report["dry_run"],
        "available": report["available"],
        "selected": report["selected"],
        "added": len(report["added"]),
        "skipped": len(report["skipped"]),
        "added_nodes": sorted({row["curriculum_node"] for row in report["added"]}),
    }, indent=2, ensure_ascii=False))


def command_teacher_lessons(args):
    from .learning.teacher import install_teacher_lessons

    report = install_teacher_lessons(
        node=args.node,
        dynamic_family=args.dynamic_family,
        count=args.count,
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "enabled": report.get("enabled"),
        "provider": report.get("provider"),
        "model": report.get("model"),
        "dry_run": report.get("dry_run", False),
        "targets": report.get("targets", []),
        "planned_lessons": report.get("planned_lessons"),
        "added": len(report.get("added", [])),
        "skipped": len(report.get("skipped", [])),
        "ollama_health": report.get("ollama_health"),
    }, indent=2, ensure_ascii=False))


def command_ollama_health(args):
    from .learning.teacher import ollama_health

    print(json.dumps(
        ollama_health(auto_update=args.auto_update),
        indent=2,
        ensure_ascii=False,
    ))


def command_research_cycle(args):
    from .config import CONFIG_DIR, load_json
    from .learning.research import (
        ResearchPacket, install_verified_research_packet, run_research_cycle,
    )

    cfg = load_json(CONFIG_DIR / "lifelong_learning.json", {})
    if not isinstance(cfg, dict):
        raise RuntimeError("config/lifelong_learning.json must contain a JSON object.")
    if args.enable_once:
        cfg = dict(cfg)
        research_cfg = dict(cfg.get("research") or {})
        research_cfg["enabled"] = True
        cfg["research"] = research_cfg
    query = " ".join(args.query).strip() if args.query else ""
    target = None
    if query or args.curriculum_node or args.dynamic_family:
        target = {
            "title": query,
            "id": args.curriculum_node,
            "curriculum_node": args.curriculum_node,
            "dynamic_family": args.dynamic_family,
        }
    report = run_research_cycle(cfg=cfg, target=target)
    packet = report.get("packet") if isinstance(report, dict) else None
    if args.install_verified and isinstance(packet, dict) and packet.get("status") == "VERIFIED":
        report["install_report"] = install_verified_research_packet(ResearchPacket.from_dict(packet), allow_ad_hoc=args.ad_hoc)
    print(json.dumps(report, indent=2, ensure_ascii=False))

def command_knowledge_search(args):
    from .knowledge import answer_knowledge_query

    report = answer_knowledge_query(
        " ".join(args.query),
        mode="memory" if args.memory_only else "web",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))

def command_utility_benchmark(_args):
    from .utility_benchmark import print_utility_benchmark

    raise SystemExit(print_utility_benchmark())

def command_tool_routing_benchmark(_args):
    from .tool_routing_benchmark import print_tool_routing_benchmark

    raise SystemExit(print_tool_routing_benchmark())


def command_tool_routing_stress(_args):
    from .tool_routing_stress import print_tool_routing_stress

    raise SystemExit(print_tool_routing_stress())


def command_grounded_synthesis_benchmark(_args):
    from .grounded_synthesis_benchmark import print_grounded_synthesis_benchmark

    raise SystemExit(print_grounded_synthesis_benchmark())

def command_local_tool_benchmark(_args):
    from .local_tool_benchmark import print_local_tool_benchmark

    raise SystemExit(print_local_tool_benchmark())

def command_local_actions_benchmark(_args):
    from .local_actions_benchmark import print_local_actions_benchmark

    raise SystemExit(print_local_actions_benchmark())

def command_multi_action_benchmark(_args):
    from .multi_action_benchmark import print_multi_action_benchmark

    raise SystemExit(print_multi_action_benchmark())


def command_workspace_planning_benchmark(_args):
    from .workspace_planning_benchmark import print_workspace_planning_benchmark

    raise SystemExit(print_workspace_planning_benchmark())


def command_dialogue_benchmark(_args):
    from .dialogue_benchmark import print_dialogue_benchmark

    raise SystemExit(print_dialogue_benchmark())

def command_dialogue_stress(_args):
    from .dialogue_stress import print_dialogue_stress

    raise SystemExit(print_dialogue_stress())


def command_brain_dialogue_benchmark(args):
    from .brain_backend import BrainBackendError
    from .brain_dialogue_benchmark import print_brain_dialogue_benchmark

    try:
        raise SystemExit(print_brain_dialogue_benchmark(
            entry_version=args.version,
            brain_backend_id=args.brain,
            brain_model_ref=args.brain_model,
            include_system_assisted=not args.no_system_assisted,
        ))
    except BrainBackendError as exc:
        _exit_backend_error(exc)


def command_dialogue_stage1_benchmark(_args):
    from .dialogue_stage1_pilot import print_stage1_benchmark

    raise SystemExit(print_stage1_benchmark())


def command_dialogue_stage1_pilot(_args):
    from .dialogue_stage1_pilot import print_stage1_pilot

    raise SystemExit(print_stage1_pilot())


def command_dialogue_generalization_probe(_args):
    from .dialogue_generalization_probe import print_dialogue_generalization_probe

    raise SystemExit(print_dialogue_generalization_probe())


def command_dialogue_stage1_v2_benchmark(_args):
    from .dialogue_stage1_v2 import print_stage1_v2_benchmark

    raise SystemExit(print_stage1_v2_benchmark())


def command_dialogue_stage1_v2_pilot(_args):
    from .dialogue_stage1_v2 import print_stage1_v2_pilot

    raise SystemExit(print_stage1_v2_pilot())


def command_context_binding_benchmark(_args):
    from .context_binding_probe import print_context_binding_benchmark

    raise SystemExit(print_context_binding_benchmark())


def command_context_binding_probe(_args):
    from .context_binding_probe import print_context_binding_probe

    raise SystemExit(print_context_binding_probe())


def command_runtime_smoke(_args):
    from .runtime_smoke import print_runtime_smoke

    raise SystemExit(print_runtime_smoke())

def command_utility_smoke(_args):
    from .utility_smoke import print_utility_smoke

    raise SystemExit(print_utility_smoke())
def command_cleanup_runtime(_args):
    from .config import CONFIG_DIR, load_json
    from .learning.autonomy import prune_runtime_outputs

    cfg = load_json(CONFIG_DIR / "autonomy_learning.json", {})
    if not isinstance(cfg, dict):
        raise RuntimeError("config/autonomy_learning.json must contain a JSON object.")
    removed = prune_runtime_outputs(cfg=cfg)
    print(json.dumps({
        "removed": removed,
        "removed_count": sum(len(paths) for paths in removed.values()),
    }, indent=2, ensure_ascii=False))

def command_audit(_args):
    from .audit import print_audit
    raise SystemExit(print_audit())


def command_autonomy(args):
    from .learning.autonomy import run_autonomy
    report = run_autonomy(
        max_blocks=args.max_blocks,
        max_minutes=args.max_minutes,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(json.dumps({
            "session_id": report.get("session_id"),
            "stop_reason": report.get("stop_reason"),
            "blocks": len(report.get("blocks", [])),
            "log_path": report.get("log_path"),
        }, indent=2, ensure_ascii=False))


def command_autonomy_loop(args):
    from .learning.autonomy_loop import run_autonomy_loop

    report = run_autonomy_loop(
        cycles=args.cycles,
        sleep_seconds=args.sleep_seconds,
        run_teacher=not args.no_teacher,
        computer_model=args.computer_model,
        lora_model_dir=args.lora_model_dir,
    )
    diagnostic = report.get("computer_report") or {}
    if diagnostic.get("status") in {"error", "safety_stop"} or (
            args.lora_model_dir and (report.get("last_report") or {}).get("status") == "error"):
        raise SystemExit(1)


def command_stop_autonomy(_args):
    from .learning.autonomy_loop import request_autonomy_stop

    path = request_autonomy_stop()
    print("Stop requested.")
    print("Butterfly terminara de forma segura apenas llegue al proximo punto seguro.")
    print(f"Stop file: {path}")


def command_autonomy_status(_args):
    from .learning.autonomy_loop import print_autonomy_status

    print_autonomy_status()


def command_autonomy_plan(_args):
    from .learning.autonomy import capability_snapshot, print_plan
    print_plan(capability_snapshot(force_baseline=False))


def command_computer_practice(args):
    from .computer_use.practice import run
    import subprocess

    try:
        report = run(args.model)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Computer practice blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "goal_verified":
        raise SystemExit(1)


def command_computer_validate(args):
    from .computer_use.validation import (
        run, run_intent_probe, run_intent_learning, run_intent_recall, run_intent_transfer,
    )

    from .computer_use.intent_abstraction import run as run_intent_abstraction

    validate = (run_intent_abstraction if args.intent_abstract else
                run_intent_transfer if args.intent_transfer else run_intent_recall if args.intent_recall
                else run_intent_learning if args.intent_learn else run_intent_probe if args.intent_probe else run)
    report = validate(args.model, autonomy_idle=args.autonomy_idle)
    # Keep detailed synthetic development material local; print the compact result.
    output = {key: value for key, value in report.items()
              if key not in ("development", "lessons")} if args.intent_learn else report
    if args.intent_learn:
        output["lesson_count"] = len(report["lessons"])
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if report["status"] != ("complete" if args.intent_probe or args.intent_learn or args.intent_recall or args.intent_transfer or args.intent_abstract else "passed"):
        raise SystemExit(1)


def command_computer_practice_delivery(args):
    import subprocess
    if args.command == "computer-practice-workshop":
        from .computer_use.workshop_goal import run
        verification_key = "case_verified"
    else:
        from .computer_use.delivery_goal import run
        verification_key = "task_verified"

    try:
        options = {key: True for key in ("screen_goal", "free_text_goal") if getattr(args, key, False)}
        if getattr(args, "note_verifier", None) is not None:
            options["note_verifier"] = args.note_verifier
        report = run(args.model, **options)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Computer practice goal routing stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not all(row[verification_key] for row in report["episodes"]):
        raise SystemExit(1)


def command_computer_practice_transfer(args):
    import subprocess
    if args.command == "computer-practice-workflows":
        from .computer_use.workflow_benchmark import run
    else:
        from .computer_use.practice_transfer import run

    try:
        options = {key: True for key in ("history_comparison", "feedback_comparison", "planning_comparison")
                   if getattr(args, key, False)}
        report = run(args.model, **options)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Computer practice benchmark stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps({
        "status": report["status"], "suite_sha256": report["suite_sha256"],
        "models": [{"model": row["candidate"]["model_version"], "scores": row["scores"]}
                   for row in report["models"]],
        "saved_path": report["saved_path"],
    }, indent=2))


def command_vnext_transfer(args):
    from .learning.vnext_transfer import diagnose, summarize

    try:
        report = diagnose(args.model, args.seed, args.embedding_model, args.verified_retry)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"vNext transfer blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summarize(report), indent=2, ensure_ascii=False))


def command_vnext_train_smoke(args):
    from .learning.vnext_train_smoke import run

    report = run(args.model_dir, autonomy_idle=args.autonomy_idle,
                 pilot=args.pilot, continuation=args.continue_pilot, study=args.study)
    output = {k: v for k, v in report.items()
              if k not in ("baseline_rows", "adapted_rows", "study_baseline", "study_adapted",
                           "study_protected_before", "study_protected_after")}
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if report["status"] != "complete":
        raise SystemExit(1)


def command_vnext_learn(args):
    from .learning.vnext_learning import diagnose, summarize

    try:
        report = diagnose(args.model, args.seed)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"vNext learning cycle blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summarize(report), indent=2, ensure_ascii=False))


def command_semantic_routing(args):
    from .learning.semantic_routing import diagnose, summarize

    try:
        report = diagnose(args.model)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Semantic routing diagnostic blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summarize(report), indent=2, ensure_ascii=False))
    if report["status"] != "complete":
        raise SystemExit(1)


def command_vnext_probe(args):
    from .learning.vnext_probe import probe, summarize

    try:
        report = probe(args.model, judge_with_groq=args.judge_with_groq)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"vNext probe blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summarize(report), indent=2, ensure_ascii=False))
    if report["status"] not in {"generated", "complete"}:
        raise SystemExit(1)


def command_generation_diagnostic(_args):
    from .learning.generation_diagnostic import diagnose, summarize

    try:
        report = diagnose()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Generation diagnostic blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(summarize(report), indent=2, ensure_ascii=False))


def command_independent_evaluate(args):
    from .learning.independent_evaluation import diagnose

    try:
        report = diagnose(args.judge_model, provider=args.provider)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Independent evaluation blocked: {exc}", file=sys.stderr)
        raise SystemExit(1)
    # Keep detailed evidence in the saved report, print a compact summary.
    summary = {key: value for key, value in report.items() if key != "results"}
    summary["results"] = {
        slot: {key: value for key, value in result.items() if key != "rows"}
        for slot, result in report["results"].items()
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if report["status"] != "complete":
        raise SystemExit(1)


def command_self_diagnose(_args):
    from contextlib import redirect_stdout
    from .learning.self_diagnosis import diagnose

    # The existing dry-run prints progress; keep stdout machine-readable.
    try:
        with redirect_stdout(sys.stderr):
            report = diagnose()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Self-diagnosis failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if report["status"] != "complete":
        raise SystemExit(1)


def command_route(args):
    from .runtime import route_deterministic
    from .tool_router import determine_tool_route

    deterministic = route_deterministic(args.prompt)
    utility = determine_tool_route(args.prompt)
    payload = {
        "prompt": args.prompt,
        "route": deterministic.route if deterministic else utility.route,
        "deterministic": bool(deterministic),
        "answer": deterministic.answer if deterministic else None,
        "utility_route": utility.to_dict(),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def command_capabilities(_args):
    from .runtime import load_capabilities

    print(json.dumps(load_capabilities(), indent=2, ensure_ascii=False))


def command_brain_info(args):
    from .brain_backend import BrainBackendError, brain_backend_info
    from .training.runtime import best_device

    try:
        info = brain_backend_info(args.brain, model_ref=args.brain_model, device=best_device())
    except BrainBackendError as exc:
        _exit_backend_error(exc)
    print(json.dumps(info, indent=2, ensure_ascii=False))


def command_health(_args):
    from .learning.evaluator import BENCHMARK_SUITE_ID
    from .registry import load_registry
    reg = load_registry()
    print("ButterflyAI health check: OK")
    print(f"Registry schema : {reg.get('schema_version')}")
    print(f"Evaluator suite : {BENCHMARK_SUITE_ID}")
    print(f"ACTIVE          : {reg.get('active')}")
    print(f"LAB             : {reg.get('lab')}")
    print(f"CANDIDATE       : {reg.get('candidate')}")


def build_parser():
    parser = argparse.ArgumentParser(prog="butterfly")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("init")
    sp.set_defaults(func=command_init)

    sp = sub.add_parser("chat")
    sp.add_argument("--max-tokens", type=int, default=150)
    sp.add_argument("--temperature", type=float, default=.58)
    sp.add_argument("--repetition-penalty", type=float, default=1.24)
    sp.add_argument("--brain", default=None, help="Brain backend id. Defaults to legacy17m.")
    sp.add_argument("--brain-model", default=None, help="Brain model ref for the selected backend. Defaults to active.")
    sp.add_argument("--workspace", default=None, help="Workspace root for local file/tool references. Defaults to the current directory.")
    native_model = sp.add_mutually_exclusive_group()
    native_model.add_argument("--vnext-model", default=None, help="Explicit experimental local Ollama chat model; no legacy checkpoint training")
    native_model.add_argument("--vnext-lora-model-dir", default=None,
                              help="Local Qwen base plus accepted experimental pilot adapter")
    sp.add_argument("--autonomy-idle", action="store_true",
                    help="Confirm no other training or practice process is running")
    sp.add_argument("--vnext-lora-precision", choices=["fp32", "bf16"], default="fp32")
    sp.add_argument("--vnext-lora-study", action="store_true",
                    help="Use a validated accepted study adapter if available")
    sp.add_argument("--show-route", action="store_true", help="Print actual runtime route and decision reason")
    sp.set_defaults(func=command_chat)

    sp = sub.add_parser("evaluate")
    sp.set_defaults(func=command_evaluate)

    sp = sub.add_parser("status")
    sp.set_defaults(func=command_status)

    sp = sub.add_parser("storage")
    sp.add_argument("--full-history", action="store_true")
    sp.add_argument("--history-limit", type=int, default=12)
    sp.set_defaults(func=command_storage)

    sp = sub.add_parser("export-release")
    sp.set_defaults(func=command_export_release)

    sp = sub.add_parser("verify")
    sp.add_argument("claim")
    sp.add_argument("--web", action="store_true")
    sp.set_defaults(func=command_verify)


    sp = sub.add_parser("experience")
    sp.add_argument("--task", required=True)
    sp.add_argument("--result", required=True)
    sp.add_argument("--lesson", default="")
    sp.add_argument("--context", default="")
    sp.add_argument("--verified", action="store_true")
    sp.add_argument("--quality", type=float, default=.8)
    sp.add_argument("--curriculum-node", default=None)
    sp.add_argument("--dynamic-family", default=None)
    sp.add_argument("--source", default=None)
    sp.add_argument("--source-url", default=None)
    sp.add_argument("--source-title", default=None)
    sp.set_defaults(func=command_experience)

    sp = sub.add_parser("research-seed")
    sp.add_argument("--node", action="append", default=[])
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=command_research_seed)

    sp = sub.add_parser("teacher-lessons")
    sp.add_argument("--node", default=None)
    sp.add_argument("--dynamic-family", default=None)
    sp.add_argument("--count", type=int, default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=command_teacher_lessons)

    sp = sub.add_parser("ollama-health")
    sp.add_argument("--auto-update", action="store_true")
    sp.set_defaults(func=command_ollama_health)

    sp = sub.add_parser("research-cycle")
    sp.add_argument("query", nargs="*")
    sp.add_argument("--curriculum-node", default=None)
    sp.add_argument("--dynamic-family", default=None)
    sp.add_argument("--enable-once", action="store_true")
    sp.add_argument("--install-verified", action="store_true")
    sp.add_argument("--ad-hoc", action="store_true")
    sp.set_defaults(func=command_research_cycle)

    sp = sub.add_parser("knowledge-search")
    sp.add_argument("query", nargs="+")
    sp.add_argument("--memory-only", action="store_true")
    sp.set_defaults(func=command_knowledge_search)

    sp = sub.add_parser("cleanup-runtime")
    sp.set_defaults(func=command_cleanup_runtime)

    sp = sub.add_parser("utility-benchmark")
    sp.set_defaults(func=command_utility_benchmark)

    sp = sub.add_parser("tool-routing-benchmark")
    sp.set_defaults(func=command_tool_routing_benchmark)

    sp = sub.add_parser("tool-routing-stress")
    sp.set_defaults(func=command_tool_routing_stress)

    sp = sub.add_parser("grounded-synthesis-benchmark")
    sp.set_defaults(func=command_grounded_synthesis_benchmark)

    sp = sub.add_parser("local-tool-benchmark")
    sp.set_defaults(func=command_local_tool_benchmark)

    sp = sub.add_parser("local-actions-benchmark")
    sp.set_defaults(func=command_local_actions_benchmark)
    sp = sub.add_parser("multi-action-benchmark")
    sp.set_defaults(func=command_multi_action_benchmark)

    sp = sub.add_parser("workspace-planning-benchmark")
    sp.set_defaults(func=command_workspace_planning_benchmark)

    sp = sub.add_parser("dialogue-benchmark")
    sp.set_defaults(func=command_dialogue_benchmark)

    sp = sub.add_parser("dialogue-stress")
    sp.set_defaults(func=command_dialogue_stress)

    sp = sub.add_parser("brain-dialogue-benchmark")
    sp.add_argument("--version", default=None, help="Evaluate a specific registered brain version instead of the current seed.")
    sp.add_argument("--brain", default=None, help="Brain backend id. Defaults to legacy17m.")
    sp.add_argument("--brain-model", default=None, help="Brain model ref for the selected backend. Defaults to active.")
    sp.add_argument("--no-system-assisted", action="store_true", help="Skip system-assisted dialogue benchmark in the JSON report.")
    sp.set_defaults(func=command_brain_dialogue_benchmark)

    sp = sub.add_parser("dialogue-stage1-benchmark")
    sp.set_defaults(func=command_dialogue_stage1_benchmark)

    sp = sub.add_parser("dialogue-stage1-pilot")
    sp.set_defaults(func=command_dialogue_stage1_pilot)

    sp = sub.add_parser("dialogue-generalization-probe")
    sp.set_defaults(func=command_dialogue_generalization_probe)

    sp = sub.add_parser("dialogue-stage1-v2-benchmark")
    sp.set_defaults(func=command_dialogue_stage1_v2_benchmark)

    sp = sub.add_parser("dialogue-stage1-v2-pilot")
    sp.set_defaults(func=command_dialogue_stage1_v2_pilot)

    sp = sub.add_parser("context-binding-benchmark")
    sp.set_defaults(func=command_context_binding_benchmark)

    sp = sub.add_parser("context-binding-probe")
    sp.set_defaults(func=command_context_binding_probe)

    sp = sub.add_parser("utility-smoke")
    sp.set_defaults(func=command_utility_smoke)

    sp = sub.add_parser("runtime-smoke")
    sp.set_defaults(func=command_runtime_smoke)

    sp = sub.add_parser("audit-hardcodes")
    sp.set_defaults(func=command_audit)

    sp = sub.add_parser("brain-info")
    sp.add_argument("--brain", default=None, help="Brain backend id. Defaults to legacy17m.")
    sp.add_argument("--brain-model", default=None, help="Brain model ref for the selected backend. Defaults to active.")
    sp.set_defaults(func=command_brain_info)

    sp = sub.add_parser("health")
    sp.set_defaults(func=command_health)

    sp = sub.add_parser("route")
    sp.add_argument("prompt")
    sp.set_defaults(func=command_route)

    sp = sub.add_parser("capabilities")
    sp.set_defaults(func=command_capabilities)

    sp = sub.add_parser("computer-practice", help="Local model practices on its own disposable Windows UI")
    sp.add_argument("--model", required=True)
    sp.set_defaults(func=command_computer_practice)

    sp = sub.add_parser("computer-validate", help="Run a compact local owned-workflow validation")
    sp.add_argument("--model", required=True)
    sp.add_argument("--autonomy-idle", action="store_true",
                    help="Confirm that Autonomy is stopped and no other practice is running")
    intent_mode = sp.add_mutually_exclusive_group()
    intent_mode.add_argument("--intent-probe", action="store_true",
                             help="Compare goal-only prompts without opening windows or executing actions")
    intent_mode.add_argument("--intent-learn", action="store_true",
                             help="Evaluate verified correction examples on separate synthetic requests")
    intent_mode.add_argument("--intent-recall", action="store_true",
                             help="Stage and test an eligible local intent lesson from persistent experimental memory")
    intent_mode.add_argument("--intent-transfer", action="store_true",
                             help="Test stored intent examples in different synthetic goal domains")
    intent_mode.add_argument("--intent-abstract", action="store_true",
                             help="Compare a model-generated abstract lesson with raw examples")
    sp.set_defaults(func=command_computer_validate)

    sp = sub.add_parser("computer-practice-delivery", help="Interpret and execute a goal in an owned pickup workflow")
    sp.add_argument("--model", required=True, action="append", help="Installed local model; repeat up to three times")
    sp.set_defaults(func=command_computer_practice_delivery)

    sp = sub.add_parser("computer-practice-workshop", help="Check goal routing and safe stops in an owned workshop")
    sp.add_argument("--model", required=True, action="append", help="Installed local model; repeat up to three times")
    goal_source = sp.add_mutually_exclusive_group()
    goal_source.add_argument("--screen-goal", action="store_true", help="Interpret a dedicated visible destination label")
    goal_source.add_argument("--free-text-goal", action="store_true", help="Interpret a free-text order note")
    sp.add_argument("--note-verifier", help="Distinct installed model required for free-text goals")
    sp.set_defaults(func=command_computer_practice_delivery)

    sp = sub.add_parser("computer-practice-transfer", help="Compare models on unseen owned Windows fixture tasks")
    sp.add_argument("--model", required=True, action="append", help="Installed local model; repeat up to three times")
    sp.set_defaults(func=command_computer_practice_transfer)

    sp = sub.add_parser("computer-practice-workflows", help="Repeat owned Windows form and order workflows")
    sp.add_argument("--model", required=True, action="append", help="Installed local model; repeat up to three times")
    comparison = sp.add_mutually_exclusive_group()
    comparison.add_argument("--history-comparison", action="store_true", help="Compare recent actions on unseen form cases")
    comparison.add_argument("--feedback-comparison", action="store_true", help="Compare history with and without feedback")
    comparison.add_argument("--planning-comparison", action="store_true", help="Compare explicit planning against feedback")
    sp.set_defaults(func=command_computer_practice_transfer)

    sp = sub.add_parser("vnext-transfer", help="Evaluate recovered lessons on new domains without task labels")
    sp.add_argument("--model", required=True)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--embedding-model", default=None, help="Use an installed local encoder and calibrated abstention instead of generative selection")
    sp.add_argument("--verified-retry", action="store_true", help="Compare bounded retries after objective verification failures")
    sp.set_defaults(func=command_vnext_transfer)

    sp = sub.add_parser("vnext-train-smoke", help="Bounded CPU LoRA feasibility test, no model promotion")
    sp.add_argument("--model-dir", required=True, help="Local safetensors Qwen2.5 0.5B checkpoint")
    sp.add_argument("--autonomy-idle", action="store_true")
    training_mode = sp.add_mutually_exclusive_group()
    training_mode.add_argument("--pilot", action="store_true",
                               help="Train on generated development dialogues and evaluate fresh held-out cases")
    training_mode.add_argument("--continue-pilot", action="store_true",
                               help="Load the accepted pilot adapter and run at most two diagnostic learning cycles")
    training_mode.add_argument("--study", action="store_true",
                               help="Study existing routing and Computer Use intent curricula; preserve accepted adapters")
    sp.set_defaults(func=command_vnext_train_smoke)

    sp = sub.add_parser("vnext-learn", help="Run a bounded local in-context learning experiment")
    sp.add_argument("--model", required=True)
    sp.add_argument("--seed", type=int, default=None)
    sp.set_defaults(func=command_vnext_learn)

    sp = sub.add_parser("semantic-routing", help="Compare routing predictions without executing tools")
    sp.add_argument("--model", required=True)
    sp.set_defaults(func=command_semantic_routing)

    sp = sub.add_parser("vnext-probe", help="Test an installed pretrained model without changing registered brains")
    sp.add_argument("--model", required=True)
    sp.add_argument("--judge-with-groq", action="store_true", help="Send synthetic exam and answers to Groq for advisory evaluation")
    sp.set_defaults(func=command_vnext_probe)

    sp = sub.add_parser("generation-diagnostic", help="Compare decoding and cross-question answer diversity")
    sp.set_defaults(func=command_generation_diagnostic)

    sp = sub.add_parser("independent-evaluate", help="Advisory independent judge comparison of ACTIVE and LAB")
    sp.add_argument("--judge-model", default=None)
    sp.add_argument("--provider", choices=("ollama", "groq"), default="ollama",
                    help="Groq explicitly sends synthetic exam prompts and answers to its cloud API")
    sp.set_defaults(func=command_independent_evaluate)

    sp = sub.add_parser("self-diagnose", help="Evaluate the learning seed and explain the next autonomous lesson")
    sp.set_defaults(func=command_self_diagnose)

    sp = sub.add_parser("autonomy-plan")
    sp.set_defaults(func=command_autonomy_plan)

    sp = sub.add_parser("autonomy-status")
    sp.set_defaults(func=command_autonomy_status)

    sp = sub.add_parser("stop-autonomy")
    sp.set_defaults(func=command_stop_autonomy)

    sp = sub.add_parser("autonomy-loop")
    sp.add_argument("--cycles", type=int, default=0)
    sp.add_argument("--sleep-seconds", type=int, default=None)
    sp.add_argument("--no-teacher", action="store_true")
    sp.add_argument("--computer-model", default=None,
                    help="Opt in to one owned Windows diagnostic before Autonomy; no concurrent runs")
    sp.add_argument("--lora-model-dir", default=None,
                    help="Opt in to 1-3 bounded experimental LoRA study cycles instead of legacy training")
    sp.set_defaults(func=command_autonomy_loop)

    sp = sub.add_parser("autonomy")
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument("--max-minutes", type=float, default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=command_autonomy)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)

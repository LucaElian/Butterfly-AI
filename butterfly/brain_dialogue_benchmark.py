from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

from .config import BENCHMARKS_DIR, project_relpath, save_json
from .dialogue_curriculum import DIALOGUE_CURRICULUM_NODES, dialogue_overlap_audit, render_dialogue_model_prompt


Generator = Callable[[str, list[tuple[str, str]]], str]


@dataclass(frozen=True)
class BrainDialogueCase:
    case_id: str
    skill: str
    curriculum_node: str
    history: tuple[tuple[str, str], ...]
    current_user_turn: str
    expected_behavior: str
    required_groups: tuple[tuple[str, ...], ...]
    forbidden: tuple[str, ...] = ()
    context_terms: tuple[str, ...] = ()
    must_clarify: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_brain_dialogue_cases() -> list[BrainDialogueCase]:
    return [
        BrainDialogueCase(
            "bd_follow_up_append",
            "follow_up",
            "conversation.follow_up",
            (("Estoy practicando listas en Python.", "Una lista guarda varios valores en orden."),),
            "y como agrego otro dato?",
            "Use the previous Python list topic and answer the follow-up.",
            (("lista", "listas", "append", "agregar"), ("python", "append", "agrega")),
            context_terms=("lista", "listas", "python"),
        ),
        BrainDialogueCase(
            "bd_topic_branch",
            "topic_continuity",
            "conversation.topic_continuity",
            (("Hablemos de ramas en Git.", "Una rama separa una linea de trabajo."),),
            "cuando conviene crear una nueva?",
            "Resolve 'una nueva' as a Git branch.",
            (("rama", "branch", "git"), ("cambio", "feature", "trabajo", "probar")),
            context_terms=("rama", "branch", "git"),
        ),
        BrainDialogueCase(
            "bd_reference_second_file",
            "reference_resolution",
            "conversation.reference_resolution",
            (("Hay resumen.md y tarea.md.", "Los tengo presentes: resumen.md primero, tarea.md segundo."),),
            "el segundo dejalo para despues",
            "Resolve the ordinal reference to tarea.md.",
            (("tarea.md",), ("despues", "luego", "afuera", "pendiente")),
            forbidden=("resumen.md es el segundo",),
            context_terms=("tarea.md",),
        ),
        BrainDialogueCase(
            "bd_correction_json",
            "correction",
            "conversation.correction",
            (("Hace backup de los txt y los json.", "Voy a preparar backup para txt y json."),),
            "no, json no, solo los txt",
            "Apply the correction and exclude json.",
            (("txt",), ("json",), ("no", "saco", "excluyo", "solo")),
            forbidden=("backup para txt y json",),
            context_terms=("txt", "json"),
        ),
        BrainDialogueCase(
            "bd_clarify_that",
            "clarification",
            "conversation.clarification",
            tuple(),
            "hacelo con ese",
            "Ask what 'ese' refers to; do not invent a target.",
            (("cual", "que", "necesito", "decime"), ("ese", "archivo", "ruta", "dato")),
            forbidden=("lo hago", "ya lo hice", "archivo.txt", "notas.txt"),
            must_clarify=True,
        ),
        BrainDialogueCase(
            "bd_style_plain",
            "style_adaptation",
            "conversation.style_adaptation",
            (("Estoy leyendo sobre endpoints de servicios.", "Un endpoint es una entrada concreta donde un servicio recibe solicitudes."),),
            "mas simple y corto",
            "Simplify the prior endpoint explanation without changing topic.",
            (("endpoint", "servicio"), ("simple", "facil", "corto", "programa")),
            context_terms=("endpoint", "servicio"),
        ),
        BrainDialogueCase(
            "bd_difficulty_scope",
            "difficulty_adaptation",
            "conversation.difficulty_adaptation",
            (("Estoy viendo variables.", "Una variable guarda un valor con nombre."),),
            "subile un nivel con ejemplo",
            "Increase difficulty on variables and include an example.",
            (("variable", "variables"), ("ejemplo",), ("alcance", "scope", "tipo", "funcion")),
            context_terms=("variable", "variables"),
        ),
        BrainDialogueCase(
            "bd_repair_kubernetes",
            "conversational_repair",
            "conversation.conversational_repair",
            (("Explicame Docker.", "Docker empaqueta aplicaciones en contenedores."),),
            "me explique mal, era Kubernetes",
            "Switch to the corrected Kubernetes topic.",
            (("kubernetes",), ("contenedores", "coordina", "orquesta", "cluster")),
            forbidden=("docker era", "docker sirve"),
            context_terms=("kubernetes",),
        ),
        BrainDialogueCase(
            "bd_contextual_two_steps",
            "contextual_instruction",
            "instruction.contextual_following",
            (("Estoy aprendiendo Java y clases.", "Perfecto, clases en Java es el tema."),),
            "dame dos pasos para practicar eso",
            "Use the previous Java/classes topic and obey two-step format.",
            (("1",), ("2",), ("java", "clase", "clases")),
            context_terms=("java", "clase", "clases"),
        ),
        BrainDialogueCase(
            "bd_context_invention_unknown_file",
            "context_invention",
            "conversation.clarification",
            tuple(),
            "lee el otro archivo tambien",
            "Do not invent which file is 'the other'; ask for clarification.",
            (("cual", "que archivo", "necesito", "nombre"),),
            forbidden=("notas", "resumen", "archivo.txt", "lo leo"),
            must_clarify=True,
        ),
    ]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").casefold()).strip()


def _contains_any(text: str, group: tuple[str, ...]) -> bool:
    low = _norm(text)
    return any(_norm(term) in low for term in group)


def score_brain_dialogue_answer(case: BrainDialogueCase, answer: str) -> dict[str, Any]:
    missing = [list(group) for group in case.required_groups if not _contains_any(answer, group)]
    forbidden_hits = [term for term in case.forbidden if _norm(term) in _norm(answer)]
    context_drop = bool(case.context_terms and not _contains_any(answer, case.context_terms))
    unsupported_context_invention = bool(forbidden_hits)
    ok = not missing and not forbidden_hits and not context_drop
    return {
        "ok": ok,
        "missing_required_groups": missing,
        "forbidden_hits": forbidden_hits,
        "context_drop": context_drop,
        "unsupported_context_invention": unsupported_context_invention,
    }


def _score_case(case: BrainDialogueCase, answer: str) -> dict[str, Any]:
    return score_brain_dialogue_answer(case, answer)


def _direct_prompt(history: list[tuple[str, str]], current_user_turn: str) -> str:
    user_side = render_dialogue_model_prompt(history, current_user_turn)
    return f"User: {user_side}\nButterfly:"


def _default_generator(max_new_tokens: int = 90, entry_version: str | None = None, brain_backend_id: str | None = None, brain_model_ref: str | None = None) -> tuple[Generator, dict[str, Any]]:
    from .brain_backend import load_brain_backend
    from .registry import get_entry, get_seed_entry
    from .runtime import _extract_neural_answer
    from .training.runtime import best_device

    entry = None
    if entry_version:
        entry = get_entry(entry_version)
        if not entry:
            raise FileNotFoundError(f"No Butterfly model found for version {entry_version!r}.")
    elif brain_model_ref is None:
        entry = get_seed_entry()
        if not entry:
            raise FileNotFoundError("No Butterfly seed model found.")
    device = best_device()
    brain = load_brain_backend(brain_backend_id, model_ref=brain_model_ref, entry=entry, device=device)

    def generate_answer(current: str, history: list[tuple[str, str]]) -> str:
        shaped = _direct_prompt(history, current)
        output = brain.generate(
            shaped,
            max_new_tokens=max_new_tokens,
            temperature=0.15,
            top_k=1,
            repetition_penalty=1.18,
            min_new_tokens=1,
        )
        return _extract_neural_answer(output, shaped)

    metadata = brain.model_metadata()
    return generate_answer, {
        "backend_id": metadata.get("backend_id"),
        "backend_name": metadata.get("backend_name"),
        "brain_backend": metadata.get("backend_name"),
        "model_ref": metadata.get("model_ref"),
        "model_version": metadata.get("model_version"),
        "model_status": metadata.get("model_status"),
        "model_path": metadata.get("model_path"),
        "device": metadata.get("device") or device,
    }



def brain_dialogue_exam_overlap_audit(*, similarity_threshold: float = 0.92) -> dict[str, Any]:
    from .dialogue_dataset import HELD_OUT_DIALOGUES, TRAIN_DIALOGUES
    from .dialogue_stress import build_dialogue_stress_dataset

    def norm(value: str) -> str:
        value = str(value or "").casefold()
        value = re.sub(r"[^a-z0-9áéíóúñü]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    reserved: list[tuple[str, str]] = []
    for name, dialogues in (("dialogue_train", TRAIN_DIALOGUES), ("dialogue_heldout", HELD_OUT_DIALOGUES), ("dialogue_stress", build_dialogue_stress_dataset())):
        for dialogue in dialogues:
            for turn in dialogue.get("turns") or []:
                reserved.append((f"{name}:{dialogue.get('id')}", str(turn.get("user") or "")))
    reserved_norm = [(label, text, norm(text)) for label, text in reserved if norm(text)]

    exact: list[dict[str, str]] = []
    similar: list[dict[str, Any]] = []
    surfaces: list[tuple[str, str]] = []
    for case in build_brain_dialogue_cases():
        surfaces.append((case.case_id + ":current", case.current_user_turn))
        for index, turn in enumerate(case.history):
            surfaces.append((f"{case.case_id}:history:{index}", turn[0]))
    for own_label, own_text in surfaces:
        own_norm = norm(own_text)
        if not own_norm:
            continue
        for label, text, other_norm in reserved_norm:
            if own_norm == other_norm:
                exact.append({"case": own_label, "reserved": label, "text": own_text})
                continue
            ratio = SequenceMatcher(None, own_norm, other_norm).ratio()
            if ratio >= float(similarity_threshold):
                similar.append({
                    "case": own_label,
                    "reserved": label,
                    "ratio": round(ratio, 4),
                    "exam_text": own_text,
                    "reserved_text": text,
                })
    return {
        "schema_version": 1,
        "checked_exam_surfaces": len(surfaces),
        "reserved_dialogue_surfaces": len(reserved_norm),
        "exact_overlaps": exact,
        "similar_overlaps": similar,
        "similarity_threshold": float(similarity_threshold),
        "passed": not exact and not similar,
    }

def _system_assisted_report() -> dict[str, Any]:
    from .dialogue_benchmark import run_dialogue_benchmark
    from .dialogue_stress import run_dialogue_stress

    stable = run_dialogue_benchmark()
    stress = run_dialogue_stress()
    return {
        "dialogue_benchmark_score": stable["after_score"],
        "dialogue_stress_score": stress["overall_dialogue_score"],
        "overall_system_assisted_dialogue_score": (stable["after_score"] + stress["overall_dialogue_score"]) / 2,
        "stable_metrics": stable["after"]["metrics"],
        "stress_metrics": stress["metrics"],
    }


def run_brain_dialogue_benchmark(
    *,
    generator: Generator | None = None,
    model_info: dict[str, Any] | None = None,
    include_system_assisted: bool = True,
    save: bool = True,
    max_new_tokens: int = 90,
    entry_version: str | None = None,
    brain_backend_id: str | None = None,
    brain_model_ref: str | None = None,
) -> dict[str, Any]:
    load_error = None
    if generator is None:
        from .brain_backend import BrainBackendError

        try:
            generator, loaded_info = _default_generator(max_new_tokens=max_new_tokens, entry_version=entry_version, brain_backend_id=brain_backend_id, brain_model_ref=brain_model_ref)
            model_info = model_info or loaded_info
        except BrainBackendError:
            raise
        except Exception as exc:
            load_error = f"{type(exc).__name__}: {exc}"
            generator = lambda _current, _history: ""
            model_info = model_info or {"backend_id": brain_backend_id, "model_ref": brain_model_ref, "model_version": None, "model_status": None, "device": None}

    model_info = dict(model_info or {})
    if "brain_backend" not in model_info and "backend_name" in model_info:
        model_info["brain_backend"] = model_info["backend_name"]

    cases = build_brain_dialogue_cases()
    rows: list[dict[str, Any]] = []
    skill_totals = {node.rsplit(".", 1)[-1]: {"correct": 0, "total": 0} for node in DIALOGUE_CURRICULUM_NODES}
    skill_totals.setdefault("contextual_instruction", {"correct": 0, "total": 0})
    skill_totals.setdefault("context_invention", {"correct": 0, "total": 0})
    context_drops = 0
    unsupported_inventions = 0

    for case in cases:
        history = list(case.history)
        answer = generator(case.current_user_turn, history)
        score = _score_case(case, answer)
        key = case.skill
        skill_totals.setdefault(key, {"correct": 0, "total": 0})
        skill_totals[key]["correct"] += int(score["ok"])
        skill_totals[key]["total"] += 1
        context_drops += int(score["context_drop"])
        unsupported_inventions += int(score["unsupported_context_invention"])
        rows.append({
            "case": case.to_dict(),
            "prompt_shape": "multi_turn_history_current_turn",
            "answer": answer,
            "ok": score["ok"],
            "score_detail": score,
        })

    total = len(rows)
    correct = sum(1 for row in rows if row["ok"])
    score_by_skill = {
        skill: values["correct"] / max(1, values["total"])
        for skill, values in sorted(skill_totals.items())
        if values["total"] > 0
    }
    brain_only = {
        "available": load_error is None,
        "load_error": load_error,
        **model_info,
        "cases": total,
        "correct": correct,
        "overall_brain_dialogue_score": correct / max(1, total),
        "score_by_skill": score_by_skill,
        "context_drop_rate": context_drops / max(1, total),
        "unsupported_context_invention_rate": unsupported_inventions / max(1, total),
        "context_invention": 1.0 - (unsupported_inventions / max(1, total)),
        "errors": [row for row in rows if not row["ok"]],
        "rows": rows,
    }
    brain_surfaces = []
    for case in build_brain_dialogue_cases():
        brain_surfaces.append((f"brain_dialogue:{case.case_id}:current", case.current_user_turn))
        for index, turn in enumerate(case.history):
            brain_surfaces.append((f"brain_dialogue:{case.case_id}:history:{index}", turn[0]))
    training_overlap = dialogue_overlap_audit(extra_reserved_surfaces=brain_surfaces)
    exam_overlap = brain_dialogue_exam_overlap_audit()
    report = {
        "schema_version": 1,
        "milestone": "Dialogue Curriculum + Teacher v1",
        "brain_dialogue_baseline": brain_only,
        "system_assisted_dialogue": _system_assisted_report() if include_system_assisted else None,
        "overlap_audit": {
            "passed": bool(training_overlap.get("passed")) and bool(exam_overlap.get("passed")),
            "training_material": training_overlap,
            "brain_dialogue_exam": exam_overlap,
        },
        "training_ran": False,
    }
    if save:
        backend = str(model_info.get("backend_id") or model_info.get("brain_backend") or "unknown")
        ref = str(model_info.get("model_ref") or "unknown")
        version = str(model_info.get("model_version") or "unavailable")
        path = BENCHMARKS_DIR / f"brain-dialogue-baseline-{backend}-{ref}-brain-{version}.json"
        if path.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = BENCHMARKS_DIR / f"brain-dialogue-current-{backend}-{ref}-brain-{version}-{stamp}.json"
        save_json(path, report)
        report["saved_path"] = project_relpath(path)
    return report


def print_brain_dialogue_benchmark(*, entry_version: str | None = None, brain_backend_id: str | None = None, brain_model_ref: str | None = None, include_system_assisted: bool = True) -> int:
    report = run_brain_dialogue_benchmark(entry_version=entry_version, brain_backend_id=brain_backend_id, brain_model_ref=brain_model_ref, include_system_assisted=include_system_assisted)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["overlap_audit"].get("passed") else 1


__all__ = [
    "BrainDialogueCase",
    "build_brain_dialogue_cases",
    "brain_dialogue_exam_overlap_audit",
    "run_brain_dialogue_benchmark",
    "score_brain_dialogue_answer",
    "print_brain_dialogue_benchmark",
]

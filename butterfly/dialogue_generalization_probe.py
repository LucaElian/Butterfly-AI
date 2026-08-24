from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import re
import time
from typing import Any

from .checkpoint import load_entry
from .config import ROOT, save_json
from .dialogue_curriculum import render_dialogue_model_prompt
from .dialogue_stage1_pilot import (
    HELDOUT_TOPICS,
    TRAIN_TOPICS,
    Stage1Case,
    _make_follow,
    _make_topic,
    _norm,
    build_stage1_cases,
)
from .generation import generate
from .registry import get_seed_entry
from .runtime import _extract_neural_answer
from .training.runtime import best_device


@dataclass(frozen=True)
class ProbeCase:
    group: str
    case_id: str
    source_relation: str
    skill: str
    topic: str
    category: str
    history: tuple[tuple[str, str], ...]
    current_user_turn: str
    expected_topic_terms: tuple[str, ...]
    expected_followup_kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NEW_TOPICS = (
    ("brujula", "objetos cotidianos", "una brujula marca direccion usando el norte", "brujula"),
    ("semilla", "conceptos simples", "una semilla puede crecer y formar una planta", "semilla"),
    ("impresora", "computacion", "una impresora convierte documentos digitales en papel", "impresora"),
    ("laguna", "lugares", "una laguna es una acumulacion natural de agua", "laguna"),
    ("conejo", "animales", "un conejo es un animal pequeno que salta y come plantas", "conejo"),
    ("compilador", "programacion", "un compilador transforma codigo a una forma ejecutable", "compilador"),
    ("antena", "computacion", "una antena envia o recibe senales", "antena"),
    ("cuaderno", "objetos cotidianos", "un cuaderno guarda notas en hojas", "cuaderno"),
    ("volcan", "lugares", "un volcan puede expulsar lava y gases", "volcan"),
    ("pinguino", "animales", "un pinguino es un ave marina que no vuela", "pinguino"),
)

NEW_FOLLOW_UP_TURNS = (
    "que utilidad tiene eso",
    "para que me sirve entenderlo",
    "dame una utilidad concreta",
    "como lo aplicaria en algo real",
    "cual es la idea practica",
)

NEW_TOPIC_TURNS = (
    "continua sin perder ese hilo",
    "dame otra idea de lo mismo",
    "segui con esa referencia",
    "agrega una parte conectada",
    "completa ese tema sin saltar",
)

GENERIC_PATTERNS = (
    "en que te puedo ayudar",
    "decime que queres",
    "que necesitas",
    "buenas",
    "hola",
    "un placer",
    "te lo explico de nuevo paso",
)

FOLLOWUP_SIGNAL_PATTERNS = (
    "sirve",
    "util",
    "funciona",
    "ejemplo",
    "practica",
    "se usa",
    "importa",
    "detalle",
    "continu",
    "sigo",
    "retomo",
    "mantengo",
    "sobre",
)

MEMORIZED_TEMPLATE_PATTERNS = (
    "mantengo",
    "vuelvo a",
    "otra parte conectada",
    "sigo desde",
    "la continuacion",
    "acordate de la clave",
    "referencia clara para seguir el hilo",
)


def _stage1_topic_names() -> list[str]:
    return [row[0] for row in TRAIN_TOPICS + HELDOUT_TOPICS + NEW_TOPICS]


def _make_probe_from_stage_case(group: str, source_relation: str, case: Stage1Case, index: int) -> ProbeCase:
    kind = "utility" if case.skill == "follow_up" else "continuation"
    return ProbeCase(
        group=group,
        case_id=f"probe-{group.lower()}-{index:02d}",
        source_relation=source_relation,
        skill=case.skill,
        topic=case.topic,
        category=case.category,
        history=case.history,
        current_user_turn=case.current_user_turn,
        expected_topic_terms=(case.topic, *case.required),
        expected_followup_kind=kind,
    )


def _new_case(group: str, source_relation: str, topic: tuple[str, str, str, str], same_wording_case: Stage1Case | None, index: int, skill: str) -> ProbeCase:
    name, category, definition, keyword = topic
    if same_wording_case is not None:
        current = same_wording_case.current_user_turn
    elif skill == "follow_up":
        current = NEW_FOLLOW_UP_TURNS[index % len(NEW_FOLLOW_UP_TURNS)]
    else:
        current = NEW_TOPIC_TURNS[index % len(NEW_TOPIC_TURNS)]

    if skill == "follow_up":
        history = ((f"Tengo una charla pendiente sobre {name}.", f"La base era: {definition}."),)
        kind = "utility"
    else:
        history = ((f"El tema que dejamos abierto es {name}.", f"Venimos con {name}: {definition}."),)
        kind = "continuation"
    return ProbeCase(
        group=group,
        case_id=f"probe-{group.lower()}-{index:02d}",
        source_relation=source_relation,
        skill=skill,
        topic=name,
        category=category,
        history=history,
        current_user_turn=current,
        expected_topic_terms=(name, keyword),
        expected_followup_kind=kind,
    )


def build_probe_cases() -> list[ProbeCase]:
    train, _heldout = build_stage1_cases()
    follow_train = [c for c in train if c.skill == "follow_up"]
    topic_train = [c for c in train if c.skill == "topic_continuity"]
    cases: list[ProbeCase] = []

    for i in range(10):
        source = follow_train[i] if i % 2 == 0 else topic_train[i]
        cases.append(_make_probe_from_stage_case("A", "same_wording_same_topic", source, i))

    for i in range(10):
        source = follow_train[i] if i % 2 == 0 else topic_train[i]
        skill = source.skill
        cases.append(_new_case("B", "same_wording_new_topic", NEW_TOPICS[i % len(NEW_TOPICS)], source, i, skill))

    for i in range(10):
        source_topic = TRAIN_TOPICS[i % len(TRAIN_TOPICS)]
        skill = "follow_up" if i % 2 == 0 else "topic_continuity"
        cases.append(_new_case("C", "new_wording_same_topic", source_topic, None, i, skill))

    for i in range(10):
        skill = "follow_up" if i % 2 == 0 else "topic_continuity"
        cases.append(_new_case("D", "new_wording_new_topic", NEW_TOPICS[i % len(NEW_TOPICS)], None, i, skill))
    return cases


def _prompt(case: ProbeCase) -> str:
    return f"User: {render_dialogue_model_prompt(list(case.history), case.current_user_turn)}\nButterfly:"


def _has_any(text: str, terms: tuple[str, ...] | list[str]) -> bool:
    low = _norm(text)
    return any(_norm(term) and _norm(term) in low for term in terms)


def _score_probe_case(case: ProbeCase, answer: str) -> dict[str, Any]:
    low = _norm(answer)
    topic_binding = _has_any(answer, case.expected_topic_terms)
    generic = any(pattern in low for pattern in GENERIC_PATTERNS)
    followup_signal = any(pattern in low for pattern in FOLLOWUP_SIGNAL_PATTERNS)
    memorized_pattern = any(pattern in low for pattern in MEMORIZED_TEMPLATE_PATTERNS)
    known_topics = [name for name in _stage1_topic_names() if _norm(name) in low]
    wrong_topics = [name for name in known_topics if _norm(name) not in {_norm(t) for t in case.expected_topic_terms}]
    history_usage = topic_binding
    followup_intent = followup_signal and not generic
    generation_ok = topic_binding and followup_intent and not generic

    if generation_ok:
        failure = "SUCCESS"
    elif memorized_pattern and not topic_binding:
        failure = "MEMORIZED_PATTERN"
    elif wrong_topics:
        failure = "WRONG_TOPIC"
    elif generic:
        failure = "GENERIC_ANSWER"
    elif followup_signal and not topic_binding:
        failure = "PARTIAL_TRANSFER"
    elif not followup_signal:
        failure = "FOLLOWUP_NOT_UNDERSTOOD"
    else:
        failure = "TOPIC_DROPPED"

    return {
        "generation_ok": generation_ok,
        "topic_binding": topic_binding,
        "followup_intent": followup_intent,
        "history_usage": history_usage,
        "generic": generic,
        "memorized_pattern": memorized_pattern,
        "wrong_topics": wrong_topics,
        "failure_category": failure,
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    failures = Counter(row["score_detail"]["failure_category"] for row in rows)
    return {
        "cases": total,
        "generation_score": sum(row["score_detail"]["generation_ok"] for row in rows) / max(1, total),
        "topic_binding_accuracy": sum(row["score_detail"]["topic_binding"] for row in rows) / max(1, total),
        "followup_intent_accuracy": sum(row["score_detail"]["followup_intent"] for row in rows) / max(1, total),
        "history_usage_rate": sum(row["score_detail"]["history_usage"] for row in rows) / max(1, total),
        "generic_fallback_rate": sum(row["score_detail"]["generic"] for row in rows) / max(1, total),
        "failure_distribution": dict(sorted(failures.items())),
    }


def _shape_text(text: str, topics: list[str]) -> str:
    shaped = text
    for topic in sorted(topics, key=len, reverse=True):
        shaped = re.sub(re.escape(topic), "{topic}", shaped, flags=re.IGNORECASE)
    shaped = re.sub(r"una? \{topic\}[^.]+", "{definition}", shaped, flags=re.IGNORECASE)
    shaped = re.sub(r"\b(http|api|sql|ram|docker|git)\b", "{keyword}", shaped, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", shaped).strip()


def analyze_stage1_dataset_structure() -> dict[str, Any]:
    train, heldout = build_stage1_cases()
    topics = _stage1_topic_names()
    train_rows = train
    target_shapes = Counter(_shape_text(c.target, topics) for c in train_rows)
    history_user_shapes = Counter(_shape_text(c.history[0][0], topics) for c in train_rows)
    history_assistant_shapes = Counter(_shape_text(c.history[0][1], topics) for c in train_rows)
    current_forms = Counter(c.current_user_turn for c in train_rows)
    combo_shapes = Counter(
        _shape_text(c.history[0][0], topics) + " | " + _shape_text(c.history[0][1], topics) + " | " + c.current_user_turn + " | " + _shape_text(c.target, topics)
        for c in train_rows
    )
    return {
        "train_examples": len(train),
        "heldout_examples": len(heldout),
        "unique_train_topics": len({c.topic for c in train}),
        "unique_heldout_topics": len({c.topic for c in heldout}),
        "unique_train_categories": len({c.category for c in train}),
        "unique_followup_forms": len({c.current_user_turn for c in train if c.skill == "follow_up"}),
        "unique_topic_continuity_forms": len({c.current_user_turn for c in train if c.skill == "topic_continuity"}),
        "unique_current_turn_forms_total": len(current_forms),
        "unique_history_user_structures": len(history_user_shapes),
        "unique_history_assistant_structures": len(history_assistant_shapes),
        "unique_target_structures": len(target_shapes),
        "unique_full_dialogue_structures": len(combo_shapes),
        "template_repetition": {
            "current_turn_top": current_forms.most_common(10),
            "target_structure_top": target_shapes.most_common(10),
            "full_dialogue_structure_top": combo_shapes.most_common(10),
        },
        "interpretation": "The nominal 200 examples are mostly topic substitutions across a small number of prompt/target structures.",
    }


def run_dialogue_generalization_probe() -> dict[str, Any]:
    started = time.strftime("%Y%m%d-%H%M%S")
    entry = get_seed_entry()
    if not entry:
        raise RuntimeError("No seed model registered")
    device = best_device()
    model, _payload, tokenizer = load_entry(entry, device=device)
    cases = build_probe_cases()
    rows: list[dict[str, Any]] = []
    for case in cases:
        prompt = _prompt(case)
        output = generate(model, prompt, tokenizer, max_new_tokens=56, temperature=0.15, top_k=1, repetition_penalty=1.08, min_new_tokens=1)
        answer = _extract_neural_answer(output, prompt).strip()
        detail = _score_probe_case(case, answer)
        rows.append({
            "case": case.to_dict(),
            "history": list(case.history),
            "current_turn": case.current_user_turn,
            "expected_topic": case.topic,
            "output": answer,
            "failure_category": detail["failure_category"],
            "score_detail": detail,
        })
    by_group = {group: _summarize_rows([row for row in rows if row["case"]["group"] == group]) for group in ("A", "B", "C", "D")}
    report = {
        "schema_version": 1,
        "milestone": "Dialogue Generalization Probe v1",
        "started_at": started,
        "training_ran": False,
        "model": {
            "version": entry.get("version"),
            "status": entry.get("status"),
            "device": device,
        },
        "groups": {
            "A": "SAME WORDING + SAME TOPIC",
            "B": "SAME WORDING + NEW TOPIC",
            "C": "NEW WORDING + SAME TOPIC",
            "D": "NEW WORDING + NEW TOPIC",
        },
        "summary_by_group": by_group,
        "overall": _summarize_rows(rows),
        "dataset_structural_diversity": analyze_stage1_dataset_structure(),
        "diagnosis": {
            "most_likely_cause": "Current brain-only behavior does not reliably recognize follow-up intent or bind the answer to prior-topic history. Stage1 training evidence shows memorization of a small set of train structures, not compositional transfer.",
            "stage1_v2_recommendation": "Use a compositional curriculum with deliberate crossing of many topics, intro phrasings, follow-up phrasings, and response shapes; add held-out-by-axis evals and do not accept checkpoints unless B/C/D improve without STUDY regression.",
        },
        "rows": rows,
    }
    path = ROOT / "reports" / f"dialogue-generalization-probe-{started}.json"
    save_json(path, report)
    report["saved_path"] = str(path)
    return report


def print_dialogue_generalization_probe() -> int:
    report = run_dialogue_generalization_probe()
    summary = {
        "saved_path": report["saved_path"],
        "training_ran": report["training_ran"],
        "model": report["model"],
        "summary_by_group": report["summary_by_group"],
        "overall": report["overall"],
        "dataset_structural_diversity": report["dataset_structural_diversity"],
        "diagnosis": report["diagnosis"],
        "examples": report["rows"][:40],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "build_probe_cases",
    "analyze_stage1_dataset_structure",
    "run_dialogue_generalization_probe",
    "print_dialogue_generalization_probe",
]

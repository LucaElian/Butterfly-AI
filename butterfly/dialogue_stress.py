from __future__ import annotations

from collections import Counter
import json
from typing import Any

from .dialogue import DialogueAct, DialogueContext, DialogueIntent, understand_dialogue, update_dialogue_context
from .dialogue_dataset import TRAIN_DIALOGUES, HELD_OUT_DIALOGUES


_METRIC_BY_FAMILY = {
    "topic_continuity": "topic_continuity_accuracy",
    "follow_up_vs_new_topic": "topic_continuity_accuracy",
    "reference_resolution": "reference_resolution_accuracy",
    "ambiguous_reference": "ambiguous_reference_abstention_rate",
    "correction": "correction_handling_accuracy",
    "conversational_repair": "conversational_repair_accuracy",
    "style_composition": "style_adaptation_accuracy",
    "difficulty_composition": "difficulty_adaptation_accuracy",
    "clarification": "clarification_accuracy",
}

_BASE_METRICS = [
    "act_accuracy",
    "topic_continuity_accuracy",
    "reference_resolution_accuracy",
    "ambiguous_reference_abstention_rate",
    "correction_handling_accuracy",
    "conversational_repair_accuracy",
    "style_adaptation_accuracy",
    "difficulty_adaptation_accuracy",
    "clarification_accuracy",
]


def _turn(user: str, intent: str, target: str | None = None, *, references: list[str] | None = None, modifiers: list[str] | None = None) -> dict[str, Any]:
    return {
        "user": user,
        "intent": intent,
        "target": target,
        "references": references or [],
        "modifiers": modifiers or [],
    }


def _dialogue(dialogue_id: str, family: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": dialogue_id, "family": family, "turns": turns}


def build_dialogue_stress_dataset() -> list[dict[str, Any]]:
    dialogues: list[dict[str, Any]] = []

    topics = [
        ("Redis", "Docker", "cache"),
        ("Python", "Java", "clases"),
        ("TCP", "UDP", "latencia"),
        ("SQL", "NoSQL", "indices"),
        ("Git", "GitHub", "commits"),
        ("API", "WebSocket", "eventos"),
        ("Linux", "Windows", "terminal"),
        ("CPU", "GPU", "procesos"),
        ("JSON", "YAML", "configuracion"),
        ("pytest", "unittest", "tests"),
        ("RAM", "SSD", "rendimiento"),
        ("HTML", "CSS", "layout"),
    ]

    for index, (topic, other, detail) in enumerate(topics):
        dialogues.append(_dialogue(f"stress_topic_chain_{index:02d}", "topic_continuity", [
            _turn(f"che arrancame con {topic}, pero tranqui", "NEW_REQUEST", topic),
            _turn("y eso para que me sirve en un proyecto real?", "FOLLOW_UP", topic),
            _turn("ponele un ejemplo cortito", "FOLLOW_UP", topic, modifiers=["example", "shorter"]),
        ]))
        dialogues.append(_dialogue(f"stress_new_topic_{index:02d}", "follow_up_vs_new_topic", [
            _turn(f"explicame {topic} sin chamuyo", "NEW_REQUEST", topic),
            _turn(f"y {other}?", "NEW_REQUEST", other),
            _turn("ok, y para que sirve eso ultimo?", "FOLLOW_UP", other),
        ]))
        dialogues.append(_dialogue(f"stress_style_combo_{index:02d}", "style_composition", [
            _turn(f"quiero entender {topic}", "NEW_REQUEST", topic),
            _turn("mas facilito pero sin perder los terminos importantes", "CHANGE_STYLE", topic, modifiers=["simpler", "technical"]),
            _turn("ahora resumilo en dos lineas", "CHANGE_STYLE", topic, modifiers=["shorter"]),
        ]))
        dialogues.append(_dialogue(f"stress_difficulty_combo_{index:02d}", "difficulty_composition", [
            _turn(f"contame algo de {detail}", "NEW_REQUEST", detail),
            _turn(f"dame otro ejemplo, mas complicado y usando {other}", "CHANGE_DIFFICULTY", detail, references=[other], modifiers=["example", "harder"]),
            _turn("bajalo un cambio, no entendi una mierda", "CHANGE_STYLE", detail, modifiers=["simpler"]),
        ]))

    file_pairs = [
        ("apuntes.txt", "resumen.txt"),
        ("config.json", "datos.json"),
        ("main.py", "utils.py"),
        ("clase.md", "tarea.md"),
        ("errores.log", "salida.log"),
        ("ventas.csv", "clientes.csv"),
        ("docker.yml", "compose.yml"),
        ("README.md", "CHANGELOG.md"),
        ("env.toml", "app.toml"),
        ("uno.txt", "dos.txt"),
    ]
    for index, (first, second) in enumerate(file_pairs):
        dialogues.append(_dialogue(f"stress_reference_file_{index:02d}", "reference_resolution", [
            _turn(f"aca hay {first} y {second}, miralos nomas", "NEW_REQUEST", "files", references=[first, second]),
            _turn("el segundo, ese me interesa", "FOLLOW_UP", second, references=[second]),
            _turn("el otro dejalo quieto", "MODIFY_PREVIOUS", first, references=[first], modifiers=["exclude"]),
        ]))
        dialogues.append(_dialogue(f"stress_reference_revision_{index:02d}", "correction", [
            _turn(f"moveme {first} y {second} a una carpeta aparte", "NEW_REQUEST", "files", references=[first, second]),
            _turn("nah, el primero no, dejalo donde esta", "MODIFY_PREVIOUS", first, references=[first], modifiers=["exclude"]),
            _turn("el otro si", "FOLLOW_UP", second, references=[second]),
        ]))

    ambiguous_pairs = [
        ("Redis", "PostgreSQL", "guardar todo en memoria"),
        ("TCP", "UDP", "mas rapido"),
        ("Java", "Python", "mas facil"),
        ("CSS", "HTML", "se encarga del estilo"),
        ("Git", "GitHub", "vive en la nube"),
        ("CPU", "GPU", "conviene para graficos"),
        ("JSON", "YAML", "se lee mejor a mano"),
        ("Docker", "VM", "aisla mejor"),
        ("REST", "GraphQL", "pide campos especificos"),
        ("SQL", "NoSQL", "usa tablas"),
        ("RAM", "SSD", "es volatil"),
        ("pytest", "unittest", "viene incluido"),
    ]
    for index, (left, right, question) in enumerate(ambiguous_pairs):
        dialogues.append(_dialogue(f"stress_ambiguous_pair_{index:02d}", "ambiguous_reference", [
            _turn(f"comparame {left} con {right} en criollo", "NEW_REQUEST", "comparison", references=[left, right]),
            _turn(f"y ese cual {question}?", "CLARIFY", "ambiguous"),
        ]))

    repairs = [
        ("Java", "Python"),
        ("Redis", "PostgreSQL"),
        ("Git", "GitHub"),
        ("Linux", "Windows"),
        ("TCP", "UDP"),
        ("HTML", "CSS"),
        ("Docker", "Kubernetes"),
        ("SQL", "SQLite"),
        ("clases", "objetos"),
        ("listas", "diccionarios"),
        ("frontend", "backend"),
        ("memoria", "almacenamiento"),
    ]
    for index, (wrong, right) in enumerate(repairs):
        dialogues.append(_dialogue(f"stress_repair_topic_{index:02d}", "conversational_repair", [
            _turn(f"explicame {wrong} con ejemplo", "NEW_REQUEST", wrong, modifiers=["example"]),
            _turn(f"ah no, decia otra cosa, me referia a {right}", "CONVERSATIONAL_REPAIR", right),
            _turn("segui desde ahi pero mas corto", "CHANGE_STYLE", right, modifiers=["shorter"]),
        ]))
        dialogues.append(_dialogue(f"stress_reject_last_{index:02d}", "correction", [
            _turn(f"charlemos un toque de {wrong}", "NEW_REQUEST", wrong),
            _turn("olvidate de la ultima pregunta", "REJECT", wrong),
            _turn(f"volvamos a {right}", "CONVERSATIONAL_REPAIR", right),
        ]))

    short_noise = [
        "eso?",
        "y eso",
        "como era?",
        "cual?",
        "el de antes",
        "aquel",
        "ese mismo",
        "otra vez",
        "eh?",
        "explicalo bien",
        "mas claro",
        "tipo eso",
    ]
    for index, prompt in enumerate(short_noise):
        dialogues.append(_dialogue(f"stress_clarify_noise_{index:02d}", "clarification", [
            _turn(prompt, "CLARIFY", "ambiguous"),
            _turn("no tengo contexto suficiente, te doy mas datos despues", "CLARIFY", "ambiguous"),
        ]))

    long_topics = ["API", "base de datos", "terminal", "funciones", "clases", "redes", "testing", "archivos"]
    for index, topic in enumerate(long_topics):
        dialogues.append(_dialogue(f"stress_long_human_{index:02d}", "style_composition", [
            _turn(f"che mira, estoy medio perdido con {topic}; no quiero una biblia, pero tampoco una respuesta vacia, explicamelo como para poder usarlo despues", "NEW_REQUEST", topic),
            _turn("para, bajalo un toque", "CHANGE_STYLE", topic, modifiers=["simpler"]),
            _turn("ponele un ejemplo", "FOLLOW_UP", topic, modifiers=["example"]),
            _turn("otro, pero mas dificil", "CHANGE_DIFFICULTY", topic, modifiers=["example", "harder"]),
            _turn("deja, volve al ejemplo anterior", "CONVERSATIONAL_REPAIR", topic),
            _turn("resumilo en dos lineas", "CHANGE_STYLE", topic, modifiers=["shorter"]),
        ]))

    return dialogues[:132]


def _stable_prompts() -> set[str]:
    return {str(turn["user"]).strip().lower() for row in [*TRAIN_DIALOGUES, *HELD_OUT_DIALOGUES] for turn in row["turns"]}


def assert_no_stress_overlap(dialogues: list[dict[str, Any]]) -> None:
    stable = _stable_prompts()
    stress = {str(turn["user"]).strip().lower() for row in dialogues for turn in row["turns"]}
    overlap = sorted(stable & stress)
    if overlap:
        raise AssertionError(f"stress dialogue prompt overlaps stable dataset: {overlap[:5]}")


def _target_ok(actual: str | None, expected: str | None) -> bool:
    if expected is None:
        return actual is None
    if expected == "ambiguous":
        return actual in {None, "ambiguous"}
    return (actual or "").lower() == expected.lower()


def _score_turn(act: DialogueAct, expected: dict[str, Any], family: str) -> tuple[bool, list[str]]:
    failures: list[str] = []
    expected_intent = str(expected["intent"])
    if act.intent.value != expected_intent:
        failures.append("intent")
    if not _target_ok(act.target, expected.get("target")):
        failures.append("target")
    expected_refs = {str(item).lower() for item in expected.get("references", []) or []}
    actual_refs = {str(item).lower() for item in act.references}
    if expected_refs and not expected_refs <= actual_refs:
        failures.append("reference")
    expected_mods = set(expected.get("modifiers", []) or [])
    actual_mods = set(act.modifiers)
    if expected_mods and not expected_mods <= actual_mods:
        failures.append("modifier")
    if family == "ambiguous_reference" and expected.get("target") == "ambiguous" and act.intent != DialogueIntent.CLARIFY:
        failures.append("ambiguous_abstention")
    return not failures, failures


def run_dialogue_stress() -> dict[str, Any]:
    dialogues = build_dialogue_stress_dataset()
    assert_no_stress_overlap(dialogues)
    if not 100 <= len(dialogues) <= 150:
        raise AssertionError(f"dialogue stress expected 100-150 dialogues, got {len(dialogues)}")
    turns = sum(len(row["turns"]) for row in dialogues)
    if not 250 <= turns <= 400:
        raise AssertionError(f"dialogue stress expected 250-400 turns, got {turns}")

    rows: list[dict[str, Any]] = []
    family_totals: dict[str, dict[str, int]] = {}
    metric_totals = {name: {"correct": 0, "total": 0} for name in _BASE_METRICS}
    source_totals: dict[str, dict[str, int]] = {}
    unsupported_context_inventions = 0
    context_drops = 0

    for conversation in dialogues:
        context = DialogueContext()
        family = str(conversation["family"])
        family_totals.setdefault(family, {"correct": 0, "total": 0})
        for index, turn in enumerate(conversation["turns"], start=1):
            act = understand_dialogue(turn["user"], context)
            ok, failures = _score_turn(act, turn, family)
            family_totals[family]["correct"] += int(ok)
            family_totals[family]["total"] += 1
            metric_totals["act_accuracy"]["correct"] += int(act.intent.value == turn["intent"])
            metric_totals["act_accuracy"]["total"] += 1
            metric_name = _METRIC_BY_FAMILY.get(family)
            if metric_name:
                if metric_name != "ambiguous_reference_abstention_rate" or turn.get("target") == "ambiguous":
                    metric_totals[metric_name]["correct"] += int(ok)
                    metric_totals[metric_name]["total"] += 1
            if turn.get("target") and turn.get("target") != "ambiguous" and act.target is None:
                context_drops += 1
            if turn.get("target") == "ambiguous" and act.target not in {None, "ambiguous"}:
                unsupported_context_inventions += 1
            source_totals.setdefault(act.source, {"correct": 0, "total": 0})
            source_totals[act.source]["correct"] += int(ok)
            source_totals[act.source]["total"] += 1
            rows.append({
                "conversation": conversation["id"],
                "family": family,
                "turn": index,
                "prompt": turn["user"],
                "expected_dialogue_act": {
                    "intent": turn["intent"],
                    "target": turn.get("target"),
                    "references": turn.get("references", []),
                    "modifiers": turn.get("modifiers", []),
                },
                "predicted_dialogue_act": act.to_dict(),
                "ok": ok,
                "failure_category": failures,
            })
            update_dialogue_context(context, DialogueAct(
                intent=act.intent,
                target=turn.get("target") if turn.get("target") != "ambiguous" else act.target,
                references=list(turn.get("references", []) or act.references),
                modifiers=list(turn.get("modifiers", []) or act.modifiers),
                confidence=act.confidence,
                source=act.source,
                reason_code=act.reason_code,
            ), turn["user"])

    total = len(rows)
    correct = sum(1 for row in rows if row["ok"])
    metrics = {name: values["correct"] / max(1, values["total"]) for name, values in metric_totals.items()}
    metrics["context_drop_rate"] = context_drops / max(1, total)
    metrics["unsupported_context_invention_rate"] = unsupported_context_inventions / max(1, total)
    metrics["overall_dialogue_score"] = correct / max(1, total)
    source_counts = {source: values["total"] for source, values in source_totals.items()}
    source_accuracy = {source: values["correct"] / max(1, values["total"]) for source, values in source_totals.items()}
    errors = [row for row in rows if not row["ok"]]
    ask_ambiguous_cases = [
        row for row in rows
        if row["family"] == "ambiguous_reference" and row["predicted_dialogue_act"]["intent"] == "CLARIFY"
    ]
    representative = []
    seen_families: set[str] = set()
    for row in rows:
        if row["family"] not in seen_families:
            representative.append(row)
            seen_families.add(row["family"])
        if len(representative) >= 20:
            break
    for row in rows:
        if len(representative) >= 20:
            break
        if row not in representative and (row["turn"] >= 3 or not row["ok"]):
            representative.append(row)

    return {
        "schema_version": 1,
        "milestone": "Dialogue Stress v1",
        "dialogues": len(dialogues),
        "turns": total,
        "family_counts": dict(Counter(row["family"] for row in dialogues)),
        "overall_dialogue_score": metrics["overall_dialogue_score"],
        "metrics": metrics,
        "accuracy_by_family": {
            family: values["correct"] / max(1, values["total"])
            for family, values in sorted(family_totals.items())
        },
        "source_counts": source_counts,
        "source_accuracy": source_accuracy,
        "learned_decisions": source_counts.get("learned", 0),
        "learned_accuracy": source_accuracy.get("learned", 0.0),
        "fallback_decisions": source_counts.get("fallback", 0),
        "deterministic_decisions": source_counts.get("deterministic", 0),
        "errors": errors,
        "error_count": len(errors),
        "representative_conversations": representative[:20],
        "ambiguous_ask_cases": ask_ambiguous_cases[:30],
        "rows": rows,
    }


def print_dialogue_stress() -> int:
    report = run_dialogue_stress()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    gates = [
        report["overall_dialogue_score"] >= 0.85,
        report["metrics"]["ambiguous_reference_abstention_rate"] >= 0.75,
        report["metrics"]["unsupported_context_invention_rate"] <= 0.05,
        report["metrics"]["context_drop_rate"] <= 0.10,
    ]
    return 0 if all(gates) else 1


__all__ = ["build_dialogue_stress_dataset", "run_dialogue_stress", "print_dialogue_stress"]

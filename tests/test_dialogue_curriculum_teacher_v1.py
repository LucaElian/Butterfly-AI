import json

from butterfly.brain_dialogue_benchmark import build_brain_dialogue_cases, run_brain_dialogue_benchmark
from butterfly.config import ROOT, load_json
from butterfly.corpus.verified_experiences import build_verified_experience_rows
from butterfly.dialogue_curriculum import (
    DIALOGUE_CURRICULUM_NODES,
    build_dialogue_training_examples,
    dialogue_overlap_audit,
    dialogue_training_rows,
)
from butterfly.learning.teacher import TeacherTarget, parse_teacher_lessons, select_teacher_targets
from butterfly.cli import build_parser


def test_dialogue_curriculum_nodes_are_seeded_without_mastery_state():
    seed = load_json(ROOT / "config" / "curriculum_seed.json")
    nodes = {row["id"]: row for row in seed["nodes"]}

    assert set(DIALOGUE_CURRICULUM_NODES) <= set(nodes)
    for node_id in DIALOGUE_CURRICULUM_NODES:
        node = nodes[node_id]
        assert node["domain"] in {"conversation", "instruction"}
        assert node["target_mastery"] == 0.82
        assert "mastery" not in node
        assert "status" not in node


def test_dialogue_training_examples_are_multi_turn_and_not_benchmark_copies():
    examples = build_dialogue_training_examples()
    rows = dialogue_training_rows()
    audit = dialogue_overlap_audit()

    assert {example.curriculum_node for example in examples} == set(DIALOGUE_CURRICULUM_NODES)
    assert any(example.conversation_history for example in examples)
    assert all(example.current_user_turn for example in examples)
    assert all(example.expected_assistant_response for example in examples)
    assert all(example.provenance["source"] == "internal_dialogue_curriculum" for example in examples)
    assert all("Historial de conversacion" in row["user"] for row in rows)
    assert all(row["provenance"]["representation"] == "multi_turn_history_current_turn_expected_response" for row in rows)
    assert audit["passed"] is True
    assert audit["exact_overlaps"] == []
    assert audit["similar_overlaps"] == []


def test_teacher_supports_dialogue_targets_and_parses_multi_turn_lessons():
    target = select_teacher_targets(node="conversation.reference_resolution")[0]
    assert target.dynamic_family == "dialogue_reference"

    payload = json.dumps({
        "lessons": [
            {
                "history": [
                    {"user": "Tengo plan.md y deuda.md para revisar.", "assistant": "Plan.md es el primero y deuda.md es el segundo."}
                ],
                "current_user_turn": "el segundo dejalo afuera",
                "expected_behavior": "Resolver que el segundo archivo es deuda.md y excluirlo.",
                "expected_assistant_response": "El segundo es deuda.md; lo dejo afuera del plan.",
            }
        ]
    })

    rows = parse_teacher_lessons(payload, target)

    assert len(rows) == 1
    row = rows[0]
    assert row["curriculum_node"] == "conversation.reference_resolution"
    assert row["dynamic_family"] == "dialogue_reference"
    assert row["dialogue_training_example"]["conversation_history"]
    assert "Historial de conversacion" in row["dialogue_training_example"]["prompt"]


def test_verified_experience_rows_preserve_dialogue_representation():
    target = TeacherTarget("conversation.correction", "dialogue_correction", "User corrections")
    payload = json.dumps({
        "lessons": [
            {
                "history": [
                    {"user": "Copia los csv y los md.", "assistant": "Voy a incluir csv y md."}
                ],
                "current_user_turn": "md no, solo csv",
                "expected_behavior": "Aplicar la correccion y excluir md.",
                "expected_assistant_response": "Corregido: excluyo md y dejo solo csv.",
            }
        ]
    })
    lesson = parse_teacher_lessons(payload, target)[0]
    exp = {
        "id": 7,
        "task": lesson["task"],
        "context": json.dumps({
            "curriculum_node": lesson["curriculum_node"],
            "dynamic_family": lesson["dynamic_family"],
            "source": "ollama_teacher",
            "dialogue_training_example": lesson["dialogue_training_example"],
        }),
        "actions": json.dumps([]),
        "result": lesson["result"],
        "lesson": lesson["lesson"],
        "quality": 0.9,
    }

    rows, ids = build_verified_experience_rows([exp], {"curriculum_node": "conversation.correction"})

    assert ids == [7]
    assert len(rows) == 1
    assert rows[0]["source"] == "verified_experience"
    assert rows[0]["skill"] == "dialogue_curriculum:correction"
    assert "Historial de conversacion" in rows[0]["user"]
    assert rows[0]["provenance"]["representation"] == "multi_turn_history_current_turn_expected_response"


def test_brain_dialogue_benchmark_scores_brain_only_without_dialogue_act_runtime():
    def fake_generator(current, history):
        text = current.lower()
        if "agrego" in text:
            return "En una lista de Python podes usar append para agregar otro dato."
        if "nueva" in text:
            return "En Git conviene crear una rama para probar un cambio o feature sin tocar la principal."
        if "segundo" in text:
            return "El segundo es tarea.md; lo dejo pendiente para despues."
        if "json" in text:
            return "Corregido: no incluyo json; dejo solo txt."
        if "hacelo" in text:
            return "Necesito que me digas cual es ese archivo o ruta concreta."
        if "simple" in text:
            return "Un endpoint es una entrada simple de un servicio para recibir pedidos."
        if "nivel" in text:
            return "Un nivel mas: una variable puede tener alcance; ejemplo dentro de una funcion."
        if "kubernetes" in text:
            return "Cambio a Kubernetes: coordina contenedores dentro de un cluster."
        if "dos pasos" in text:
            return "1. Crea una clase Java pequena. 2. Instanciala y usa un metodo."
        return "Necesito el nombre de que archivo queres que lea."

    report = run_brain_dialogue_benchmark(
        generator=fake_generator,
        model_info={"model_version": "fake", "model_status": "test", "device": "none"},
        include_system_assisted=False,
        save=False,
    )

    brain = report["brain_dialogue_baseline"]
    assert brain["available"] is True
    assert brain["overall_brain_dialogue_score"] >= 0.9
    assert set([case.skill for case in build_brain_dialogue_cases()]) <= set(brain["score_by_skill"])
    assert brain["unsupported_context_invention_rate"] == 0
    assert report["system_assisted_dialogue"] is None
    assert report["overlap_audit"]["passed"] is True
    assert report["overlap_audit"]["brain_dialogue_exam"]["passed"] is True


def test_brain_dialogue_benchmark_cli_is_registered():
    args = build_parser().parse_args(["brain-dialogue-benchmark"])
    assert args.func.__name__ == "command_brain_dialogue_benchmark"

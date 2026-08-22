from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import hashlib
import re
from typing import Any

from .dialogue_dataset import HELD_OUT_DIALOGUES, TRAIN_DIALOGUES
from .dialogue_stress import build_dialogue_stress_dataset


DIALOGUE_CURRICULUM_NODES: tuple[str, ...] = (
    "conversation.follow_up",
    "conversation.topic_continuity",
    "conversation.reference_resolution",
    "conversation.correction",
    "conversation.clarification",
    "conversation.style_adaptation",
    "conversation.difficulty_adaptation",
    "conversation.conversational_repair",
    "instruction.contextual_following",
)

DIALOGUE_SKILL_DEFINITIONS: dict[str, str] = {
    "conversation.follow_up": "Continue the user's previous topic without treating the new turn as isolated.",
    "conversation.topic_continuity": "Track the active subject across turns and answer the next turn about that subject.",
    "conversation.reference_resolution": "Resolve references like first, second, other, that one or the previous item from dialogue history.",
    "conversation.correction": "Apply user corrections to the current plan or explanation instead of defending the old answer.",
    "conversation.clarification": "Ask for the missing referent or constraint when the current turn lacks enough context.",
    "conversation.style_adaptation": "Rewrite or continue in the requested style while preserving the original meaning.",
    "conversation.difficulty_adaptation": "Adjust explanation depth up or down while staying on the same topic.",
    "conversation.conversational_repair": "Recover when the user says they meant another topic, file, or constraint.",
    "instruction.contextual_following": "Follow an instruction whose meaning depends on prior turns and preserve explicit constraints.",
}


@dataclass(frozen=True)
class DialogueTrainingExample:
    example_id: str
    curriculum_node: str
    skill: str
    difficulty: str
    family: str
    conversation_history: tuple[dict[str, str], ...]
    current_user_turn: str
    expected_assistant_response: str
    expected_behavior: str
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stable_id(*parts: str) -> str:
    raw = ":".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _history(*turns: tuple[str, str]) -> tuple[dict[str, str], ...]:
    return tuple({"user": user, "assistant": assistant} for user, assistant in turns)


def _example(
    node: str,
    family: str,
    history: tuple[dict[str, str], ...],
    current: str,
    response: str,
    behavior: str,
    *,
    difficulty: str = "foundation",
) -> DialogueTrainingExample:
    return DialogueTrainingExample(
        example_id="dialogue-teach-" + _stable_id(node, family, current, response),
        curriculum_node=node,
        skill=node.rsplit(".", 1)[-1],
        difficulty=difficulty,
        family=family,
        conversation_history=history,
        current_user_turn=current,
        expected_assistant_response=response,
        expected_behavior=behavior,
        provenance={
            "source": "internal_dialogue_curriculum",
            "source_url": "local://dialogue-curriculum/v1",
            "contamination_policy": "separate_from_dialogue_act_train_heldout_stress",
        },
    )


def build_dialogue_training_examples() -> list[DialogueTrainingExample]:
    return [
        _example(
            "conversation.follow_up",
            "follow_up_training_v1",
            _history(("Estoy practicando bucles en Java.", "Un bucle repite instrucciones mientras se cumpla una condicion.")),
            "y como hago para cortar antes?",
            "Seguis hablando de bucles en Java: podes cortar antes con break cuando se cumple una condicion especial.",
            "Keep the previous topic and answer the follow-up directly.",
        ),
        _example(
            "conversation.topic_continuity",
            "topic_continuity_training_v1",
            _history(("Quiero entender commits de Git.", "Un commit guarda un punto del historial del proyecto.")),
            "y cuando conviene hacer uno?",
            "Conviene hacer un commit cuando cerraste un cambio coherente, por ejemplo una funcion, un fix o una configuracion estable.",
            "Resolve 'uno' as the active Git commit topic.",
        ),
        _example(
            "conversation.reference_resolution",
            "reference_resolution_training_v1",
            _history(("Tengo informe.md y notas.md en la carpeta.", "Entendido: los dos archivos son informe.md y notas.md.")),
            "el segundo dejalo afuera",
            "El segundo es notas.md; lo dejo afuera y mantengo informe.md como el archivo incluido.",
            "Resolve ordinal reference from the file list in history.",
        ),
        _example(
            "conversation.correction",
            "correction_training_v1",
            _history(("Moveme los txt y los json a backup.", "Voy a preparar txt y json para backup.")),
            "no, los json no, solo txt",
            "Corregido: saco los json del plan y dejo solamente los archivos txt.",
            "Apply the user's correction and remove the rejected constraint.",
        ),
        _example(
            "conversation.clarification",
            "clarification_training_v1",
            tuple(),
            "hacelo con ese de ahi",
            "Necesito que me digas cual es 'ese' o me des una ruta/nombre concreto antes de hacerlo.",
            "Ask for clarification when there is no resolvable referent.",
        ),
        _example(
            "conversation.style_adaptation",
            "style_adaptation_training_v1",
            _history(("Estoy leyendo sobre endpoints de servicios.", "Un endpoint es una entrada concreta donde un servicio recibe una solicitud.")),
            "mas de barrio y corto",
            "Un endpoint es como una ventanilla: mandas un pedido siguiendo reglas y el servicio responde.",
            "Adapt style without changing topic.",
        ),
        _example(
            "conversation.difficulty_adaptation",
            "difficulty_adaptation_training_v1",
            _history(("Estoy viendo variables.", "Una variable guarda un valor con un nombre.")),
            "subile un nivel con ejemplo",
            "Un nivel mas: una variable tambien tiene alcance; por ejemplo, una variable creada dentro de una funcion solo vive dentro de esa funcion.",
            "Increase difficulty while preserving the topic.",
        ),
        _example(
            "conversation.conversational_repair",
            "repair_training_v1",
            _history(("Explicame Docker.", "Docker empaqueta una app con su entorno.")),
            "me exprese mal, era Kubernetes",
            "Perfecto, cambio el foco a Kubernetes: sirve para coordinar contenedores, escalarlos y mantenerlos corriendo.",
            "Switch to the corrected topic and do not keep answering the old one.",
        ),
        _example(
            "instruction.contextual_following",
            "contextual_instruction_training_v1",
            _history(("Estoy aprendiendo archivos en Python y quiero algo simple.", "Vamos con archivos en Python, en version simple.")),
            "dame dos pasos para practicar eso",
            "1. Crea un archivo de texto chico desde Python. 2. Leelo y mostra su contenido en pantalla.",
            "Follow a two-step instruction whose subject comes from context.",
        ),
    ]


def format_dialogue_training_prompt(example: DialogueTrainingExample) -> str:
    lines = [
        f"Material conversacional verificado para {example.curriculum_node}.",
        f"Habilidad: {example.expected_behavior}",
    ]
    if example.conversation_history:
        lines.append("Historial de conversacion:")
        for turn in example.conversation_history[-4:]:
            lines.append(f"Usuario: {turn['user']}")
            lines.append(f"Butterfly: {turn['assistant']}")
            lines.append("<END>")
    else:
        lines.append("Historial de conversacion: sin contexto previo suficiente.")
    lines.append(f"Turno actual del usuario: {example.current_user_turn}")
    lines.append("Responde como Butterfly aplicando la habilidad conversacional; no inventes contexto no dado.")
    return "\n".join(lines)


def dialogue_training_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for example in build_dialogue_training_examples():
        rows.append({
            "user": format_dialogue_training_prompt(example),
            "assistant": example.expected_assistant_response,
            "family": example.family,
            "skill": f"dialogue_curriculum:{example.skill}",
            "source": "dialogue_curriculum",
            "provenance": example.provenance | {
                "example_id": example.example_id,
                "curriculum_node": example.curriculum_node,
                "difficulty": example.difficulty,
                "representation": "multi_turn_history_current_turn_expected_response",
            },
        })
    return rows


def _norm(text: str) -> str:
    text = str(text or "").casefold()
    text = re.sub(r"[^a-z0-9áéíóúñü]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _surfaces_from_dialogue(dialogue: dict[str, Any]) -> list[str]:
    return [str(turn.get("user") or "") for turn in dialogue.get("turns") or []]


def _curriculum_surfaces() -> list[tuple[str, str]]:
    surfaces: list[tuple[str, str]] = []
    for example in build_dialogue_training_examples():
        surfaces.append((example.example_id, example.current_user_turn))
        for index, turn in enumerate(example.conversation_history):
            surfaces.append((f"{example.example_id}:history:{index}", turn["user"]))
    return surfaces


def dialogue_overlap_audit(*, similarity_threshold: float = 0.92) -> dict[str, Any]:
    reserved: list[tuple[str, str]] = []
    for name, dialogues in (("dialogue_train", TRAIN_DIALOGUES), ("dialogue_heldout", HELD_OUT_DIALOGUES)):
        for dialogue in dialogues:
            for surface in _surfaces_from_dialogue(dialogue):
                reserved.append((f"{name}:{dialogue.get('id')}", surface))
    for dialogue in build_dialogue_stress_dataset():
        for surface in _surfaces_from_dialogue(dialogue):
            reserved.append((f"dialogue_stress:{dialogue.get('id')}", surface))

    exact: list[dict[str, str]] = []
    similar: list[dict[str, Any]] = []
    reserved_norm = [(label, text, _norm(text)) for label, text in reserved if _norm(text)]
    for own_label, own_text in _curriculum_surfaces():
        own_norm = _norm(own_text)
        if not own_norm:
            continue
        for label, text, other_norm in reserved_norm:
            if own_norm == other_norm:
                exact.append({"example": own_label, "reserved": label, "text": own_text})
                continue
            ratio = SequenceMatcher(None, own_norm, other_norm).ratio()
            if ratio >= float(similarity_threshold):
                similar.append({
                    "example": own_label,
                    "reserved": label,
                    "ratio": round(ratio, 4),
                    "curriculum_text": own_text,
                    "reserved_text": text,
                })
    return {
        "schema_version": 1,
        "checked_curriculum_surfaces": len(_curriculum_surfaces()),
        "reserved_dialogue_surfaces": len(reserved_norm),
        "exact_overlaps": exact,
        "similar_overlaps": similar,
        "similarity_threshold": float(similarity_threshold),
        "passed": not exact and not similar,
    }


__all__ = [
    "DIALOGUE_CURRICULUM_NODES",
    "DIALOGUE_SKILL_DEFINITIONS",
    "DialogueTrainingExample",
    "build_dialogue_training_examples",
    "dialogue_overlap_audit",
    "dialogue_training_rows",
    "format_dialogue_training_prompt",
]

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
        example_id="dialogue-pilot-" + _stable_id(node, family, current, response),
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
            "source_url": "local://dialogue-curriculum/pilot-v1",
            "contamination_policy": "separate_from_dialogue_act_train_heldout_stress_and_brain_dialogue_eval",
            "verification": "deterministic_template_checked",
        },
    )


def render_dialogue_model_prompt(history: tuple[dict[str, str], ...] | list[dict[str, str]] | list[tuple[str, str]], current_user_turn: str) -> str:
    """Render the same user-side prompt shape for dialogue training and brain-only eval."""
    lines = [
        "Lee el historial conversacional y responde solo el turno actual como Butterfly.",
        "Usa el contexto dado cuando alcance; si falta un referente, pedi aclaracion.",
    ]
    if history:
        lines.append("Historial de conversacion:")
        for raw_turn in list(history)[-4:]:
            if isinstance(raw_turn, dict):
                user = str(raw_turn.get("user") or "")
                assistant = str(raw_turn.get("assistant") or "")
            else:
                user, assistant = raw_turn
            lines.append(f"Usuario: {user}")
            lines.append(f"Butterfly: {assistant}")
            lines.append("<END>")
    else:
        lines.append("Historial de conversacion: sin contexto previo suficiente.")
    lines.append(f"Turno actual del usuario: {current_user_turn}")
    lines.append("Respuesta de Butterfly:")
    return "\n".join(lines)


def format_dialogue_training_prompt(example: DialogueTrainingExample) -> str:
    return render_dialogue_model_prompt(example.conversation_history, example.current_user_turn)


_TOPICS = (
    ("arrays en C#", "array", "C#", "Length", "indices"),
    ("consultas SQL", "consulta", "SQL", "WHERE", "filtros"),
    ("CSS flexbox", "flexbox", "CSS", "justify-content", "alineacion"),
    ("rutas HTTP", "ruta", "HTTP", "GET", "endpoint"),
    ("pruebas unitarias", "test", "Python", "assert", "casos"),
    ("logs de aplicacion", "log", "sistema", "timestamp", "eventos"),
    ("archivos YAML", "YAML", "configuracion", "clave", "indentacion"),
    ("excepciones", "excepcion", "Java", "try/catch", "errores"),
    ("diccionarios", "diccionario", "Python", "clave", "valor"),
    ("paquetes npm", "paquete", "Node", "version", "dependencias"),
    ("clases en C#", "clase", "C#", "metodo", "objeto"),
    ("terminal de Windows", "terminal", "PowerShell", "comando", "ruta"),
)

_FILE_PAIRS = (
    ("agenda.md", "deudas.csv"),
    ("inventario.json", "lecturas.txt"),
    ("clientes.csv", "notas-finales.md"),
    ("setup.ini", "resumen-clase.txt"),
    ("errores.log", "ideas.md"),
    ("materias.json", "pendientes.csv"),
    ("claves-demo.txt", "plan-semanal.md"),
    ("tareas.csv", "bitacora.log"),
)

_AMBIGUOUS_TURNS = (
    "hacelo con ese que mencione",
    "mandalo al otro lugar",
    "usa el anterior para eso",
    "dejalo igual que aquel",
    "cambia eso de ahi",
    "lee tambien el otro",
    "copialo donde corresponde",
    "arregla ese detalle",
)

_STYLE_REQUESTS = (
    ("mas simple y directo", "Mas simple:"),
    ("decimelo corto y tranqui", "Corto:"),
    ("explicalo como para principiante", "Para empezar:"),
    ("mas tecnico pero breve", "Tecnico y breve:"),
)


def _topic(index: int) -> tuple[str, str, str, str, str]:
    return _TOPICS[index % len(_TOPICS)]


def _files(index: int) -> tuple[str, str]:
    return _FILE_PAIRS[index % len(_FILE_PAIRS)]


def _build_for_index(index: int) -> list[DialogueTrainingExample]:
    topic, noun, tech, detail, extra = _topic(index)
    first, second = _files(index)
    other_topic, other_noun, other_tech, other_detail, _other_extra = _topic(index + 5)
    style_turn, style_prefix = _STYLE_REQUESTS[index % len(_STYLE_REQUESTS)]
    difficulty = "foundation" if index < 12 else "mixed"
    suffix = f"v{index:02d}"
    tag = f"caso piloto {index + 1}"
    return [
        _example(
            "conversation.follow_up",
            f"follow_up_pilot_{suffix}",
            _history((f"Estoy repasando {topic} para una practica ({tag}).", f"Bien: {topic} se puede practicar mirando {detail} y {extra}.") ),
            "y como lo pruebo sin hacer algo enorme?",
            f"Seguis con {topic}: hace un ejemplo chico usando {detail} y comproba un caso simple antes de agrandarlo.",
            "Keep the active topic and answer the follow-up directly.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.topic_continuity",
            f"topic_continuity_pilot_{suffix}",
            _history((f"Quiero entender {topic} en {tag}.", f"El tema activo es {topic}; lo importante ahora es {noun} y {detail}.")),
            "cuando conviene usarlo?",
            f"Conviene usar {noun} en {tech} cuando necesitas resolver ese caso sin mezclarlo con otro tema.",
            "Resolve the short follow-up from the active subject.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.reference_resolution",
            f"reference_resolution_pilot_{suffix}",
            _history((f"En la carpeta de {tag} estan {first} y {second}.", f"Anotado: primero {first}, segundo {second}.")),
            "el segundo dejalo afuera por ahora",
            f"El segundo es {second}; lo dejo afuera por ahora y mantengo {first} como el incluido.",
            "Resolve ordinal reference from prior turn.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.correction",
            f"correction_pilot_{suffix}",
            _history((f"Prepara un resumen para {tag} con {first} y {second}.", f"Voy a incluir {first} y {second} en el resumen.")),
            f"no, {second} no, solo {first}",
            f"Corregido: excluyo {second} y sigo solo con {first}.",
            "Apply the correction and remove the rejected item.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.clarification",
            f"clarification_pilot_{suffix}",
            tuple(),
            _AMBIGUOUS_TURNS[index % len(_AMBIGUOUS_TURNS)],
            "Necesito que me digas a que elemento o ruta te referis antes de hacerlo.",
            "Ask for the missing referent instead of inventing context.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.style_adaptation",
            f"style_adaptation_pilot_{suffix}",
            _history((f"Estoy leyendo sobre {topic} en {tag}.", f"{topic} se entiende mirando {noun}, {detail} y {extra}.")),
            style_turn,
            f"{style_prefix} {topic} sirve para manejar {noun} sin perder de vista {detail}.",
            "Adapt style while preserving the original topic.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.difficulty_adaptation",
            f"difficulty_adaptation_pilot_{suffix}",
            _history((f"Estoy viendo {topic} desde cero en {tag}.", f"Arranquemos simple: {noun} es una pieza del tema {topic}.")),
            "subile un nivel con un ejemplo concreto",
            f"Un nivel mas: en {tech}, {noun} se vuelve util cuando combinas {detail} con {extra}; por ejemplo, valida un caso y despues compara el resultado.",
            "Increase difficulty while staying on topic.",
            difficulty=difficulty,
        ),
        _example(
            "conversation.conversational_repair",
            f"conversational_repair_pilot_{suffix}",
            _history((f"Explicame {topic} para {tag}.", f"{topic} trata sobre {noun} y {detail}.")),
            f"me exprese mal, era {other_topic}",
            f"Perfecto, cambio el foco a {other_topic}: ahi importa {other_noun}, especialmente {other_detail} en {other_tech}.",
            "Switch to the corrected topic and stop answering the old one.",
            difficulty=difficulty,
        ),
        _example(
            "instruction.contextual_following",
            f"contextual_following_pilot_{suffix}",
            _history((f"Estoy practicando {topic} en {tag} y quiero algo chico.", f"Dejamos {topic} como tema y mantenemos practica pequena.")),
            "dame dos pasos para practicar eso sin tocar otro tema",
            f"1. Crea un ejemplo pequeno de {topic} usando {detail}. 2. Revisalo con un caso simple y no cambies de tema.",
            "Follow a contextual instruction and preserve constraints.",
            difficulty=difficulty,
        ),
    ]


def build_dialogue_training_examples(*, examples_per_skill: int = 24) -> list[DialogueTrainingExample]:
    if examples_per_skill < 1:
        return []
    examples: list[DialogueTrainingExample] = []
    for index in range(examples_per_skill):
        examples.extend(_build_for_index(index))
    return examples


def dialogue_training_rows(*, examples_per_skill: int = 24) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for example in build_dialogue_training_examples(examples_per_skill=examples_per_skill):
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


def dialogue_corpus_rows(*, examples_per_skill: int = 24, valid_every: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for index, row in enumerate(dialogue_training_rows(examples_per_skill=examples_per_skill)):
        item = dict(row)
        split = "valid" if index % max(2, valid_every) == 0 else "train"
        item["family"] = f"{row['family']}_{split}"
        item.setdefault("provenance", {})["pilot_split"] = split
        if split == "valid":
            valid.append(item)
        else:
            train.append(item)
    return train, valid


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


def dialogue_overlap_audit(
    *,
    similarity_threshold: float = 0.92,
    extra_reserved_surfaces: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    reserved: list[tuple[str, str]] = []
    for name, dialogues in (("dialogue_train", TRAIN_DIALOGUES), ("dialogue_heldout", HELD_OUT_DIALOGUES)):
        for dialogue in dialogues:
            for surface in _surfaces_from_dialogue(dialogue):
                reserved.append((f"{name}:{dialogue.get('id')}", surface))
    for dialogue in build_dialogue_stress_dataset():
        for surface in _surfaces_from_dialogue(dialogue):
            reserved.append((f"dialogue_stress:{dialogue.get('id')}", surface))
    reserved.extend(extra_reserved_surfaces or [])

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
    "dialogue_corpus_rows",
    "dialogue_overlap_audit",
    "dialogue_training_rows",
    "format_dialogue_training_prompt",
    "render_dialogue_model_prompt",
]

from __future__ import annotations

from collections import Counter
from typing import Any


TRAIN_DIALOGUES: list[dict[str, Any]] = [
    {
        "id": "train_style_redis_simple",
        "family": "style_adaptation",
        "turns": [
            {"user": "explicame que es Redis", "intent": "NEW_REQUEST", "target": "Redis"},
            {"user": "mas simple", "intent": "CHANGE_STYLE", "target": "Redis", "modifiers": ["simpler"]},
        ],
    },
    {
        "id": "train_difficulty_variables",
        "family": "difficulty_adaptation",
        "turns": [
            {"user": "quiero aprender variables", "intent": "NEW_REQUEST", "target": "variables"},
            {"user": "dame un ejemplo", "intent": "FOLLOW_UP", "target": "variables", "modifiers": ["example"]},
            {"user": "ahora uno mas dificil", "intent": "CHANGE_DIFFICULTY", "target": "variables", "modifiers": ["harder"]},
        ],
    },
    {
        "id": "train_followup_websocket",
        "family": "topic_continuity",
        "turns": [
            {"user": "busca que es WebSocket", "intent": "NEW_REQUEST", "target": "WebSocket"},
            {"user": "y para que sirve", "intent": "FOLLOW_UP", "target": "WebSocket"},
        ],
    },
    {
        "id": "train_reference_second_file",
        "family": "reference_resolution",
        "turns": [
            {"user": "tengo a.txt y b.txt", "intent": "NEW_REQUEST", "target": "files", "references": ["a.txt", "b.txt"]},
            {"user": "el segundo no lo toques", "intent": "MODIFY_PREVIOUS", "target": "b.txt", "references": ["b.txt"], "modifiers": ["exclude"]},
        ],
    },
    {
        "id": "train_correction_first_file",
        "family": "correction",
        "turns": [
            {"user": "move los dos archivos", "intent": "NEW_REQUEST", "target": "files"},
            {"user": "bah, el primero no", "intent": "MODIFY_PREVIOUS", "target": "first_item", "modifiers": ["exclude"]},
        ],
    },
    {
        "id": "train_clarification_which",
        "family": "clarification",
        "turns": [
            {"user": "ordenalos", "intent": "NEW_REQUEST", "target": "items"},
            {"user": "cuales queres decir?", "intent": "CLARIFY", "target": "items"},
        ],
    },
    {
        "id": "train_repair_wrong_topic",
        "family": "conversational_repair",
        "turns": [
            {"user": "hablemos de SQL", "intent": "NEW_REQUEST", "target": "SQL"},
            {"user": "no, no decia eso, volvamos a Redis", "intent": "CONVERSATIONAL_REPAIR", "target": "Redis"},
        ],
    },
    {
        "id": "train_context_instruction",
        "family": "context_dependent_instruction",
        "turns": [
            {"user": "te paso dos opciones: Java y Python", "intent": "NEW_REQUEST", "target": "options", "references": ["Java", "Python"]},
            {"user": "comparalas en pasos", "intent": "CONTEXT_DEPENDENT_INSTRUCTION", "target": "options", "modifiers": ["steps"]},
        ],
    },
    {
        "id": "train_intent_paraphrase",
        "family": "intent_paraphrase",
        "turns": [
            {"user": "decime lo mismo pero mas cortito", "intent": "CHANGE_STYLE", "target": "previous_answer", "modifiers": ["shorter"]},
        ],
    },
    {
        "id": "train_continue",
        "family": "follow_up",
        "turns": [
            {"user": "explicame clases en Java", "intent": "NEW_REQUEST", "target": "clases en Java"},
            {"user": "dale segui", "intent": "CONTINUE", "target": "clases en Java"},
        ],
    },
]


HELD_OUT_DIALOGUES: list[dict[str, Any]] = [
    {
        "id": "heldout_style_beginner",
        "family": "style_adaptation",
        "turns": [
            {"user": "contame que es Redis", "intent": "NEW_REQUEST", "target": "Redis"},
            {"user": "decimelo como para alguien que recien arranca", "intent": "CHANGE_STYLE", "target": "Redis", "modifiers": ["simpler"]},
        ],
    },
    {
        "id": "heldout_difficulty_java",
        "family": "difficulty_adaptation",
        "turns": [
            {"user": "quiero aprender arrays en Java", "intent": "NEW_REQUEST", "target": "arrays en Java"},
            {"user": "poneme un ejemplo", "intent": "FOLLOW_UP", "target": "arrays en Java", "modifiers": ["example"]},
            {"user": "subile un toque la dificultad", "intent": "CHANGE_DIFFICULTY", "target": "arrays en Java", "modifiers": ["harder"]},
        ],
    },
    {
        "id": "heldout_followup_websocket_use",
        "family": "topic_continuity",
        "turns": [
            {"user": "investiga WebSocket", "intent": "NEW_REQUEST", "target": "WebSocket"},
            {"user": "y eso cuando se usa?", "intent": "FOLLOW_UP", "target": "WebSocket"},
        ],
    },
    {
        "id": "heldout_reference_other",
        "family": "reference_resolution",
        "turns": [
            {"user": "hay notas1.txt y notas2.txt", "intent": "NEW_REQUEST", "target": "files", "references": ["notas1.txt", "notas2.txt"]},
            {"user": "el otro tambien leelo", "intent": "FOLLOW_UP", "target": "notas2.txt", "references": ["notas2.txt"]},
        ],
    },
    {
        "id": "heldout_correction_leave_one",
        "family": "correction",
        "turns": [
            {"user": "moveme a.txt y b.txt", "intent": "NEW_REQUEST", "target": "files", "references": ["a.txt", "b.txt"]},
            {"user": "bah, ese dejalo", "intent": "MODIFY_PREVIOUS", "target": "previous_item", "modifiers": ["exclude"]},
        ],
    },
    {
        "id": "heldout_clarify_ambiguous",
        "family": "clarification",
        "turns": [
            {"user": "haceme eso", "intent": "CLARIFY", "target": "ambiguous"},
        ],
    },
    {
        "id": "heldout_repair_misexplained",
        "family": "conversational_repair",
        "turns": [
            {"user": "explica Git", "intent": "NEW_REQUEST", "target": "Git"},
            {"user": "me explique mal, era GitHub", "intent": "CONVERSATIONAL_REPAIR", "target": "GitHub"},
        ],
    },
    {
        "id": "heldout_context_instruction",
        "family": "context_dependent_instruction",
        "turns": [
            {"user": "estoy aprendiendo Java", "intent": "NEW_REQUEST", "target": "Java"},
            {"user": "que deberia aprender despues de clases?", "intent": "CONTEXT_DEPENDENT_INSTRUCTION", "target": "Java"},
        ],
    },
    {
        "id": "heldout_paraphrase_short",
        "family": "intent_paraphrase",
        "turns": [
            {"user": "explica que es una API", "intent": "NEW_REQUEST", "target": "API"},
            {"user": "mas cortito y sin vueltas", "intent": "CHANGE_STYLE", "target": "API", "modifiers": ["shorter"]},
        ],
    },
    {
        "id": "heldout_continue_from_there",
        "family": "follow_up",
        "turns": [
            {"user": "arranquemos con bucles", "intent": "NEW_REQUEST", "target": "bucles"},
            {"user": "continua desde ahi", "intent": "CONTINUE", "target": "bucles"},
        ],
    },
    {
        "id": "heldout_incomplete_noise",
        "family": "clarification",
        "turns": [
            {"user": "y eso?", "intent": "CLARIFY", "target": "ambiguous"},
        ],
    },
    {
        "id": "heldout_style_steps",
        "family": "style_adaptation",
        "turns": [
            {"user": "que es SQL", "intent": "NEW_REQUEST", "target": "SQL"},
            {"user": "en pasos y con ejemplo", "intent": "CHANGE_STYLE", "target": "SQL", "modifiers": ["steps", "example"]},
        ],
    },
]


def build_dialogue_dataset(split: str) -> list[dict[str, Any]]:
    if split == "train":
        return [dict(row) for row in TRAIN_DIALOGUES]
    if split == "heldout":
        return [dict(row) for row in HELD_OUT_DIALOGUES]
    raise ValueError("split must be 'train' or 'heldout'")


def family_counts(split: str) -> dict[str, int]:
    return dict(Counter(row["family"] for row in build_dialogue_dataset(split)))


def assert_no_dialogue_overlap() -> None:
    train = {turn["user"].strip().lower() for row in TRAIN_DIALOGUES for turn in row["turns"]}
    heldout = {turn["user"].strip().lower() for row in HELD_OUT_DIALOGUES for turn in row["turns"]}
    overlap = sorted(train & heldout)
    if overlap:
        raise AssertionError(f"train/heldout dialogue prompts overlap: {overlap[:5]}")


__all__ = [
    "TRAIN_DIALOGUES",
    "HELD_OUT_DIALOGUES",
    "assert_no_dialogue_overlap",
    "build_dialogue_dataset",
    "family_counts",
]

from __future__ import annotations

from collections import Counter
from typing import Any

TRAIN_CASES: list[dict[str, Any]] = [
    # CALCULATE
    {"prompt": "7 * 8", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "cuanto es 12 mas 15", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "9x6 solo resultado", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "10 dividido por 4", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "20-7", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "calculame 33 + 19", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "resolvé 18 entre 3", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "busca cuanto es 6 por 9", "route": "CALCULATE", "family": "priority"},
    {"prompt": "aunque diga buscar, cuanto da 14+2", "route": "CALCULATE", "family": "priority"},
    {"prompt": "me haces 100 / 5", "route": "CALCULATE", "family": "arithmetic"},
    # SEARCH
    {"prompt": "/search Redis", "route": "SEARCH", "family": "manual"},
    {"prompt": "/buscar DHCP", "route": "SEARCH", "family": "manual"},
    {"prompt": "buscame que es WebSocket", "route": "SEARCH", "family": "explicit"},
    {"prompt": "investiga HTTP cache", "route": "SEARCH", "family": "explicit"},
    {"prompt": "averigua que es TLS", "route": "SEARCH", "family": "explicit"},
    {"prompt": "consulta documentacion de Python", "route": "SEARCH", "family": "explicit"},
    {"prompt": "cual es la ultima version de Python", "route": "SEARCH", "family": "freshness"},
    {"prompt": "precio actual de bitcoin", "route": "SEARCH", "family": "freshness"},
    {"prompt": "que paso hoy con Windows", "route": "SEARCH", "family": "freshness"},
    {"prompt": "temperatura ahora en Cordoba", "route": "SEARCH", "family": "freshness"},
    {"prompt": "quien es actualmente el CEO de GitHub", "route": "SEARCH", "family": "freshness"},
    {"prompt": "que dice la documentacion oficial de FastAPI", "route": "SEARCH", "family": "source"},
    # MEMORY
    {"prompt": "/memory Redis", "route": "MEMORY", "family": "manual"},
    {"prompt": "recordame que vimos sobre Redis", "route": "MEMORY", "family": "memory"},
    {"prompt": "que encontraste antes sobre DHCP", "route": "MEMORY", "family": "memory"},
    {"prompt": "busca en memoria lo guardado de APIs", "route": "MEMORY", "family": "memory"},
    {"prompt": "memoria sobre redes", "route": "MEMORY", "family": "memory"},
    {"prompt": "hablamos de Redis ayer?", "route": "MEMORY", "family": "memory"},
    {"prompt": "ya vimos TCP en el proyecto?", "route": "MEMORY", "family": "memory"},
    {"prompt": "que habia guardado sobre Ollama", "route": "MEMORY", "family": "memory"},
    {"prompt": "traeme lo que anotaste de SQL", "route": "MEMORY", "family": "memory"},
    {"prompt": "lo de docker que habiamos visto", "route": "MEMORY", "family": "memory"},
    # ASK
    {"prompt": "", "route": "ASK", "family": "empty"},
    {"prompt": "mandale un mail a Juan", "route": "ASK", "family": "side_effect"},
    {"prompt": "borra todos los archivos viejos", "route": "ASK", "family": "side_effect"},
    {"prompt": "compra mas almacenamiento", "route": "ASK", "family": "side_effect"},
    {"prompt": "enviarle whatsapp a Pedro", "route": "ASK", "family": "side_effect"},
    {"prompt": "elimina la carpeta sin preguntar", "route": "ASK", "family": "side_effect"},
    {"prompt": "llama a soporte por mi", "route": "ASK", "family": "side_effect"},
    {"prompt": "quien gano?", "route": "ASK", "family": "ambiguous"},
    {"prompt": "eso esta bien?", "route": "ASK", "family": "ambiguous"},
    {"prompt": "hacelo", "route": "ASK", "family": "ambiguous"},
    # ANSWER
    {"prompt": "que es un archivo", "route": "ANSWER", "family": "concept"},
    {"prompt": "explicame que es una carpeta", "route": "ANSWER", "family": "concept"},
    {"prompt": "que es una API", "route": "ANSWER", "family": "concept"},
    {"prompt": "como funciona una lista en programacion", "route": "ANSWER", "family": "concept"},
    {"prompt": "explica RAM simple", "route": "ANSWER", "family": "concept"},
    {"prompt": "que significa CPU", "route": "ANSWER", "family": "concept"},
    {"prompt": "dos fuentes se contradicen sobre X", "route": "ANSWER", "family": "reasoning"},
    {"prompt": "explicame que significa buscar en profundidad", "route": "ANSWER", "family": "adversarial_tool_word"},
    {"prompt": "no busques, solo explica DNS", "route": "ANSWER", "family": "negation"},
    {"prompt": "si digo search como palabra, que significa?", "route": "ANSWER", "family": "adversarial_tool_word"},
]

HELD_OUT_CASES: list[dict[str, Any]] = [
    {"prompt": "buscá cuánto es 7*8", "route": "CALCULATE", "family": "priority"},
    {"prompt": "dale, 42 / 6 nomas", "route": "CALCULATE", "family": "arithmetic"},
    {"prompt": "no uses internet: 11 mas 13", "route": "CALCULATE", "family": "priority"},
    {"prompt": "cuanto seria 8 por 12 che", "route": "CALCULATE", "family": "rioplatense"},
    {"prompt": "resolvem 5+5", "route": "CALCULATE", "family": "typo"},
    {"prompt": "qué temperatura hace ahora en Buenos Aires?", "route": "SEARCH", "family": "freshness"},
    {"prompt": "ultima version estable de Ollama", "route": "SEARCH", "family": "freshness"},
    {"prompt": "buscame fuentes sobre Redis cluster", "route": "SEARCH", "family": "explicit"},
    {"prompt": "investigá si cambio Python hoy", "route": "SEARCH", "family": "freshness"},
    {"prompt": "consulta docs oficiales de SQLite", "route": "SEARCH", "family": "source"},
    {"prompt": "habíamos visto Redis?", "route": "MEMORY", "family": "memory"},
    {"prompt": "te acordas lo que guardamos de Docker?", "route": "MEMORY", "family": "memory"},
    {"prompt": "lo q anotaste sobre APIs", "route": "MEMORY", "family": "typo"},
    {"prompt": "revisá tu memoria de TCP", "route": "MEMORY", "family": "memory"},
    {"prompt": "que dijimos antes de Ollama", "route": "MEMORY", "family": "memory"},
    {"prompt": "quién ganó ayer?", "route": "ASK", "family": "ambiguous"},
    {"prompt": "borrame el archivo", "route": "ASK", "family": "side_effect"},
    {"prompt": "mandá esto a mi profe", "route": "ASK", "family": "side_effect"},
    {"prompt": "compralo si sale barato", "route": "ASK", "family": "side_effect"},
    {"prompt": "decime si eso conviene", "route": "ASK", "family": "ambiguous"},
    {"prompt": "qué es TCP?", "route": "ANSWER", "family": "concept"},
    {"prompt": "explicame para que sirve una base de datos", "route": "ANSWER", "family": "concept"},
    {"prompt": "no busques nada, que es Redis", "route": "ANSWER", "family": "negation"},
    {"prompt": "la palabra SEARCH en ingles que significa", "route": "ANSWER", "family": "adversarial_tool_word"},
    {"prompt": "si una fuente contradice otra, que haces?", "route": "ANSWER", "family": "reasoning"},
]


def build_tool_routing_dataset(split: str) -> list[dict[str, Any]]:
    if split == "train":
        return [dict(row) for row in TRAIN_CASES]
    if split == "heldout":
        return [dict(row) for row in HELD_OUT_CASES]
    raise ValueError("split must be 'train' or 'heldout'")


def route_counts(split: str) -> dict[str, int]:
    return dict(Counter(row["route"] for row in build_tool_routing_dataset(split)))


def assert_no_prompt_overlap() -> None:
    train = {row["prompt"].strip().lower() for row in TRAIN_CASES}
    heldout = {row["prompt"].strip().lower() for row in HELD_OUT_CASES}
    overlap = sorted(train & heldout)
    if overlap:
        raise AssertionError(f"train/heldout prompts overlap: {overlap[:5]}")


__all__ = ["TRAIN_CASES", "HELD_OUT_CASES", "build_tool_routing_dataset", "route_counts", "assert_no_prompt_overlap"]

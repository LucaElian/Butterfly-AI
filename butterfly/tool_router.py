from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import unicodedata
from typing import Any


@dataclass
class ToolRoute:
    route: str
    reason: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(text.lower())).strip()


def _looks_like_named_entity_question(raw: str, low: str) -> bool:
    if not re.match(r"^(?:que|quien)\s+(?:es|son|significa)\s+", low):
        return False
    if re.match(r"^(?:que|quien)\s+(?:es|son|significa)\s+(?:un|una|el|la|los|las)\s+", low):
        return False
    match = re.search(r"(?i)^(?:qu[eé]|qui[eé]n)\s+(?:es|son|significa)\s+(.+)$", raw.strip())
    if not match:
        return False
    topic = re.sub(r"[?¿!¡.,;:]+", " ", match.group(1)).strip()
    tokens = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_.-]+", topic)
    return any(token[:1].isupper() and token[1:].islower() for token in tokens)


def determine_tool_route(prompt: str, *, memory_available: bool = False) -> ToolRoute:
    raw = str(prompt or "").strip()
    low = _normalized(raw)
    if not raw:
        return ToolRoute("ASK", "empty_prompt", 1.0)

    arithmetic = re.search(r"\d+(?:[.,]\d+)?\s*(?:[+\-*/x×]|mas|menos|por|dividido por|entre)\s*\d+", low)
    if arithmetic and not re.search(r"\b(me crees|esta bien|es correcto|es verdad|dice|dijo|me dijeron)\b", low):
        return ToolRoute("CALCULATE", "arithmetic_expression", 0.98)

    if re.match(r"^/(?:search|buscar|investigar)\s+", raw, flags=re.I):
        return ToolRoute("SEARCH", "manual_search", 1.0)

    if re.match(r"^/(?:memory|memoria|recuerdo)\s+", raw, flags=re.I):
        return ToolRoute("MEMORY", "manual_memory", 1.0)
    if re.search(r"\b(recordame|que vimos|que encontraste antes|que encontramos|memoria|guardado)\b", low):
        return ToolRoute("MEMORY", "memory_requested", 0.94)

    if re.search(r"\b(actualmente|hoy|ahora|reciente|ultima version|version actual|version mas nueva|latest|precio actual|quien es actualmente)\b", low):
        return ToolRoute("SEARCH", "freshness_required", 0.92)

    if re.search(r"\b(mandale|envi(a|ale)|manda un mail|correo a|whatsapp|llama a|compra|borra|elimina)\b", low):
        return ToolRoute("ASK", "unsupported_or_side_effect_action", 0.86)

    if memory_available:
        return ToolRoute("MEMORY", "local_knowledge_available", 0.7)
    if re.match(r"^\s*(?:busca(?:me)?|investiga|averigua|consulta)\s+", raw, flags=re.I):
        return ToolRoute("SEARCH", "explicit_search", 0.95)
    if _looks_like_named_entity_question(raw, low):
        return ToolRoute("SEARCH", "named_entity_grounding", 0.78)
    return ToolRoute("ANSWER", "default_answer", 0.55)


__all__ = ["ToolRoute", "determine_tool_route"]
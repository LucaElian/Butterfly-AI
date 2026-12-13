from __future__ import annotations

import re
import unicodedata

from .tool_decision import ToolDecision, ToolRoute


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(text.lower())).strip()


def _decision(route: ToolRoute | str, reason: str, confidence: float) -> ToolDecision:
    return ToolDecision(route=ToolRoute(route), confidence=confidence, reason_code=reason, source="deterministic")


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


def deterministic_tool_decision(prompt: str, *, memory_available: bool = False) -> ToolDecision | None:
    raw = str(prompt or "").strip()
    low = _normalized(raw)
    if not raw:
        return _decision(ToolRoute.ASK, "empty_prompt", 1.0)

    percentage = re.search(r"\d+(?:[.,]\d+)?\s*%\s*(?:de|del|sobre)\s*\d+(?:[.,]\d+)?", low)
    if percentage and not re.search(r"\b(me crees|esta bien|es correcto|es verdad|dice|dijo|me dijeron)\b", low):
        return _decision(ToolRoute.CALCULATE, "percentage_expression", 0.98)
    arithmetic = re.search(r"\d+(?:[.,]\d+)?\s*(?:[+\-*/x×]|mas|menos|por|dividido por|entre)\s*\d+", low)
    if arithmetic and not re.search(r"\b(me crees|esta bien|es correcto|es verdad|dice|dijo|me dijeron)\b", low):
        return _decision(ToolRoute.CALCULATE, "arithmetic_expression", 0.98)
    if re.search(r"\d", low) and re.search(r"\b(haceme la cuenta|cuenta rapida|calcula|calculame|calculo|iva|multiplica|divide|suma|resta|restame|sacale)\b", low):
        return _decision(ToolRoute.CALCULATE, "calculation_intent", 0.9)

    if re.search(r"\b(no busques|sin buscar|no uses internet|no uses memoria|definime|como concepto|como verbo|memoria en computacion)\b", low):
        return _decision(ToolRoute.ANSWER, "explicit_offline_answer", 0.86)

    if re.match(r"^/(?:search|buscar|investigar)\s+", raw, flags=re.I):
        return _decision(ToolRoute.SEARCH, "manual_search", 1.0)

    if re.match(r"^/(?:memory|memoria|recuerdo)\s+", raw, flags=re.I):
        return _decision(ToolRoute.MEMORY, "manual_memory", 1.0)
    if re.search(r"\b(recordame|que vimos|lo que ya vimos|ya vimos|que encontraste antes|que encontramos|memoria sobre|recuerdo sobre|busca en memoria|busca en recuerdos|recuerdos|guardado|habiamos visto|hablamos de|dijimos antes|te acordas|no recuerdo si hablamos|anotaste|tus notas|registro previo|recupera contexto|tenes guardado|lo anterior|relee lo que guardaste)\b", low):
        return _decision(ToolRoute.MEMORY, "memory_requested", 0.94)

    from .tools.registry import select_local_tool

    local_call = select_local_tool(raw)
    if local_call is not None:
        if local_call.tool == "local.unsupported":
            return _decision(ToolRoute.ASK, "unsupported_or_side_effect_action", 0.9)
        if local_call.tool == "local.ask":
            return _decision(ToolRoute.ASK, local_call.arguments.get("reason", "local_tool_needs_clarification"), 0.86)
        return _decision(ToolRoute.LOCAL, "local_tool_required", 0.92)

    if re.search(r"\b(quien gano ayer|quien gano|que gano ayer|cual salio|que paso ayer con eso|ayer fue mejor|que hago con eso|sirve o no sirve|cual de los dos|lo dejo asi|que dijo|cuando fue eso|eso conviene|hacelo)\b", low):
        return _decision(ToolRoute.ASK, "missing_context_or_confirmation", 0.84)

    action_verbs = (
        r"abrime|cerrar|cerra|mov[eé]|mover|mueve|moveme|instala|instal[aá]|elimina|borra|borrame|"
        r"toca|toc[aá]|subilo|pushealo|cambia|cambi[aá]|desinstala|desinstal[aá]|ordena|orden[aá]|"
        r"renombralo|corregi|correg[ií]|apaga|apag[aá]|crea|cre[aá]|manda|mand[aá]|mail"
    )
    if re.search(rf"\b({action_verbs})\b", low):
        return _decision(ToolRoute.ASK, "unsupported_or_side_effect_action", 0.86)

    if re.search(r"\b(?:quien|cual|cuales|cuanto|cuanta)\b.{0,120}\b(?:actual(?:es)?|vigente(?:s)?)\b", low):
        return _decision(ToolRoute.SEARCH, "freshness_required", 0.92)

    if re.search(r"\b(actualmente|hoy|ahora|reciente|recientes|actualizadas|ultima version|version actual|version mas nueva|latest|precio actual|temperatura|clima|noticias|changelog|quien es actualmente)\b", low):
        return _decision(ToolRoute.SEARCH, "freshness_required", 0.92)

    if re.search(r"\b(mandale|manda|mand[aá]|envi(a|ale)|envia|manda un mail|correo a|whatsapp|llama a|compra|compralo|borra|borrame|elimina)\b", low):
        return _decision(ToolRoute.ASK, "unsupported_or_side_effect_action", 0.86)

    if re.match(r"^\s*(?:busca(?:me)?|busc[aá]|investiga|investig[aá]|averigua|consulta)\s+", raw, flags=re.I):
        return _decision(ToolRoute.SEARCH, "explicit_search", 0.95)
    if memory_available:
        return _decision(ToolRoute.MEMORY, "local_knowledge_available", 0.7)
    if _looks_like_named_entity_question(raw, low):
        return _decision(ToolRoute.SEARCH, "named_entity_grounding", 0.78)
    return None


def determine_tool_route(prompt: str, *, memory_available: bool = False, use_learned: bool = True) -> ToolDecision:
    deterministic = deterministic_tool_decision(prompt, memory_available=memory_available)
    if deterministic is not None:
        return deterministic
    if use_learned:
        from .learned_tool_router import learned_tool_decision

        learned = learned_tool_decision(prompt)
        if learned.confidence >= 0.48:
            return learned
    return ToolDecision(ToolRoute.ANSWER, 0.45, "low_confidence_default_answer", "fallback")


def suggest_native_verification(prompt: str, decision: ToolDecision) -> ToolDecision | None:
    """Reuse the learned router as advice, never as permission to call a tool.

    The NB score is not calibrated. Restrict the experiment to short direct
    factual questions left unresolved by the deterministic router. In
    particular, never override explicit offline requests or pending actions.
    """
    if decision.route != ToolRoute.ANSWER or decision.reason_code != "low_confidence_default_answer":
        return None
    raw = str(prompt or "").strip()
    low = _normalized(raw).lstrip("¿ ")
    if not 1 <= len(raw) <= 240 or "\n" in raw or "\r" in raw:
        return None
    if not re.match(r"^(?:quien|quienes|cual|cuales|cuanto|cuanta|cuantos|cuantas)\s+", low):
        return None
    from .learned_tool_router import learned_tool_decision

    advice = learned_tool_decision(raw)
    if advice.route == ToolRoute.SEARCH and advice.confidence >= 0.90:
        return advice
    return None


__all__ = ["ToolRoute", "ToolDecision", "deterministic_tool_decision", "determine_tool_route",
           "suggest_native_verification"]

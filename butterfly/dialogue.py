from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import re
import unicodedata
from typing import Any

from .dialogue_dataset import TRAIN_DIALOGUES


class DialogueIntent(str, Enum):
    NEW_REQUEST = "NEW_REQUEST"
    FOLLOW_UP = "FOLLOW_UP"
    MODIFY_PREVIOUS = "MODIFY_PREVIOUS"
    CLARIFY = "CLARIFY"
    CONFIRM = "CONFIRM"
    REJECT = "REJECT"
    CHANGE_TOPIC = "CHANGE_TOPIC"
    RETURN_TOPIC = "RETURN_TOPIC"
    ASK_ABOUT_PREVIOUS = "ASK_ABOUT_PREVIOUS"
    CHANGE_STYLE = "CHANGE_STYLE"
    CHANGE_DIFFICULTY = "CHANGE_DIFFICULTY"
    CONTINUE = "CONTINUE"
    CONTEXT_DEPENDENT_INSTRUCTION = "CONTEXT_DEPENDENT_INSTRUCTION"
    CONVERSATIONAL_REPAIR = "CONVERSATIONAL_REPAIR"


@dataclass(frozen=True)
class DialogueAct:
    intent: DialogueIntent
    target: str | None = None
    references: list[str] = field(default_factory=list)
    modifiers: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "fallback"
    reason_code: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["intent"] = self.intent.value
        return payload


@dataclass
class DialogueContext:
    current_topic: str | None = None
    recent_entities: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    recent_references: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    last_intent: DialogueIntent | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "current_topic": self.current_topic,
            "recent_entities": list(self.recent_entities),
            "recent_references": list(self.recent_references),
            "last_intent": self.last_intent.value if self.last_intent else None,
        }


_TOKEN_RE = re.compile(r"[a-z0-9_.]+", re.I)
_ENTITY_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:txt|json|py|md|csv|log|toml|yaml|yml)\b|\b[A-Z][A-Za-z0-9_+#.-]{1,30}\b")


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(str(text or "").lower())).strip()


def _tokens(text: str) -> list[str]:
    low = normalized(text)
    base = _TOKEN_RE.findall(low)
    bigrams = [f"{a}_{b}" for a, b in zip(base, base[1:])]
    trigrams = [f"{a}_{b}_{c}" for a, b, c in zip(base, base[1:], base[2:])]
    return base + bigrams + trigrams


def _training_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for dialogue in TRAIN_DIALOGUES:
        context_topic = ""
        for turn in dialogue["turns"]:
            text = str(turn["user"])
            rows.append({
                "text": f"{text} __topic__ {context_topic}",
                "intent": str(turn["intent"]),
            })
            if turn.get("target"):
                context_topic = str(turn["target"])
    return rows


def _build_model(rows: list[dict[str, str]]):
    labels = sorted({row["intent"] for row in rows} | {intent.value for intent in DialogueIntent})
    doc_counts = Counter()
    token_counts: dict[str, Counter[str]] = {label: Counter() for label in labels}
    total_tokens = Counter()
    vocabulary: set[str] = set()
    for row in rows:
        label = row["intent"]
        feats = _tokens(row["text"])
        doc_counts[label] += 1
        token_counts[label].update(feats)
        total_tokens[label] += len(feats)
        vocabulary.update(feats)
    return labels, doc_counts, token_counts, total_tokens, vocabulary


_LABELS, _DOC_COUNTS, _TOKEN_COUNTS, _TOTAL_TOKENS, _VOCAB = _build_model(_training_rows())
_TOTAL_DOCS = sum(_DOC_COUNTS.values())
_ALPHA = 0.8


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    peak = max(scores.values())
    exps = {label: math.exp(value - peak) for label, value in scores.items()}
    total = sum(exps.values()) or 1.0
    return {label: value / total for label, value in exps.items()}


def _keyword_adjustments(low: str) -> dict[str, float]:
    scores = defaultdict(float)
    if re.search(r"\b(no no|me explique mal|decia otra cosa|volvamos|olvidate)\b", low):
        scores[DialogueIntent.CONVERSATIONAL_REPAIR.value] += 2.4
    if re.search(r"\b(mas facil|mas facilito|mas simple|mas corto|mas cortito|mas tecnico|terminos importantes|en pasos|con ejemplo|sin ejemplo|resumilo|sin vueltas|recien arranca|bajalo un cambio|no entendi)\b", low):
        scores[DialogueIntent.CHANGE_STYLE.value] += 2.0
    if re.search(r"\b(mas dificil|subile|dificultad|avanzado)\b", low):
        scores[DialogueIntent.CHANGE_DIFFICULTY.value] += 2.1
    if re.search(r"\b(el primero no|el segundo no|ese no|dejalo|no lo toques|bah)\b", low):
        scores[DialogueIntent.MODIFY_PREVIOUS.value] += 2.1
    if re.search(r"\b(y eso|eso|ese|el otro|lo anterior|para que|cuando se usa)\b", low):
        scores[DialogueIntent.FOLLOW_UP.value] += 1.2
    if re.search(r"\b(segui|seguí|continua|continuá|dale segui|desde ahi)\b", low):
        scores[DialogueIntent.CONTINUE.value] += 2.2
    if re.fullmatch(r"(si|sí|dale|ok|confirmar|confirmo)", low):
        scores[DialogueIntent.CONFIRM.value] += 3.0
    if re.fullmatch(r"(no|nah|nop|cancelalo|cancelar)", low) or re.search(r"\b(olvidate de la ultima|olvidate de la última|deja,|dejá,)\b", low):
        scores[DialogueIntent.REJECT.value] += 2.7
    if re.search(r"\b(cuales|que queres decir|no entiendo|a que te referis|haceme eso)\b", low):
        scores[DialogueIntent.CLARIFY.value] += 1.8
    return dict(scores)


def _learned_intent(prompt: str, context: DialogueContext | None = None) -> tuple[DialogueIntent, float, dict[str, float]]:
    context = context or DialogueContext()
    text = f"{prompt} __topic__ {context.current_topic or ''}"
    feats = _tokens(text)
    vocab_size = max(1, len(_VOCAB))
    scores: dict[str, float] = {}
    for label in _LABELS:
        prior = (_DOC_COUNTS[label] + _ALPHA) / (_TOTAL_DOCS + _ALPHA * len(_LABELS))
        score = math.log(prior)
        denom = _TOTAL_TOKENS[label] + _ALPHA * vocab_size
        counts = _TOKEN_COUNTS[label]
        for feat in feats:
            score += math.log((counts[feat] + _ALPHA) / denom)
        scores[label] = score
    for label, delta in _keyword_adjustments(normalized(prompt)).items():
        if label in scores:
            scores[label] += delta
    probabilities = _softmax(scores)
    label, confidence = max(probabilities.items(), key=lambda item: item[1])
    return DialogueIntent(label), confidence, probabilities


def _extract_entities(prompt: str) -> list[str]:
    seen: list[str] = []
    for match in _ENTITY_RE.findall(prompt):
        value = match.strip()
        if value and value.lower() not in {"User".lower(), "Butterfly".lower()} and value not in seen:
            seen.append(value)
    return seen


def _clean_topic(topic: str) -> str:
    cleaned = re.sub(r"[?¿!¡.,;:]+$", "", topic).strip()
    cleaned = re.sub(r"(?i)^algo\s+de\s+", "", cleaned).strip()
    cleaned = re.sub(r"(?i)\s*,\s*pero.*$", "", cleaned).strip()
    cleaned = re.sub(r"(?i)\s+(?:sin chamuyo|pero tranqui|en criollo|con ejemplo|sin vueltas)$", "", cleaned).strip()
    cleaned = cleaned.rstrip(",")
    cleaned = cleaned.split(";")[0].strip()
    return cleaned


def _topic_from_prompt(prompt: str) -> str | None:
    raw = str(prompt or "").strip()
    low = normalized(raw)
    file_entities = [entity for entity in _extract_entities(raw) if re.search(r"\.(txt|json|py|md|csv|log|toml|ya?ml)$", entity, re.I)]
    if file_entities and re.search(r"\b(hay|tengo|move|moveme|mover|lee|leeme|organiza|separa|mira|miralos)\b", low):
        return "files"
    comparison = re.search(r"(?i)\b(?:compara(?:me)?|comparame)\s+(.+?)\s+(?:con|y)\s+(.+?)(?:\s+en\s+.+)?$", raw)
    if comparison:
        return "comparison"
    y_topic = re.fullmatch(r"y\s+([A-Za-z0-9_+#.-]{2,30})\??", raw.strip(), re.I)
    if y_topic:
        return y_topic.group(1).strip()
    patterns = [
        r"(?i)\b(?:que es|qué es|explica(?:me)?(?:\s+que es|\s+qué es)?|contame(?:\s+que es|\s+qué es)?|contame algo de|hablemos de|charlemos un toque de|investiga|busca(?:me)?|quiero aprender|quiero entender|arranquemos con|arrancame con)\s+(.+)$",
        r"(?i)\b(?:estoy aprendiendo)\s+(.+)$",
        r"(?i)\b(?:estoy medio perdido con|estoy perdido con)\s+(.+?)(?:;|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw)
        if match:
            topic = _clean_topic(match.group(1))
            entities = _extract_entities(topic)
            if entities and normalized(topic) in {normalized(f"un {entities[0]}"), normalized(f"una {entities[0]}"), normalized(f"el {entities[0]}"), normalized(f"la {entities[0]}")}:
                return entities[0]
            return topic or None
    entities = _extract_entities(raw)
    return entities[0] if entities else None


def _resolve_reference(prompt: str, context: DialogueContext) -> tuple[str | None, list[str]]:
    low = normalized(prompt)
    refs = list(context.recent_references)
    if re.search(r"\bel segundo\b", low) and len(refs) >= 2:
        return refs[1], [refs[1]]
    if re.search(r"\bel primero\b", low) and refs:
        return refs[0], [refs[0]]
    if re.search(r"\bel otro\b", low) and len(refs) >= 2:
        if context.current_topic and re.search(r"\b(dejalo|quieto|no lo toques|ese no)\b", low):
            for ref in refs:
                if ref != context.current_topic:
                    return ref, [ref]
        return refs[1], [refs[1]]
    if re.search(r"\b(eso|ese|lo anterior|desde ahi|desde ahí)\b", low):
        if context.current_topic:
            return context.current_topic, [context.current_topic]
    return None, []


def _modifiers(prompt: str) -> list[str]:
    low = normalized(prompt)
    mods: list[str] = []
    checks = [
        ("simpler", r"\b(mas facil|mas facilito|mas simple|recien arranca|bajalo un cambio|bajalo un toque|no entendi)\b"),
        ("shorter", r"\b(mas corto|mas cortito|cortito|resumilo|sin vueltas|dos lineas|dos líneas)\b"),
        ("technical", r"\b(mas tecnico|tecnico|terminos importantes)\b"),
        ("example", r"\b(ejemplo|con ejemplo|poneme un ejemplo|dame un ejemplo|otro)\b"),
        ("steps", r"\b(en pasos|paso a paso)\b"),
        ("harder", r"\b(mas dificil|mas complicado|complicado|subile|avanzado)\b"),
        ("exclude", r"\b(no lo toques|no|dejalo|ese no|primero no|segundo no)\b"),
    ]
    for name, pattern in checks:
        if re.search(pattern, low) and name not in mods:
            mods.append(name)
    return mods


def baseline_dialogue_act(prompt: str, context: DialogueContext | None = None) -> DialogueAct:
    context = context or DialogueContext()
    target = _topic_from_prompt(prompt)
    entities = _extract_entities(prompt)
    if target is None and entities:
        target = entities[0]
    return DialogueAct(
        DialogueIntent.NEW_REQUEST if target else DialogueIntent.CLARIFY,
        target=target,
        references=entities,
        modifiers=[],
        confidence=0.45,
        source="baseline",
        reason_code="context_naive_current_prompt",
    )


def understand_dialogue(prompt: str, context: DialogueContext | None = None) -> DialogueAct:
    context = context or DialogueContext()
    low = normalized(prompt)
    intent, confidence, probabilities = _learned_intent(prompt, context)
    target = _topic_from_prompt(prompt)
    explicit_entities = _extract_entities(prompt)
    ref_target, references = _resolve_reference(prompt, context)
    mods = _modifiers(prompt)
    forced = False

    has_context = bool(context.current_topic)
    single_y_topic = bool(re.fullmatch(r"y\s+[a-z0-9_+#.-]{2,30}\??", low))
    ambiguous_pronoun = bool(re.search(r"\b(ese|aquel|cual de los dos|cuál de los dos)\b", low))
    ordinal_reference = bool(re.search(r"\b(el primero|el segundo|el otro)\b", low))
    multiple_references = len([ref for ref in context.recent_references if ref]) >= 2

    if re.fullmatch(r"(?:haceme eso|y eso\??|eso\??|ese\??|aquel\??|cual\??|cuál\??|eh\??|tipo eso)", low) and not has_context:
        intent = DialogueIntent.CLARIFY
        target = "ambiguous"
        references = []
        forced = True
    elif ambiguous_pronoun and multiple_references and not ordinal_reference and not re.search(r"\b(dejalo|ese no|no lo toques)\b", low):
        intent = DialogueIntent.CLARIFY
        target = "ambiguous"
        references = []
        forced = True
    elif single_y_topic and target:
        intent = DialogueIntent.NEW_REQUEST
        references = explicit_entities or [target]
        forced = True
    elif target and not has_context and re.search(r"\b(arrancame con|arranquemos con|quiero entender|quiero aprender|explicame|contame|charlemos)\b", low):
        intent = DialogueIntent.NEW_REQUEST
        forced = True

    if target is None:
        target = ref_target
    if target is None and intent not in {DialogueIntent.NEW_REQUEST, DialogueIntent.CLARIFY, DialogueIntent.REJECT}:
        target = context.current_topic

    if has_context and explicit_entities and re.search(r"\b(usando|con|en)\b", low) and ("example" in mods or "harder" in mods):
        target = context.current_topic
        references = explicit_entities
    if has_context and "harder" in mods:
        intent = DialogueIntent.CHANGE_DIFFICULTY
        target = target or context.current_topic
        forced = True
    if has_context and target != "ambiguous" and re.search(r"\b(bajalo un cambio|bajalo un toque|no entendi|no entendí|mas facilito|mas facil|mas simple|recien arranca|sin vueltas|dos lineas|dos líneas|resumilo|mas cortito|mas corto)\b", low):
        intent = DialogueIntent.CHANGE_STYLE
        target = target or context.current_topic
        forced = True
    if has_context and target != "ambiguous" and re.search(r"\b(en pasos|paso a paso|con ejemplo|terminos importantes|mas tecnico|tecnico)\b", low):
        intent = DialogueIntent.CHANGE_STYLE if "harder" not in mods else intent
        target = target or context.current_topic
        forced = True
    if has_context and re.search(r"\b(ponele un ejemplo|dame otro ejemplo|otro ejemplo|poneme un ejemplo)\b", low) and "harder" not in mods:
        intent = DialogueIntent.FOLLOW_UP
        target = target or context.current_topic
        forced = True
    if DialogueIntent.CONTEXT_DEPENDENT_INSTRUCTION.value in probabilities and re.search(r"\b(deberia aprender|despues de|comparalas|comparalo)\b", low):
        intent = DialogueIntent.CONTEXT_DEPENDENT_INSTRUCTION
        target = target or context.current_topic
        forced = True
    if re.search(r"\bel segundo\b", low) and ref_target:
        intent = DialogueIntent.FOLLOW_UP if not re.search(r"\b(dejalo|quieto|no lo toques)\b", low) else DialogueIntent.MODIFY_PREVIOUS
        target = ref_target
        references = [ref_target]
        forced = True
    if "el otro" in low and ref_target:
        intent = DialogueIntent.FOLLOW_UP if not re.search(r"\b(dejalo|quieto|no lo toques)\b", low) else DialogueIntent.MODIFY_PREVIOUS
        target = ref_target
        references = [ref_target]
        forced = True
    if re.search(r"\b(bah|nah|ese dejalo|ese no|dejalo|no lo toques|el primero no|el segundo no)\b", low) and not explicit_entities:
        intent = DialogueIntent.MODIFY_PREVIOUS
        target = ref_target if ordinal_reference else "previous_item"
        forced = True
    if has_context and re.search(r"\b(volvamos a|volv[aá] a|volve al ejemplo anterior|volvé al ejemplo anterior|me explique mal|me expliqué mal|me referia a|me refería a|decia otra cosa|decía otra cosa|ah no)\b", low):
        repair_target = None
        repair_match = re.search(r"\b(?:volvamos a|volv[aá] a|me referia a|me refería a)\s+([a-z0-9_+#.-]+)", low)
        if repair_match:
            repair_target = repair_match.group(1)
        intent = DialogueIntent.CONVERSATIONAL_REPAIR
        target = explicit_entities[0] if explicit_entities else (repair_target or target or context.current_topic)
        forced = True
    if re.search(r"\b(olvidate de la ultima|olvidate de la última)\b", low):
        intent = DialogueIntent.REJECT
        target = context.current_topic
        forced = True
    if intent == DialogueIntent.CLARIFY and has_context and re.search(r"\b(y eso|eso que dijiste|que onda con eso|qué onda con eso)\b", low):
        intent = DialogueIntent.FOLLOW_UP
        target = context.current_topic
        forced = True

    source = "learned" if confidence >= 0.34 else "fallback"
    if source == "fallback" and not forced:
        if target == "ambiguous":
            intent = DialogueIntent.CLARIFY
        elif target and not has_context:
            intent = DialogueIntent.NEW_REQUEST
        else:
            intent = DialogueIntent.CLARIFY if not target else DialogueIntent.FOLLOW_UP
    if not references:
        references = explicit_entities or ([target] if target and target != "ambiguous" else [])
    return DialogueAct(
        intent=intent,
        target=target,
        references=references,
        modifiers=mods,
        confidence=confidence,
        source=source,
        reason_code="learned_dialogue_nb" if source == "learned" else "low_confidence_dialogue_fallback",
    )


def update_dialogue_context(context: DialogueContext, act: DialogueAct, prompt: str) -> DialogueContext:
    target = act.target or _topic_from_prompt(prompt)
    if target and act.intent not in {DialogueIntent.REJECT, DialogueIntent.CLARIFY}:
        context.current_topic = target
    for entity in _extract_entities(prompt):
        if entity not in context.recent_entities:
            context.recent_entities.append(entity)
        if entity not in context.recent_references:
            context.recent_references.append(entity)
    for ref in act.references:
        if ref and ref not in context.recent_references:
            context.recent_references.append(ref)
    context.last_intent = act.intent
    return context


__all__ = [
    "DialogueAct",
    "DialogueContext",
    "DialogueIntent",
    "baseline_dialogue_act",
    "normalized",
    "understand_dialogue",
    "update_dialogue_context",
]

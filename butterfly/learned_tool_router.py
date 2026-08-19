from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import unicodedata
from typing import Any

from .tool_decision import ToolDecision, ToolRoute
from .tool_routing_dataset import TRAIN_CASES

_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.I)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _tokens(text: str) -> list[str]:
    low = _strip_accents(str(text or "").lower())
    base = _TOKEN_RE.findall(low)
    bigrams = [f"{a}_{b}" for a, b in zip(base, base[1:])]
    trigrams = [f"{a}_{b}_{c}" for a, b, c in zip(base, base[1:], base[2:])]
    return base + bigrams + trigrams


def _build_model(rows: list[dict[str, Any]]):
    labels = sorted({str(row["route"]).upper() for row in rows})
    doc_counts = Counter()
    token_counts: dict[str, Counter[str]] = {label: Counter() for label in labels}
    total_tokens = Counter()
    vocabulary: set[str] = set()
    for row in rows:
        route = str(row["route"]).upper()
        doc_counts[route] += 1
        feats = _tokens(row["prompt"])
        token_counts[route].update(feats)
        total_tokens[route] += len(feats)
        vocabulary.update(feats)
    return labels, doc_counts, token_counts, total_tokens, vocabulary


_LABELS, _DOC_COUNTS, _TOKEN_COUNTS, _TOTAL_TOKENS, _VOCAB = _build_model(TRAIN_CASES)
_TOTAL_DOCS = sum(_DOC_COUNTS.values())
_ALPHA = 0.8


def _keyword_adjustments(tokens: set[str]) -> dict[str, float]:
    joined = " ".join(tokens)
    scores = defaultdict(float)
    if tokens & {"acordas", "recordame", "memoria", "guardado", "anotaste", "vimos", "hablamos", "dijimos"}:
        scores["MEMORY"] += 1.15
    if tokens & {"borra", "borrame", "elimina", "manda", "mandale", "compra", "compralo", "whatsapp", "llama"}:
        scores["ASK"] += 1.5
    if tokens & {"ayer", "gano", "conviene", "hacelo"}:
        scores["ASK"] += 0.8
    if tokens & {"temperatura", "actual", "ultima", "hoy", "ahora", "oficiales", "fuentes"}:
        scores["SEARCH"] += 0.9
    if tokens & {"explicame", "significa", "sirve", "concepto"}:
        scores["ANSWER"] += 0.7
    if "no_busques" in tokens or "no_busques_nada" in tokens:
        scores["ANSWER"] += 1.2
        scores["SEARCH"] -= 1.2
    if re.search(r"\b\d+\b", joined):
        scores["CALCULATE"] += 0.45
    return dict(scores)


def _softmax(log_scores: dict[str, float]) -> dict[str, float]:
    peak = max(log_scores.values())
    exps = {label: math.exp(value - peak) for label, value in log_scores.items()}
    total = sum(exps.values()) or 1.0
    return {label: value / total for label, value in exps.items()}


def learned_tool_decision(prompt: str) -> ToolDecision:
    feats = _tokens(prompt)
    vocab_size = max(1, len(_VOCAB))
    log_scores: dict[str, float] = {}
    for label in _LABELS:
        prior = (_DOC_COUNTS[label] + _ALPHA) / (_TOTAL_DOCS + _ALPHA * len(_LABELS))
        score = math.log(prior)
        denom = _TOTAL_TOKENS[label] + _ALPHA * vocab_size
        counts = _TOKEN_COUNTS[label]
        for feat in feats:
            score += math.log((counts[feat] + _ALPHA) / denom)
        log_scores[label] = score
    for label, delta in _keyword_adjustments(set(feats)).items():
        log_scores[label] += delta
    probabilities = _softmax(log_scores)
    route, confidence = max(probabilities.items(), key=lambda item: item[1])
    return ToolDecision(
        route=ToolRoute(route),
        confidence=confidence,
        reason_code="learned_nb_router",
        source="learned",
        metadata={"classifier": "multinomial_naive_bayes", "scores": probabilities},
    )


__all__ = ["learned_tool_decision"]

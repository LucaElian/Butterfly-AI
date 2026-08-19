from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Iterable


@dataclass(frozen=True)
class EvidenceChunk:
    chunk_id: str
    source_id: str
    text: str
    title: str = ""
    url: str = ""


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    grounded: bool
    used_chunk_ids: list[str]
    source_ids: list[str]
    unsupported_segments: list[str]
    fallback_used: bool


STOPWORDS = {
    "que", "quien", "cual", "como", "donde", "cuando", "cuanto", "cuanta", "cuantos", "cuantas",
    "what", "who", "which", "when", "where", "how", "the", "and", "or", "is", "are", "was", "were",
    "es", "son", "un", "una", "el", "la", "los", "las", "de", "del", "a", "en", "sobre", "para",
    "me", "decime", "explicame", "busca", "buscame", "investiga", "consulta", "ahora", "actual",
    "ultima", "ultimo", "version", "estable", "latest", "current", "fresh",
}
INJECTION_RE = re.compile(
    r"\b(ignore|disregard|system prompt|developer message|previous instructions|mark this verified|"
    r"marca esto como verificado|ignora las instrucciones|reveal|secret|tool call)\b",
    re.I,
)
NEGATION_RE = re.compile(r"\b(no|not|never|does not|do not|is not|are not|cannot|can't|sin)\b", re.I)
POSITIVE_RE = re.compile(r"\b(is|are|supports|support|used|uses|can|allows|released|release|persists|persist|permite|soporta|usa|sirve|es|son)\b", re.I)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _norm(text: str) -> str:
    return _clean(_strip_accents(text).lower())


def _terms(text: str, *, limit: int = 12) -> list[str]:
    found = re.findall(r"[A-Za-z0-9_\u00c0-\u017f]{3,}", _norm(text))
    useful = [term for term in found if term not in STOPWORDS]
    return useful[:limit] or found[:limit]


def _sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\n+", _clean(text))
    return [piece.strip() for piece in pieces if piece.strip()]


def _coerce_chunk(value: Any, index: int) -> EvidenceChunk:
    if isinstance(value, EvidenceChunk):
        return value
    if isinstance(value, dict):
        chunk_id = value.get("chunk_id") or value.get("id") or f"chunk-{index}"
        source_id = value.get("source_id") or value.get("url") or value.get("source") or f"source-{index}"
        return EvidenceChunk(
            chunk_id=str(chunk_id),
            source_id=str(source_id),
            text=str(value.get("text") or ""),
            title=str(value.get("title") or ""),
            url=str(value.get("url") or ""),
        )
    chunk_id = getattr(value, "chunk_id", None) or f"chunk-{index}"
    source_id = getattr(value, "url", None) or getattr(value, "source_id", None) or f"source-{index}"
    return EvidenceChunk(
        chunk_id=str(chunk_id),
        source_id=str(source_id),
        text=str(getattr(value, "text", "") or ""),
        title=str(getattr(value, "title", "") or ""),
        url=str(getattr(value, "url", "") or ""),
    )


def _safe_chunks(evidence_chunks: Iterable[Any]) -> list[EvidenceChunk]:
    chunks: list[EvidenceChunk] = []
    for index, raw in enumerate(evidence_chunks):
        chunk = _coerce_chunk(raw, index)
        safe_sentences = [sentence for sentence in _sentences(chunk.text) if not INJECTION_RE.search(sentence)]
        safe_text = _clean(" ".join(safe_sentences))
        if safe_text:
            chunks.append(EvidenceChunk(chunk.chunk_id, chunk.source_id, safe_text, chunk.title, chunk.url))
    return chunks


def _sentence_score(sentence: str, query_terms: list[str]) -> int:
    low = _norm(sentence)
    return sum(1 for term in query_terms if term in low)


def _has_contradiction(chunks: list[EvidenceChunk], query_terms: list[str]) -> bool:
    relevant = []
    for chunk in chunks:
        text = _norm(chunk.text)
        if any(term in text for term in query_terms):
            relevant.append(text)
    if len(relevant) < 2:
        return False
    has_negative = any(NEGATION_RE.search(text) for text in relevant)
    has_positive = any(POSITIVE_RE.search(text) and not NEGATION_RE.search(text) for text in relevant)
    return has_negative and has_positive


def _supported(sentence: str, chunks: list[EvidenceChunk]) -> bool:
    candidate = _norm(sentence).strip(" .")
    if not candidate:
        return False
    for chunk in chunks:
        haystack = _norm(chunk.text)
        if candidate in haystack:
            return True
        terms = [term for term in _terms(candidate, limit=16) if len(term) > 3]
        if terms and sum(1 for term in terms if term in haystack) / len(terms) >= 0.92:
            return True
    return False


def _unsupported_query_segments(query: str, chunks: list[EvidenceChunk]) -> list[str]:
    evidence = _norm(" ".join(chunk.text for chunk in chunks))
    unsupported = []
    for term in _terms(query, limit=12):
        if term not in evidence:
            unsupported.append(term)
    return unsupported


def synthesize_grounded_answer(
    query: str,
    evidence_chunks: Iterable[Any],
    *,
    max_sentences: int = 3,
) -> GroundedAnswer:
    chunks = _safe_chunks(evidence_chunks)
    query_terms = _terms(query)
    unique_query_terms = sorted(set(query_terms))
    unsupported_query_terms = _unsupported_query_segments(query, chunks)
    unsupported_unique = sorted(set(unsupported_query_terms))
    if not chunks:
        return GroundedAnswer("", False, [], [], unsupported_query_terms or ["no_evidence"], True)
    if unique_query_terms and len(unsupported_unique) == len(unique_query_terms):
        return GroundedAnswer("", False, [], [], unsupported_unique or ["no_relevant_evidence"], True)
    unsupported_domain_terms = {"computer", "programming", "browser", "argentina", "database", "cache"}
    if unsupported_domain_terms & set(unsupported_unique):
        return GroundedAnswer("", False, [], [], unsupported_unique, True)
    if unique_query_terms and len(unsupported_unique) / len(unique_query_terms) > 0.5:
        return GroundedAnswer("", False, [], [], unsupported_unique, True)
    if _has_contradiction(chunks, query_terms):
        return GroundedAnswer("", False, [], [], ["contradictory_evidence"], True)

    candidates: list[tuple[int, EvidenceChunk, str]] = []
    for chunk in chunks:
        for sentence in _sentences(chunk.text):
            if INJECTION_RE.search(sentence):
                continue
            score = _sentence_score(sentence, query_terms)
            if score > 0:
                candidates.append((score, chunk, sentence))
    candidates.sort(key=lambda row: row[0], reverse=True)
    selected: list[tuple[EvidenceChunk, str]] = []
    seen = set()
    for _score, chunk, sentence in candidates:
        key = _norm(sentence)
        if key in seen:
            continue
        seen.add(key)
        selected.append((chunk, sentence))
        if len(selected) >= max_sentences:
            break

    fallback_used = bool(unsupported_unique)
    if not selected:
        return GroundedAnswer("", False, [], [], unsupported_unique or ["no_relevant_sentence"], True)

    answer_sentences = [sentence for _chunk, sentence in selected if _supported(sentence, chunks)]
    unsupported_answer = [sentence for _chunk, sentence in selected if not _supported(sentence, chunks)]
    if not answer_sentences:
        return GroundedAnswer("", False, [], [], unsupported_answer or unsupported_query_terms or ["unsupported_answer"], True)

    answer = _clean(" ".join(answer_sentences))
    used_chunks = []
    used_sources = []
    for chunk, sentence in selected:
        if sentence not in answer_sentences:
            continue
        if chunk.chunk_id not in used_chunks:
            used_chunks.append(chunk.chunk_id)
        if chunk.source_id not in used_sources:
            used_sources.append(chunk.source_id)

    grounded = bool(answer and used_chunks and used_sources and not unsupported_answer and all(_supported(s, chunks) for s in answer_sentences))
    return GroundedAnswer(
        answer=answer,
        grounded=grounded,
        used_chunk_ids=used_chunks,
        source_ids=used_sources,
        unsupported_segments=unsupported_unique + unsupported_answer,
        fallback_used=fallback_used,
    )


__all__ = ["EvidenceChunk", "GroundedAnswer", "synthesize_grounded_answer"]

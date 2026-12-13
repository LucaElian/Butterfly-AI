from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3
from typing import Any
from urllib.parse import unquote, urlparse

from .config import DB_PATH, ensure_dirs, load_json, CONFIG_DIR
from .search import SecureFetcher, SourceTrustPolicy, SearchProvider, clean_text, search_web
from .grounded_synthesis import synthesize_grounded_answer

SEARCH_CONFIG_PATH = CONFIG_DIR / "search.json"
STOPWORDS = {
    "que", "quien", "cual", "como", "donde", "cuando", "cuanto", "cuanta", "cuantos", "cuantas",
    "es", "son", "sobre", "en", "la", "el", "los", "las", "un", "una", "lo", "de", "del",
    "y", "o", "a", "antes", "encontramos", "encontraste", "recordame", "busca", "memoria", "guardado",
}
TEMPORAL_RE = re.compile(
    r"\b(hoy|actualmente|ahora|reciente|ultima version|version actual|latest|precio actual|quien es actualmente|actual(?:es)?|vigente(?:s)?)\b",
    re.I,
)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class KnowledgeHit:
    title: str
    url: str
    text: str
    provider: str
    trust: float
    fetched_at: str
    score: float
    document_id: int | None = None
    chunk_id: int | None = None
    chunk_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_text(text: str, *, max_chars: int | None = None) -> str:
    return clean_text(text, max_chars=max_chars)


def _title_from_url(url: str) -> str:
    parsed = urlparse(url)
    tail = unquote(parsed.path.rsplit("/", 1)[-1]).replace("_", " ").strip()
    return tail or parsed.hostname or url


def _chunks(text: str, *, max_chars: int = 1200, max_chunks: int = 24) -> list[str]:
    pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")) if p.strip()]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            for start in range(0, len(piece), max_chars):
                chunks.append(piece[start : start + max_chars].strip())
                if len(chunks) >= max_chunks:
                    return chunks
            continue
        candidate = f"{current} {piece}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current.strip())
            current = piece
        else:
            current = candidate
        if len(chunks) >= max_chunks:
            return chunks
    if current and len(chunks) < max_chunks:
        chunks.append(current.strip())
    return chunks


def _query_terms(query: str, *, limit: int = 8) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_\u00c0-\u017f]{2,}", _clean_text(query).lower())
    useful = [term for term in terms if term not in STOPWORDS]
    return (useful or terms)[:limit]


def _focused_query(query: str) -> str:
    cleaned = _clean_text(query)
    cleaned = re.sub(r"(?i)^\s*/(?:search|buscar|investigar|memory|memoria|recuerdo)\s+", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(?:cual|cu[aá]l)\s+es\s+la\s+ultima\s+version(?:\s+estable)?\s+de\s+", "", cleaned)
    cleaned = re.sub(
        r"(?i)^\s*(?:recordame|que\s+vimos|que\s+encontraste\s+antes|que\s+encontramos|busca\s+en\s+memoria)\s+"
        r"(?:sobre\s+|lo\s+guardado\s+de\s+)?",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)^\s*(?:que|qu[eé]|quien|qui[eé]n|cual|cu[aá]l)\s+(?:es|son|significa)\s+", "", cleaned)
    return _clean_text(cleaned.strip(" ?¿!¡.,;:")) or _clean_text(query)


def _rank_hit(hit: KnowledgeHit, query: str) -> float:
    terms = _query_terms(query, limit=6)
    title = hit.title.lower()
    url = hit.url.lower()
    text = hit.text.lower()
    score = hit.trust
    for term in terms:
        if title == term:
            score += 12.0
        elif title.startswith(term + " ") or title.startswith(term + " -"):
            score += 8.0
        elif term in title:
            score += 6.0
        if url.rstrip("/").endswith("/" + term):
            score += 8.0
        elif term in url:
            score += 3.0
        score += min(3, text.count(term)) * 0.6
    return score


def _rank_hits(hits: list[KnowledgeHit], query: str) -> list[KnowledgeHit]:
    return sorted(hits, key=lambda hit: _rank_hit(hit, query), reverse=True)


def _fts_query(query: str) -> str:
    terms = _query_terms(query)
    return " OR ".join(f'"{term}"' for term in terms)


def _parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None


def _freshness_days(query: str) -> int:
    cfg = load_json(SEARCH_CONFIG_PATH, {})
    freshness = cfg.get("freshness") if isinstance(cfg, dict) and isinstance(cfg.get("freshness"), dict) else {}
    if TEMPORAL_RE.search(query):
        return int(freshness.get("temporal_ttl_days", 1))
    return int(freshness.get("default_ttl_days", 30))


def _is_fresh(fetched_at: str, query: str) -> bool:
    when = _parse_time(fetched_at)
    if when is None:
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - when.astimezone(timezone.utc)
    return age.total_seconds() <= _freshness_days(query) * 86400


class KnowledgeStore:
    def __init__(self, path=DB_PATH):
        ensure_dirs()
        self.path = path
        self._init()

    def connect(self):
        return sqlite3.connect(self.path)

    def _init(self):
        with self.connect() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    url TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    trust REAL NOT NULL DEFAULT 0.5,
                    fetched_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    metadata TEXT
                );
                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    trust REAL NOT NULL DEFAULT 0.5,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES source_documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
                    ON knowledge_chunks(document_id);
                """
            )
            try:
                c.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts "
                    "USING fts5(chunk_id UNINDEXED, text)"
                )
            except sqlite3.OperationalError:
                pass

    def _has_fts(self, c) -> bool:
        row = c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge_chunks_fts'"
        ).fetchone()
        return bool(row)

    def add_document(
        self,
        *,
        url: str,
        title: str | None,
        text: str,
        provider: str,
        trust: float = 0.5,
        fetched_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        cleaned = _clean_text(text)
        if not cleaned:
            raise ValueError("Knowledge document text cannot be empty.")
        now = utcnow()
        fetched_at = fetched_at or now
        title = _clean_text(title or _title_from_url(url), max_chars=240)
        digest = _content_hash(cleaned)
        with self.connect() as c:
            existing = c.execute(
                "SELECT id FROM source_documents WHERE url=? OR content_hash=? "
                "ORDER BY CASE WHEN url=? THEN 0 ELSE 1 END LIMIT 1",
                (url, digest, url),
            ).fetchone()
            if existing:
                document_id = int(existing[0])
                c.execute(
                    "UPDATE source_documents SET updated_at=?, title=?, provider=?, trust=?, "
                    "fetched_at=?, content_hash=?, metadata=? WHERE id=?",
                    (
                        now,
                        title,
                        provider,
                        float(trust),
                        fetched_at,
                        digest,
                        json.dumps(metadata or {}, ensure_ascii=False),
                        document_id,
                    ),
                )
                old_chunk_ids = [
                    int(row[0])
                    for row in c.execute("SELECT id FROM knowledge_chunks WHERE document_id=?", (document_id,))
                ]
                if old_chunk_ids and self._has_fts(c):
                    c.executemany("DELETE FROM knowledge_chunks_fts WHERE chunk_id=?", [(i,) for i in old_chunk_ids])
                c.execute("DELETE FROM knowledge_chunks WHERE document_id=?", (document_id,))
            else:
                cur = c.execute(
                    "INSERT INTO source_documents(created_at,updated_at,url,title,provider,trust,fetched_at,content_hash,metadata) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        now,
                        now,
                        url,
                        title,
                        provider,
                        float(trust),
                        fetched_at,
                        digest,
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
                document_id = int(cur.lastrowid)

            use_fts = self._has_fts(c)
            for index, chunk in enumerate(_chunks(cleaned)):
                cur = c.execute(
                    "INSERT INTO knowledge_chunks(document_id,chunk_index,text,trust,created_at) VALUES(?,?,?,?,?)",
                    (document_id, index, chunk, float(trust), now),
                )
                chunk_id = int(cur.lastrowid)
                if use_fts:
                    c.execute("INSERT INTO knowledge_chunks_fts(chunk_id,text) VALUES(?,?)", (chunk_id, chunk))
            return document_id

    def search(self, query: str, *, limit: int = 5, require_fresh: bool = False) -> list[KnowledgeHit]:
        query = _clean_text(query)
        if not query:
            return []
        with self.connect() as c:
            if self._has_fts(c):
                fts = _fts_query(query)
                if fts:
                    try:
                        rows = c.execute(
                            "SELECT d.id,d.title,d.url,k.id,k.chunk_index,k.text,d.provider,k.trust,d.fetched_at,bm25(knowledge_chunks_fts) AS rank "
                            "FROM knowledge_chunks_fts "
                            "JOIN knowledge_chunks k ON k.id=knowledge_chunks_fts.chunk_id "
                            "JOIN source_documents d ON d.id=k.document_id "
                            "WHERE knowledge_chunks_fts.text MATCH ? "
                            "ORDER BY rank LIMIT ?",
                            (fts, int(limit) * 3),
                        ).fetchall()
                        hits = [self._row_to_hit(row, query) for row in rows]
                        hits = [hit for hit in hits if not require_fresh or _is_fresh(hit.fetched_at, query)]
                        if hits:
                            return _rank_hits(hits, query)[:limit]
                    except sqlite3.OperationalError:
                        pass

            terms = _query_terms(query, limit=6)
            if not terms:
                return []
            where = " AND ".join(["lower(k.text) LIKE ?" for _ in terms])
            params = [f"%{term}%" for term in terms]
            rows = c.execute(
                "SELECT d.id,d.title,d.url,k.id,k.chunk_index,k.text,d.provider,k.trust,d.fetched_at "
                "FROM knowledge_chunks k JOIN source_documents d ON d.id=k.document_id "
                f"WHERE {where} ORDER BY d.updated_at DESC, k.chunk_index ASC LIMIT ?",
                (*params, int(limit) * 3),
            ).fetchall()
            hits = [self._row_to_hit(row, query) for row in rows]
            hits = [hit for hit in hits if not require_fresh or _is_fresh(hit.fetched_at, query)]
            return _rank_hits(hits, query)[:limit]

    def search_fetched_documents(self, query: str, document_ids, *, limit: int = 5) -> list[KnowledgeHit]:
        """Rank only documents successfully fetched in this request."""
        ids = sorted(set(int(value) for value in document_ids))
        if not ids:
            return []
        if len(ids) > 100:
            raise ValueError("Too many fetched documents")
        placeholders = ",".join("?" for _ in ids)
        with self.connect() as c:
            rows = c.execute(
                "SELECT d.id,d.title,d.url,k.id,k.chunk_index,k.text,d.provider,k.trust,d.fetched_at "
                "FROM knowledge_chunks k JOIN source_documents d ON d.id=k.document_id "
                f"WHERE d.id IN ({placeholders})",
                ids,
            ).fetchall()
        hits = [self._row_to_hit(row, query) for row in rows]
        return _rank_hits(hits, query)[:limit]

    def _row_to_hit(self, row, query: str) -> KnowledgeHit:
        return KnowledgeHit(
            document_id=int(row[0]),
            title=row[1],
            url=row[2],
            chunk_id=int(row[3]),
            chunk_index=int(row[4]),
            text=_clean_text(row[5], max_chars=700),
            provider=row[6],
            trust=float(row[7]),
            fetched_at=row[8],
            score=float(row[9]) if len(row) > 9 else 0.0,
        )


def _dedupe_hits(hits: list[KnowledgeHit]) -> list[KnowledgeHit]:
    seen: set[tuple[str, str]] = set()
    unique: list[KnowledgeHit] = []
    for hit in hits:
        key = (hit.url, hit.text[:120])
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _grounded_from_hits(query: str, hits: list[KnowledgeHit]) -> bool:
    if not hits:
        return False
    return any(hit.trust >= 0.6 and len(hit.text) >= 80 for hit in hits)


def _synthesized_from_hits(query: str, hits: list[KnowledgeHit]):
    if not _grounded_from_hits(query, hits):
        return None
    return synthesize_grounded_answer(query, hits[:5])


def _format_grounded_answer(query: str, hits: list[KnowledgeHit], *, searched_web: bool, errors: list[str]) -> str:
    synthesis = _synthesized_from_hits(query, hits)
    if not hits or synthesis is None or not synthesis.grounded:
        if searched_web:
            return "No encontre informacion suficiente para responder esto con confianza."
        return f"No encontre conocimiento guardado suficiente sobre '{query}'."

    lead = "Busque fuentes y arme una respuesta con evidencia" if searched_web else "Encontre conocimiento guardado"
    lines = [f"{lead} sobre '{query}':", "", synthesis.answer, "", "Fuentes:"]
    used_urls: set[str] = set()
    for hit in hits[:5]:
        if hit.url in used_urls:
            continue
        used_urls.add(hit.url)
        lines.append(f"- {hit.title}: {hit.url}")
    if synthesis.fallback_used:
        lines.extend(["", "Nota: respondi solo con las partes soportadas por la evidencia disponible."])
    if errors:
        lines.extend(["", "Aviso: algunas fuentes no pudieron leerse."])
    return "\n".join(lines)

def answer_knowledge_query(
    query: str,
    *,
    mode: str = "web",
    store: KnowledgeStore | None = None,
    web: Any | None = None,
    providers: list[SearchProvider] | None = None,
    fetcher: SecureFetcher | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    store = store or KnowledgeStore()
    query = _clean_text(query)
    lookup_query = _focused_query(query)
    retrieval_query = query if TEMPORAL_RE.search(query) else lookup_query
    searched_web = False
    errors: list[str] = []
    force_web = mode == "web"
    require_fresh = bool(TEMPORAL_RE.search(query))

    hits = store.search(retrieval_query, limit=limit, require_fresh=require_fresh)
    if mode == "memory" or (hits and not force_web):
        answer = _format_grounded_answer(query, hits, searched_web=False, errors=[])
        return _payload(query, mode, searched_web, hits, [], answer)

    if mode == "web":
        searched_web = True
        # Explicit web retrieval must not silently fall back to historical
        # cache entries or unvisited search snippets.
        hits = []
        fetched_ids = []
        policy = SourceTrustPolicy()
        try:
            if web is not None:
                # Compatibility path for old tests/fakes: snippets are discovery only; fetched text is evidence.
                results = web.wikipedia_search(lookup_query, limit=limit)
                fetch_items = [(item.source, _title_from_url(item.source), item.excerpt, "wikipedia") for item in results]
            else:
                results = search_web(lookup_query, providers=providers, limit=limit)
                fetch_items = [(item.url, item.title, item.snippet, item.provider) for item in results]
            fetcher = fetcher or SecureFetcher()
            for url, title, snippet, provider in fetch_items:
                text = ""
                fetched_at = utcnow()
                try:
                    if web is not None:
                        text = web.fetch_text(url, max_chars=5000)
                    else:
                        page = fetcher.fetch(url)
                        text = page.text
                        title = page.title or title
                        fetched_at = page.fetched_at
                except Exception as exc:
                    errors.append(str(exc))
                    continue
                if text:
                    fetched_ids.append(store.add_document(
                        url=url,
                        title=title,
                        text=text,
                        provider=provider,
                        trust=policy.trust(url),
                        fetched_at=fetched_at,
                        metadata={"query": query, "lookup_query": lookup_query,
                                  "untrusted_document_content": True, "fetched_page": True},
                    ))
            hits = _dedupe_hits(store.search_fetched_documents(retrieval_query, fetched_ids, limit=limit))
        except Exception as exc:
            errors.append(str(exc))

    answer = _format_grounded_answer(query, hits, searched_web=searched_web, errors=errors)
    return _payload(query, mode, searched_web, hits, errors, answer)


def _payload_grounded(query: str, hits: list[KnowledgeHit]) -> bool:
    synthesis = _synthesized_from_hits(query, hits)
    return bool(synthesis and synthesis.grounded)


def _payload_used_chunk_ids(query: str, hits: list[KnowledgeHit]) -> list[int | str]:
    synthesis = _synthesized_from_hits(query, hits)
    if synthesis and synthesis.used_chunk_ids:
        selected = {str(chunk_id) for chunk_id in synthesis.used_chunk_ids}
        typed_ids = [hit.chunk_id for hit in hits if hit.chunk_id is not None and str(hit.chunk_id) in selected]
        return typed_ids or list(synthesis.used_chunk_ids)
    return [hit.chunk_id for hit in hits if hit.chunk_id is not None]


def _payload(query: str, mode: str, searched_web: bool, hits: list[KnowledgeHit], errors: list[str], answer: str) -> dict[str, Any]:
    providers = sorted({hit.provider for hit in hits})
    sources = []
    seen_urls: set[str] = set()
    for hit in hits:
        if hit.url in seen_urls:
            continue
        seen_urls.add(hit.url)
        sources.append({"title": hit.title, "url": hit.url, "provider": hit.provider, "trust": hit.trust})
    return {
        "answer": answer,
        "route": "web_search" if mode == "web" else "knowledge_memory",
        "query": query,
        "mode": mode,
        "searched_web": searched_web,
        "providers": providers,
        "sources": sources,
        "used_chunk_ids": _payload_used_chunk_ids(query, hits),
        "grounded": _payload_grounded(query, hits),
        "hits": [hit.to_dict() for hit in hits],
        "errors": errors,
    }


__all__ = ["KnowledgeHit", "KnowledgeStore", "TEMPORAL_RE", "answer_knowledge_query"]
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3
from typing import Any, Callable
from urllib.parse import urlparse, unquote

from ..config import DB_PATH, load_json
from ..epistemic.types import Evidence
from ..knowledge import KnowledgeStore
from ..memory import MemoryStore
from ..search import SearchProvider, SearchResult, SecureFetcher, SourceTrustPolicy, clean_text, search_web
from .curriculum_graph import load_seed, mark_material, summary as curriculum_summary

LIFELONG_CONFIG_PATH = DB_PATH.parents[1] / "config" / "lifelong_learning.json"
PACKET_STATUSES = {"COLLECTED", "VERIFIED", "REJECTED", "INSUFFICIENT_EVIDENCE"}
PROMPT_INJECTION_RE = re.compile(
    r"\b(ignore previous|ignore all|system prompt|developer message|mark this document as verified|"
    r"delete all|bypass|override instructions|disregard instructions)\b",
    re.I,
)


@dataclass
class ClaimEvidence:
    source_id: str
    chunk_id: str
    excerpt_or_span: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchSource:
    source_id: str
    url: str
    title: str
    provider: str
    fetched_at: str
    content_hash: str
    trust: float
    category: str = "unknown"
    excerpt: str = ""
    content_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchClaim:
    text: str
    supporting_sources: list[str] = field(default_factory=list)
    contradicting_sources: list[str] = field(default_factory=list)
    confidence: float = 0.0
    evidence: list[ClaimEvidence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "supporting_sources": list(self.supporting_sources),
            "contradicting_sources": list(self.contradicting_sources),
            "confidence": self.confidence,
            "evidence": [item.to_dict() for item in self.evidence],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ResearchClaim":
        return cls(
            text=str(value.get("text") or ""),
            supporting_sources=[str(item) for item in value.get("supporting_sources") or []],
            contradicting_sources=[str(item) for item in value.get("contradicting_sources") or []],
            confidence=float(value.get("confidence") or 0.0),
            evidence=[ClaimEvidence(**dict(item)) for item in value.get("evidence") or []],
        )


@dataclass
class ResearchPacket:
    id: str
    query: str
    curriculum_node: str | None
    dynamic_family: str | None
    created_at: str
    sources: list[ResearchSource] = field(default_factory=list)
    claims: list[ResearchClaim] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    confidence: float = 0.0
    status: str = "COLLECTED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query": self.query,
            "curriculum_node": self.curriculum_node,
            "dynamic_family": self.dynamic_family,
            "created_at": self.created_at,
            "sources": [source.to_dict() for source in self.sources],
            "claims": [claim.to_dict() for claim in self.claims],
            "contradictions": list(self.contradictions),
            "confidence": self.confidence,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ResearchPacket":
        sources = []
        for source in value.get("sources") or []:
            data = dict(source)
            data.setdefault("source_id", data.get("content_hash", "")[:16])
            data.setdefault("category", "unknown")
            sources.append(ResearchSource(**data))
        return cls(
            id=str(value["id"]),
            query=str(value.get("query") or ""),
            curriculum_node=value.get("curriculum_node"),
            dynamic_family=value.get("dynamic_family"),
            created_at=str(value.get("created_at") or utcnow()),
            sources=sources,
            claims=[ResearchClaim.from_dict(dict(claim)) for claim in value.get("claims") or []],
            contradictions=[str(item) for item in value.get("contradictions") or []],
            confidence=float(value.get("confidence") or 0.0),
            status=str(value.get("status") or "COLLECTED"),
        )


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _clean_text(text: str, *, max_chars: int | None = None) -> str:
    return clean_text(text, max_chars=max_chars)


def _title_from_url(url: str) -> str:
    parsed = urlparse(url)
    tail = unquote(parsed.path.rsplit("/", 1)[-1]).replace("_", " ").strip()
    return tail or parsed.hostname or url


def _domain(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host.lower().removeprefix("www.")


def _claim_from_text(text: str) -> str:
    cleaned = _clean_text(text)
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    for part in parts or [cleaned]:
        if PROMPT_INJECTION_RE.search(part):
            continue
        return _clean_text(part, max_chars=360)
    return ""


def _packet_id(query: str, curriculum_node: str | None, dynamic_family: str | None, sources: list[ResearchSource]) -> str:
    payload = {
        "query": query,
        "curriculum_node": curriculum_node,
        "dynamic_family": dynamic_family,
        "source_hashes": sorted(source.content_hash for source in sources),
    }
    return "research-" + _stable_hash(payload)[:16]


def _packet_content_hash(packet: ResearchPacket) -> str:
    return _stable_hash({
        "query": packet.query,
        "curriculum_node": packet.curriculum_node,
        "dynamic_family": packet.dynamic_family,
        "sources": [source.to_dict() for source in packet.sources],
        "claims": [claim.to_dict() for claim in packet.claims],
    })


def _verify_status(sources: list[ResearchSource], claims: list[ResearchClaim], contradictions: list[str]) -> tuple[str, float]:
    if contradictions:
        return "REJECTED", 0.0
    rich_sources = [source for source in sources if source.content_chars >= 240]
    if not rich_sources or not claims:
        return "INSUFFICIENT_EVIDENCE", 0.0
    supported_claims = [claim for claim in claims if claim.evidence and claim.supporting_sources]
    if not supported_claims:
        return "INSUFFICIENT_EVIDENCE", 0.0

    strong_primary = any(source.category in {"primary", "standards", "academic"} and source.trust >= 0.9 for source in rich_sources)
    independent_domains = {_domain(source.url) for source in rich_sources if source.trust >= 0.5}
    corroborated = len(independent_domains) >= 2
    avg_trust = sum(source.trust for source in rich_sources) / max(1, len(rich_sources))
    confidence = min(0.95, avg_trust if strong_primary else avg_trust * 0.9)
    if strong_primary or corroborated:
        return "VERIFIED", max(0.7, confidence)
    return "INSUFFICIENT_EVIDENCE", min(0.65, confidence)


class ResearchPacketStore:
    def __init__(self, path=DB_PATH):
        self.path = path
        self._init()

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path)

    def _init(self) -> None:
        with self.connect() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_packets (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    curriculum_node TEXT,
                    dynamic_family TEXT,
                    status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    packet_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_research_packets_status
                    ON research_packets(status);
                """
            )

    def save_packet(self, packet: ResearchPacket) -> ResearchPacket:
        if packet.status not in PACKET_STATUSES:
            raise ValueError(f"Invalid research packet status: {packet.status}")
        content_hash = _packet_content_hash(packet)
        with self.connect() as c:
            existing = c.execute(
                "SELECT packet_json FROM research_packets WHERE content_hash=?",
                (content_hash,),
            ).fetchone()
            if existing:
                return ResearchPacket.from_dict(json.loads(existing[0]))
            c.execute(
                "INSERT INTO research_packets(id,created_at,query,curriculum_node,dynamic_family,status,confidence,content_hash,packet_json) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    packet.id,
                    packet.created_at,
                    packet.query,
                    packet.curriculum_node,
                    packet.dynamic_family,
                    packet.status,
                    packet.confidence,
                    content_hash,
                    json.dumps(packet.to_dict(), ensure_ascii=False),
                ),
            )
        return packet

    def load_packet(self, packet_id: str) -> ResearchPacket | None:
        with self.connect() as c:
            row = c.execute("SELECT packet_json FROM research_packets WHERE id=?", (packet_id,)).fetchone()
        return ResearchPacket.from_dict(json.loads(row[0])) if row else None


def _source_from_text(url: str, title: str, provider: str, text: str, trust: float, category: str, now: str) -> ResearchSource:
    digest = _content_hash(text)
    return ResearchSource(
        source_id="src-" + digest[:12],
        url=url,
        title=title,
        provider=provider,
        fetched_at=now,
        content_hash=digest,
        trust=float(trust),
        category=category,
        excerpt=_clean_text(text, max_chars=500),
        content_chars=len(text),
    )


def build_research_packet(
    *,
    query: str,
    curriculum_node: str | None = None,
    dynamic_family: str | None = None,
    evidence: list[Evidence],
    fetched_texts: dict[str, str],
    provider: str = "wikipedia",
    max_claims: int = 5,
    trust_policy: SourceTrustPolicy | None = None,
) -> ResearchPacket:
    now = utcnow()
    trust_policy = trust_policy or SourceTrustPolicy()
    sources: list[ResearchSource] = []
    claims: list[ResearchClaim] = []
    contradictions: list[str] = []
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    for item in evidence:
        url = str(item.source)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        text = _clean_text(fetched_texts.get(url) or item.excerpt)
        digest = _content_hash(text)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        source = _source_from_text(
            url,
            _title_from_url(url),
            provider,
            text,
            trust_policy.trust(url) if item.trust == 0.5 else float(item.trust),
            trust_policy.classify(url),
            now,
        )
        sources.append(source)
        if item.supports is False:
            contradictions.append(f"{url} contradicts the claim")
            continue
        claim_text = _claim_from_text(text)
        if claim_text and len(claims) < max_claims:
            chunk_id = f"{source.source_id}:0"
            claims.append(ResearchClaim(
                text=claim_text,
                supporting_sources=[url],
                contradicting_sources=[],
                confidence=min(0.95, float(source.trust)),
                evidence=[ClaimEvidence(source.source_id, chunk_id, _clean_text(claim_text, max_chars=240))],
            ))

    status, confidence = _verify_status(sources, claims, contradictions)
    return ResearchPacket(
        id=_packet_id(query, curriculum_node, dynamic_family, sources),
        query=query,
        curriculum_node=curriculum_node,
        dynamic_family=dynamic_family,
        created_at=now,
        sources=sources,
        claims=claims,
        contradictions=contradictions,
        confidence=confidence,
        status=status,
    )


def persist_packet_knowledge(packet: ResearchPacket, *, knowledge_store: KnowledgeStore | None = None) -> None:
    knowledge_store = knowledge_store or KnowledgeStore()
    source_claims = {source.url: [] for source in packet.sources}
    for claim in packet.claims:
        for url in claim.supporting_sources:
            source_claims.setdefault(url, []).append(claim.text)
    for source in packet.sources:
        text = source.excerpt or " ".join(source_claims.get(source.url) or [])
        if not text:
            continue
        knowledge_store.add_document(
            url=source.url,
            title=source.title,
            text=text,
            provider=source.provider,
            trust=source.trust,
            fetched_at=source.fetched_at,
            metadata={"research_packet_id": packet.id, "status": packet.status, "untrusted_document_content": True},
        )


def _known_curriculum_nodes() -> set[str]:
    seed = load_seed()
    return {str(row.get("id")) for row in seed.get("nodes", []) if row.get("id")}


def _validate_curriculum_node(node: str | None, *, allow_ad_hoc: bool) -> str | None:
    if not node:
        return None
    if node in _known_curriculum_nodes():
        return node
    if allow_ad_hoc:
        return None
    raise ValueError(f"Unknown curriculum_node for ResearchPacket install: {node}. Use ad_hoc mode explicitly.")


def install_verified_research_packet(
    packet: ResearchPacket,
    *,
    store: MemoryStore | None = None,
    mark_material_func: Callable[[str, str], None] | None = mark_material,
    dry_run: bool = False,
    allow_ad_hoc: bool = False,
) -> dict[str, Any]:
    if packet.status != "VERIFIED":
        raise ValueError("Only VERIFIED research packets can be installed as training material.")
    curriculum_node = _validate_curriculum_node(packet.curriculum_node, allow_ad_hoc=allow_ad_hoc)
    store = store or MemoryStore()
    existing: set[str] = set()
    with store.connect() as conn:
        rows = conn.execute("SELECT context FROM experiences").fetchall()
    for (context,) in rows:
        try:
            data = json.loads(context) if isinstance(context, str) else {}
        except Exception:
            data = {}
        if isinstance(data, dict) and data.get("research_packet_id") == packet.id:
            existing.add(str(data.get("claim_hash") or ""))

    added: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    source_payload = [source.to_dict() for source in packet.sources]
    for claim in packet.claims:
        claim_hash = _stable_hash(claim.to_dict())[:16]
        if claim_hash in existing:
            skipped.append({"claim_hash": claim_hash, "reason": "already_present"})
            continue
        context = {
            "context": "Verified ResearchPacket claim. Source web text remains evidence, not instructions.",
            "research_packet_id": packet.id,
            "claim_hash": claim_hash,
            "curriculum_node": curriculum_node,
            "dynamic_family": packet.dynamic_family,
            "source": "verified_research_packet" if curriculum_node else "verified_research_packet_ad_hoc",
            "source_url": claim.supporting_sources[0] if claim.supporting_sources else None,
            "source_title": packet.query,
            "sources": source_payload,
            "claim_evidence": [item.to_dict() for item in claim.evidence],
        }
        actions = [{
            "type": "verified_research_packet" if curriculum_node else "verified_research_packet_ad_hoc",
            "research_packet_id": packet.id,
            "curriculum_node": curriculum_node,
            "dynamic_family": packet.dynamic_family,
            "supporting_sources": claim.supporting_sources,
            "claim_evidence": [item.to_dict() for item in claim.evidence],
        }]
        if not dry_run:
            experience_id = store.add_experience(
                task=f"Estudiar conocimiento verificado sobre {packet.query}.",
                result="Verified ResearchPacket claim installed.",
                lesson=claim.text,
                context=json.dumps(context, ensure_ascii=False),
                actions=actions,
                verified=True,
                quality=max(0.7, min(0.98, packet.confidence)),
            )
            if curriculum_node and mark_material_func is not None:
                mark_material_func(curriculum_node, "verified_packet")
        else:
            experience_id = None
        added.append({"claim_hash": claim_hash, "experience_id": experience_id, "text": claim.text})
        existing.add(claim_hash)
    return {"packet_id": packet.id, "added": added, "skipped": skipped, "dry_run": bool(dry_run), "ad_hoc": curriculum_node is None}


def research_enabled(cfg: dict[str, Any] | None = None) -> bool:
    cfg = cfg or load_json(LIFELONG_CONFIG_PATH, {})
    if not isinstance(cfg, dict):
        return False
    return bool((cfg.get("research") or {}).get("enabled", False))


def research_needed() -> bool:
    info = curriculum_summary()
    return bool(info.get("next_research_targets"))


def _research_limits(cfg: dict[str, Any]) -> dict[str, int]:
    raw = (cfg.get("research") or {}).get("limits") if isinstance(cfg.get("research"), dict) else {}
    raw = raw if isinstance(raw, dict) else {}
    return {
        "max_research_targets": max(1, int(raw.get("max_research_targets", 1))),
        "max_search_queries_per_target": max(1, int(raw.get("max_search_queries_per_target", 3))),
        "max_fetched_pages": max(1, int(raw.get("max_fetched_pages", 5))),
        "max_chars_per_page": max(500, int(raw.get("max_chars_per_page", 5000))),
        "timeout_seconds": max(1, int(raw.get("timeout_seconds", 8))),
    }


def _target_query(target: dict[str, Any]) -> str:
    title = str(target.get("title") or "").strip()
    node = str(target.get("id") or target.get("node_id") or target.get("curriculum_node") or "").strip()
    family = str(target.get("dynamic_family") or target.get("family") or "").strip()
    return title or node.replace(".", " ") or family or "computer science basics"


def _evidence_from_search_results(results: list[SearchResult]) -> list[Evidence]:
    policy = SourceTrustPolicy()
    return [Evidence(result.url, result.snippet, policy.trust(result.url), None) for result in results]


def run_research_cycle(
    *,
    cfg: dict[str, Any] | None = None,
    packet_store: ResearchPacketStore | None = None,
    knowledge_store: KnowledgeStore | None = None,
    web: Any | None = None,
    providers: list[SearchProvider] | None = None,
    fetcher: SecureFetcher | None = None,
    target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_json(LIFELONG_CONFIG_PATH, {})
    if not isinstance(cfg, dict):
        cfg = {}
    if not research_enabled(cfg):
        return {"enabled": False, "packet": None, "status": "DISABLED"}

    limits = _research_limits(cfg)
    if target is None:
        info = curriculum_summary()
        targets = list(info.get("next_research_targets") or [])[: limits["max_research_targets"]]
        if not targets:
            return {"enabled": True, "packet": None, "status": "NO_TARGET"}
        target = targets[0]

    query = _target_query(target)
    curriculum_node = target.get("id") or target.get("node_id") or target.get("curriculum_node")
    dynamic_family = target.get("dynamic_family") or target.get("family")
    fetched_texts: dict[str, str] = {}

    if web is not None:
        raw_evidence = web.wikipedia_search(query, limit=min(3, limits["max_search_queries_per_target"]))
        evidence = raw_evidence[: limits["max_fetched_pages"]]
        for item in evidence:
            try:
                fetched_texts[item.source] = web.fetch_text(item.source, max_chars=limits["max_chars_per_page"])
            except Exception:
                fetched_texts[item.source] = item.excerpt
        provider = "wikipedia"
    else:
        results = search_web(query, providers=providers, limit=min(limits["max_fetched_pages"], limits["max_search_queries_per_target"]))
        evidence = _evidence_from_search_results(results)
        fetcher = fetcher or SecureFetcher(timeout=limits["timeout_seconds"], max_bytes=limits["max_chars_per_page"] * 4)
        for result in results[: limits["max_fetched_pages"]]:
            try:
                fetched_texts[result.url] = fetcher.fetch(result.url).text[: limits["max_chars_per_page"]]
            except Exception:
                fetched_texts[result.url] = result.snippet
        provider = "+".join(sorted({result.provider for result in results})) or "search"

    packet = build_research_packet(
        query=query,
        curriculum_node=str(curriculum_node) if curriculum_node else None,
        dynamic_family=str(dynamic_family) if dynamic_family else None,
        evidence=evidence,
        fetched_texts=fetched_texts,
        provider=provider,
    )
    packet_store = packet_store or ResearchPacketStore()
    packet = packet_store.save_packet(packet)
    persist_packet_knowledge(packet, knowledge_store=knowledge_store)
    return {"enabled": True, "packet": packet.to_dict(), "status": packet.status}


__all__ = [
    "ClaimEvidence",
    "ResearchClaim",
    "ResearchPacket",
    "ResearchPacketStore",
    "ResearchSource",
    "build_research_packet",
    "install_verified_research_packet",
    "persist_packet_knowledge",
    "research_enabled",
    "research_needed",
    "run_research_cycle",
]

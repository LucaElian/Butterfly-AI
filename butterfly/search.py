from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import ipaddress
import re
import socket
from typing import Any, Protocol
from urllib.parse import quote_plus, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .config import CONFIG_DIR, load_json

USER_AGENT = "ButterflyAI educational local research agent"
SEARCH_CONFIG_PATH = CONFIG_DIR / "search.json"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    provider: str
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FetchedPage:
    url: str
    title: str
    text: str
    content_type: str
    fetched_at: str
    bytes_read: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        ...


DEFAULT_SEARCH_CONFIG: dict[str, Any] = {
    "providers": ["wikipedia", "duckduckgo"],
    "source_policy": {
        "default_trust": 0.5,
        "categories": {
            "primary": 0.95,
            "standards": 0.92,
            "academic": 0.9,
            "encyclopedia": 0.72,
            "reputable_general": 0.62,
            "unknown": 0.5,
        },
        "domain_rules": [
            {"domain": "wikipedia.org", "category": "encyclopedia"},
            {"domain": "mediawiki.org", "category": "standards"},
            {"domain": "python.org", "category": "primary"},
            {"domain": "developer.mozilla.org", "category": "primary"},
            {"domain": "learn.microsoft.com", "category": "primary"},
            {"domain": "docs.github.com", "category": "primary"},
            {"domain": "w3.org", "category": "standards"},
            {"domain": "ietf.org", "category": "standards"},
        ],
    },
    "fetch": {
        "timeout_seconds": 8,
        "max_redirects": 4,
        "max_bytes": 1048576,
        "allowed_content_types": ["text/html", "text/plain", "application/xhtml+xml"],
    },
    "freshness": {
        "default_ttl_days": 30,
        "temporal_ttl_days": 1,
    },
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_search_config() -> dict[str, Any]:
    cfg = load_json(SEARCH_CONFIG_PATH, {})
    if not isinstance(cfg, dict):
        cfg = {}
    merged = dict(DEFAULT_SEARCH_CONFIG)
    for key, value in cfg.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def normalized_host(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host.lower().removeprefix("www.")


class SourceTrustPolicy:
    def __init__(self, config: dict[str, Any] | None = None):
        cfg = config or load_search_config()
        self.policy = cfg.get("source_policy") if isinstance(cfg.get("source_policy"), dict) else {}
        self.categories = self.policy.get("categories") if isinstance(self.policy.get("categories"), dict) else {}
        self.domain_rules = self.policy.get("domain_rules") if isinstance(self.policy.get("domain_rules"), list) else []
        self.default_trust = float(self.policy.get("default_trust", 0.5))

    def classify(self, url: str) -> str:
        host = normalized_host(url)
        if not host:
            return "unknown"
        for rule in self.domain_rules:
            if not isinstance(rule, dict):
                continue
            domain = str(rule.get("domain") or "").lower().removeprefix("www.")
            if domain and (host == domain or host.endswith("." + domain)):
                return str(rule.get("category") or "unknown")
        if host.endswith(".gov") or ".gov." in host:
            return "primary"
        if host.endswith(".edu") or ".edu." in host:
            return "academic"
        return "unknown"

    def trust(self, url: str) -> float:
        category = self.classify(url)
        return float(self.categories.get(category, self.default_trust))

    def is_primary_or_strong(self, url: str) -> bool:
        return self.classify(url) in {"primary", "standards", "academic"} and self.trust(url) >= 0.9


class UnsafeURL(ValueError):
    pass


def _is_blocked_host(host: str) -> bool:
    value = host.strip("[]").lower()
    if value in {"localhost", "localhost.localdomain"}:
        return True
    try:
        ip = ipaddress.ip_address(value)
        return bool(
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        pass
    try:
        for family, _type, _proto, _canon, sockaddr in socket.getaddrinfo(value, None):
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified:
                return True
    except OSError:
        return False
    return False


def validate_public_http_url(url: str) -> str:
    parsed = urlparse(str(url or ""))
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURL("Only http/https URLs are allowed.")
    if not parsed.hostname:
        raise UnsafeURL("URL host is required.")
    if _is_blocked_host(parsed.hostname):
        raise UnsafeURL("URL host resolves to a blocked local/private address.")
    return url


class SecureFetcher:
    def __init__(
        self,
        *,
        timeout: int | None = None,
        max_redirects: int | None = None,
        max_bytes: int | None = None,
        allowed_content_types: list[str] | None = None,
        session: Any | None = None,
    ):
        cfg = load_search_config().get("fetch") or {}
        self.timeout = int(timeout or cfg.get("timeout_seconds") or 8)
        self.max_redirects = int(max_redirects if max_redirects is not None else cfg.get("max_redirects", 4))
        self.max_bytes = int(max_bytes or cfg.get("max_bytes") or 1048576)
        self.allowed_content_types = [
            str(item).lower() for item in (allowed_content_types or cfg.get("allowed_content_types") or [])
        ] or ["text/html", "text/plain", "application/xhtml+xml"]
        self.session = session or requests.Session()
        if hasattr(self.session, "headers"):
            self.session.headers.update({"User-Agent": USER_AGENT})

    def fetch(self, url: str) -> FetchedPage:
        current = validate_public_http_url(url)
        for _redirect in range(self.max_redirects + 1):
            response = self.session.get(current, timeout=self.timeout, stream=True, allow_redirects=False)
            status = int(getattr(response, "status_code", 200))
            if status in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location") if hasattr(response, "headers") else None
                if not location:
                    raise UnsafeURL("Redirect without Location header.")
                current = validate_public_http_url(urljoin(current, location))
                continue
            if status >= 400:
                response.raise_for_status()
            content_type = str(response.headers.get("Content-Type", "") if hasattr(response, "headers") else "").lower()
            media_type = content_type.split(";", 1)[0].strip()
            if media_type and not any(media_type == allowed for allowed in self.allowed_content_types):
                raise UnsafeURL(f"Unsupported content type: {media_type}")
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > self.max_bytes:
                    raise UnsafeURL("Response exceeds configured byte limit.")
                chunks.append(chunk)
            raw = b"".join(chunks)
            encoding = getattr(response, "encoding", None) or "utf-8"
            body = raw.decode(encoding, errors="replace")
            text, title = html_to_text(body, current) if "html" in media_type or "<html" in body[:500].lower() else (body, current)
            return FetchedPage(
                url=current,
                title=title,
                text=clean_text(text),
                content_type=media_type or "text/plain",
                fetched_at=utcnow(),
                bytes_read=total,
            )
        raise UnsafeURL("Too many redirects.")


def clean_text(text: str, *, max_chars: int | None = None) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_chars is not None and len(cleaned) > max_chars:
        return cleaned[: max(0, max_chars - 3)].rstrip() + "..."
    return cleaned


def html_to_text(body: str, url: str) -> tuple[str, str]:
    soup = BeautifulSoup(body, "html.parser")
    for bad in soup(["script", "style", "noscript"]):
        bad.decompose()
    title = clean_text(soup.title.get_text(" ") if soup.title else "") or url
    return clean_text(" ".join(soup.stripped_strings)), title


class WikipediaSearchProvider:
    name = "wikipedia"

    def __init__(self, *, session: Any | None = None, timeout: int = 8, language: str = "es"):
        self.session = session or requests.Session()
        if hasattr(self.session, "headers"):
            self.session.headers.update({"User-Agent": USER_AGENT})
        self.timeout = timeout
        self.language = language

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        endpoint = f"https://{self.language}.wikipedia.org/w/api.php"
        params = {"action": "query", "list": "search", "srsearch": query, "format": "json", "utf8": 1}
        response = self.session.get(endpoint, params=params, timeout=self.timeout)
        response.raise_for_status()
        results = response.json().get("query", {}).get("search", [])[:limit]
        output: list[SearchResult] = []
        for rank, item in enumerate(results, start=1):
            title = str(item.get("title") or "")
            snippet = re.sub("<.*?>", "", html.unescape(str(item.get("snippet") or "")))
            url = f"https://{self.language}.wikipedia.org/wiki/" + title.replace(" ", "_")
            output.append(SearchResult(title=title, url=url, snippet=snippet, provider=self.name, rank=rank))
        return output


class DuckDuckGoSearchProvider:
    name = "duckduckgo"

    def __init__(self, *, session: Any | None = None, timeout: int = 8):
        self.session = session or requests.Session()
        if hasattr(self.session, "headers"):
            self.session.headers.update({"User-Agent": USER_AGENT})
        self.timeout = timeout

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        url = "https://html.duckduckgo.com/html/?q=" + quote_plus(query)
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        results: list[SearchResult] = []
        for rank, node in enumerate(soup.select(".result"), start=1):
            link = node.select_one(".result__a")
            if not link:
                continue
            href = link.get("href") or ""
            title = clean_text(link.get_text(" "))
            snippet_node = node.select_one(".result__snippet")
            snippet = clean_text(snippet_node.get_text(" ") if snippet_node else "")
            if href and title:
                results.append(SearchResult(title=title, url=href, snippet=snippet, provider=self.name, rank=rank))
            if len(results) >= limit:
                break
        return results


def default_providers(config: dict[str, Any] | None = None) -> list[SearchProvider]:
    cfg = config or load_search_config()
    names = [str(item) for item in cfg.get("providers", ["wikipedia", "duckduckgo"])]
    providers: list[SearchProvider] = []
    if "wikipedia" in names:
        providers.append(WikipediaSearchProvider(timeout=int((cfg.get("fetch") or {}).get("timeout_seconds", 8))))
    if "duckduckgo" in names:
        providers.append(DuckDuckGoSearchProvider(timeout=int((cfg.get("fetch") or {}).get("timeout_seconds", 8))))
    return providers


def search_web(query: str, *, providers: list[SearchProvider] | None = None, limit: int = 5) -> list[SearchResult]:
    providers = providers or default_providers()
    policy = SourceTrustPolicy()
    results: list[SearchResult] = []
    seen: set[str] = set()
    per_provider = max(1, limit)
    for provider in providers:
        try:
            for result in provider.search(query, limit=per_provider):
                try:
                    validate_public_http_url(result.url)
                except UnsafeURL:
                    continue
                if result.url in seen:
                    continue
                seen.add(result.url)
                results.append(result)
        except Exception:
            continue
    results.sort(key=lambda result: (policy.trust(result.url), -result.rank), reverse=True)
    return results[:limit]


__all__ = [
    "DuckDuckGoSearchProvider",
    "FetchedPage",
    "SearchProvider",
    "SearchResult",
    "SecureFetcher",
    "SourceTrustPolicy",
    "UnsafeURL",
    "WikipediaSearchProvider",
    "load_search_config",
    "search_web",
    "validate_public_http_url",
]
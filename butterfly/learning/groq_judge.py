"""Explicit, bounded remote judge. No tools, memory, training or promotion."""
from __future__ import annotations

import json
import os
import time

from .independent_evaluation import RUBRIC, judge_payload, rating_schema, validate_rating

# Fixed destination: never send the API key to a configurable URL or redirects.
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
SUPPORTED_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})


class GroqJudge:
    def __init__(self, model: str, teacher: str, timeout: float, *, max_requests: int,
                 min_interval: float = 8.0, session=None):
        import requests

        if model not in SUPPORTED_MODELS:
            raise ValueError("Unsupported Groq judge; choose a supported GPT-OSS model")
        if not 1 <= timeout <= 600 or not 1 <= max_requests <= 60:
            raise ValueError("Invalid remote judge limits")
        if not 0 <= min_interval <= 60:
            raise ValueError("Invalid remote judge request interval")
        if not teacher.casefold().split("/")[-1].startswith("qwen"):
            raise RuntimeError("Remote judge separation is only configured for the current Qwen teacher")
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Set GROQ_API_KEY in the environment before remote evaluation")
        self.model = model
        self.teacher = teacher
        self.timeout = timeout
        self.max_requests = max_requests
        self.min_interval = min_interval
        self.requests_sent = 0
        self.last_request = None
        self.fingerprints = set()
        self.missing_fingerprints = 0
        self.last_rating_metadata = None
        self.session = session if session is not None else requests.Session()
        self.session.trust_env = False
        self.session.headers.update({"Authorization": "Bearer " + key,
                                     "Content-Type": "application/json"})

    def identity(self):
        return {"provider": "groq_cloud", "model": self.model,
                "teacher": self.teacher, "teacher_family": "qwen",
                "judge_family": "gpt-oss", "identity_basis": "provider_model_id_not_weight_digest",
                "max_requests": self.max_requests, "min_interval_seconds": self.min_interval}

    def assert_unchanged(self):
        # Every response is checked against the requested model ID in evaluate().
        # A hosted backend fingerprint is not a weight hash. Record variation
        # instead of aborting or claiming a pinned, reproducible judge.
        return None

    def runtime_metadata(self):
        if len(self.fingerprints) > 1:
            consistency = "mixed_backend"
        elif self.missing_fingerprints or not self.fingerprints:
            consistency = "unknown_backend"
        else:
            consistency = "single_reported_backend"
        return {"requests_sent": self.requests_sent,
                "provider_fingerprints": sorted(self.fingerprints),
                "missing_fingerprint_responses": self.missing_fingerprints,
                "backend_consistency": consistency,
                "weights_pinned": False}

    def rating_metadata(self):
        return dict(self.last_rating_metadata or {})

    def evaluate(self, data):
        import requests

        self.last_rating_metadata = None
        schema = rating_schema()
        envelope = judge_payload(data)
        # The existing exam is synthetic. Reject oversized payloads rather than
        # truncating evidence or sending unexpected amounts of data.
        prompt = json.dumps(envelope, ensure_ascii=False)
        if len(prompt) > 16000:
            raise ValueError("Remote evaluation payload exceeds limit")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": RUBRIC},
                         {"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_completion_tokens": 1600,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "independent_rating", "strict": True, "schema": schema}},
        }
        for attempt in range(2):
            if self.requests_sent >= self.max_requests:
                raise RuntimeError("Remote evaluation request budget exhausted")
            if self.last_request is not None:
                delay = self.min_interval - (time.monotonic() - self.last_request)
                if delay > 0:
                    time.sleep(delay)
            self.requests_sent += 1
            self.last_request = time.monotonic()
            try:
                response = self.session.post(ENDPOINT, json=body, timeout=self.timeout,
                                             allow_redirects=False)
            except requests.RequestException:
                # Do not include request headers, response content or key in errors.
                raise RuntimeError("Groq network request failed") from None
            if response.status_code != 200:
                if response.status_code == 429 and attempt == 0:
                    try:
                        wait = float(response.headers.get("Retry-After", ""))
                    except (TypeError, ValueError):
                        wait = 0
                    if 0 < wait <= 60:
                        time.sleep(wait)
                        continue
                raise RuntimeError(f"Groq HTTP {response.status_code}; check API access, model and quota")
            try:
                payload = response.json()
                if payload.get("model") != self.model:
                    raise RuntimeError("Groq returned a different model")
                fingerprint = payload.get("system_fingerprint")
                if isinstance(fingerprint, str) and fingerprint:
                    self.fingerprints.add(fingerprint)
                else:
                    fingerprint = None
                    self.missing_fingerprints += 1
                choice = payload["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ValueError("Groq response incomplete")
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("Groq did not return text")
                rating = validate_rating(json.loads(content))
                self.last_rating_metadata = {"provider_fingerprint": fingerprint,
                                             "request_number": self.requests_sent}
                return rating
            except (KeyError, IndexError, TypeError, AttributeError, ValueError):
                if attempt:
                    raise RuntimeError("Groq returned invalid structured output after two attempts") from None
                # Retry protocol failures only, never valid low scores.
        raise RuntimeError("Groq request did not complete")

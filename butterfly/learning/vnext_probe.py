"""Experimental pre-trained brain comparison, isolated from production model slots."""
from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlsplit

from ..config import CONFIG_DIR, ROOT, load_json, save_json
from .generation_diagnostic import diversity
from .independent_evaluation import canonical_tag, fingerprint, model_families, run_evaluation, attach_remote_runtime

OPTIONS = {"temperature": 0, "seed": 41, "num_predict": 160, "num_ctx": 2048}


class LocalChatCandidate:
    def __init__(self, model, base_url, timeout=180, session=None):
        import requests

        url = urlsplit(base_url)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}
                or url.username or url.password or url.path not in {"", "/"}
                or url.query or url.fragment):
            raise ValueError("Candidate Ollama must be on local loopback")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Specify an installed candidate model")
        self.base = base_url.rstrip("/")
        self.model = canonical_tag(model.strip())
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()
        self.session.trust_env = False
        self.row = self._installed()
        info = self._request("/api/show", {"model": self.model})
        if info.get("remote_model") or info.get("remote_host"):
            raise RuntimeError("Remote candidate is not allowed")

    def _request(self, endpoint, body=None):
        import requests

        try:
            response = self.session.request("POST" if body is not None else "GET",
                                            self.base + endpoint, json=body,
                                            timeout=self.timeout, allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeError(f"Local Ollama {endpoint}: HTTP {response.status_code}")
            value = response.json()
        except (requests.RequestException, ValueError):
            raise RuntimeError(f"Local Ollama {endpoint} request failed") from None
        if not isinstance(value, dict):
            raise RuntimeError("Invalid Ollama response")
        return value

    def _installed(self):
        matches = [row for row in self._request("/api/tags").get("models", [])
                   if isinstance(row, dict) and row.get("name") == self.model]
        if len(matches) != 1:
            raise RuntimeError("Candidate model must already be installed; no automatic download")
        row = matches[0]
        if (not row.get("digest") or (row.get("details") or {}).get("format") != "gguf"
                or not model_families(row) or "cloud" in self.model.casefold()):
            raise RuntimeError("Candidate must be a local GGUF model with digest and family")
        return row

    def identity(self):
        details = self.row.get("details") or {}
        return {"backend_id": "ollama_experimental", "model_version": self.model,
                "digest": self.row["digest"], "families": sorted(model_families(self.row)),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "training_supported_by_probe": False}

    def assert_unchanged(self):
        if self._installed()["digest"] != self.row["digest"]:
            raise RuntimeError("Candidate digest changed during probe")

    def generate(self, case):
        messages = [{"role": "system", "content": "Respondé al turno actual usando el contexto cuando corresponda. Si falta un referente, pedí una aclaración específica."}]
        for user, assistant in case["history"]:
            messages.extend([{"role": "user", "content": user},
                             {"role": "assistant", "content": assistant}])
        messages.append({"role": "user", "content": case["current_user_turn"]})
        result = self._request("/api/chat", {"model": self.model, "messages": messages,
                                            "stream": False, "options": dict(OPTIONS),
                                            "keep_alive": "2m"})
        message = result.get("message")
        if (result.get("model") != self.model or result.get("done") is not True
                or not isinstance(message, dict) or not isinstance(message.get("content"), str)
                or message.get("tool_calls")):
            raise RuntimeError("Invalid or incomplete candidate chat response")
        return {"answer": message["content"].strip(), "done_reason": result.get("done_reason"),
                "prompt_tokens": result.get("prompt_eval_count"),
                "output_tokens": result.get("eval_count"),
                "generation_seconds": result.get("total_duration", 0) / 1e9}


def collect(candidate, cases):
    rows = []
    for case in cases:
        rows.append({"case_id": case["case_id"], "question": case["current_user_turn"],
                     **candidate.generate(case)})
    candidate.assert_unchanged()
    return {"schema_version": 1, "status": "generated", "advisory_only": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "exam_sha256": fingerprint(cases),
            "exam_kind": "existing_dialogue_diagnostic_not_sealed",
            "candidate": candidate.identity(), "options": dict(OPTIONS),
            "diversity": diversity(rows), "rows": rows,
            "comparison_limit": "native_chat_template_and_different_token_budget_vs_legacy"}


def evaluate_cached(report, cases, judge):
    if report["exam_sha256"] != fingerprint(cases):
        raise RuntimeError("Candidate report belongs to a different exam")
    answers = {row["case_id"]: row["answer"] for row in report["rows"]}
    if len(answers) != len(cases) or set(answers) != {case["case_id"] for case in cases}:
        raise RuntimeError("Incomplete candidate report")
    evaluation = run_evaluation(judge, cases, {"pretrained_reference": report["candidate"]},
                                lambda _slot, case: answers[case["case_id"]])
    judge.assert_unchanged()
    attach_remote_runtime(evaluation, judge.runtime_metadata())
    return evaluation


def probe(model, *, judge_with_groq=False):
    from ..brain_dialogue_benchmark import build_brain_dialogue_cases
    from .teacher import load_teacher_config

    teacher = load_teacher_config()
    candidate = LocalChatCandidate(model, teacher["ollama"]["base_url"])
    cases = [case.to_dict() for case in build_brain_dialogue_cases()]
    if not cases:
        raise RuntimeError("No diagnostic cases")
    report = collect(candidate, cases)
    path = ROOT / "reports" / "vnext-probe-latest.json"
    report["saved_path"] = path.relative_to(ROOT).as_posix()
    save_json(path, report)
    if judge_with_groq:
        from .groq_judge import GroqJudge
        cfg = load_json(CONFIG_DIR / "independent_evaluation.json")
        remote = cfg["groq"]
        # Same rubric and configured evaluator as the previous legacy reference.
        try:
            judge = GroqJudge(remote["model"], teacher["model"], float(cfg["timeout_seconds"]),
                              max_requests=int(remote["max_requests"]),
                              min_interval=float(remote["min_interval_seconds"]))
            report["independent_evaluation"] = evaluate_cached(report, cases, judge)
            report["status"] = report["independent_evaluation"]["status"]
        except (RuntimeError, OSError, ValueError) as exc:
            report["status"] = "judge_blocked"
            report["judge_error"] = str(exc)
        save_json(path, report)
    return report


def summarize(report):
    summary = {key: value for key, value in report.items() if key not in {"rows", "independent_evaluation"}}
    if "independent_evaluation" in report:
        ev = report["independent_evaluation"]
        summary["independent_evaluation"] = {
            "status": ev["status"], "judge": ev["judge"],
            "calibration_passed": ev["calibration"]["passed"],
            "calibration_cases": len(ev["calibration"]["cases"]),
            "exam_sha256": ev["exam_sha256"], "rubric_sha256": ev["rubric_sha256"],
            "remote_runtime": ev.get("remote_runtime"),
            "results": {slot: {key: value for key, value in row.items() if key != "rows"}
                        for slot, row in ev["results"].items()},
        }
    # Show synthetic candidate responses for immediate inspection.
    summary["answers"] = [{"question": row["question"], "answer": row["answer"],
                           "done_reason": row["done_reason"]} for row in report["rows"]]
    return summary

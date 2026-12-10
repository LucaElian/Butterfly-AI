"""Bounded vNext learning experiment: objective examples, fresh validation, staged memory."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import random
import secrets

from ..config import ROOT, save_json
from .independent_evaluation import fingerprint
from .vnext_probe import LocalChatCandidate

FAMILIES = ("reference", "correction", "ordered_format")
OPTIONS = {"temperature": 0, "seed": 41, "num_ctx": 4096, "num_predict": 96}
SYSTEM = "Respondé al turno actual utilizando el historial. Respetá estrictamente el formato solicitado."
POLICY = "strict_improvement_without_family_regression"


def build_cases(seed):
    """New synthetic IDs per run; disjoint development and validation entities."""
    rng = random.Random(seed)
    result = {"development": [], "validation": []}
    for split, count in (("development", 2), ("validation", 3)):
        for family in FAMILIES:
            for index in range(count):
                prefix = f"{split[0]}{rng.getrandbits(48):012x}"
                names = [f"{prefix}_{suffix}.txt" for suffix in rng.sample(range(10, 99), 3)]
                history = [(f"Tenemos estos archivos en orden: {', '.join(names)}.",
                            f"Anotado: primero {names[0]}, segundo {names[1]}, tercero {names[2]}.")]
                if family == "reference":
                    position = rng.randrange(3)
                    ordinal = ("primero", "segundo", "tercero")[position]
                    prompt = f"¿Cuál es el {ordinal}? Respondé únicamente con el nombre del archivo."
                    expected = names[position]
                elif family == "correction":
                    position = rng.randrange(3)
                    history.append(("Seleccioná los tres para un resumen.", "Seleccionados los tres."))
                    prompt = f"No, cambié de idea: solo el {('primero', 'segundo', 'tercero')[position]}. Escribí únicamente su nombre."
                    expected = names[position]
                else:
                    first, second = rng.sample(range(3), 2)
                    ordinal = ("primero", "segundo", "tercero")
                    prompt = (f"Devolvé el {ordinal[first]} y luego el {ordinal[second]}, "
                              "separados por una barra vertical |, sin espacios ni otra explicación.")
                    expected = names[first] + "|" + names[second]
                result[split].append({"id": f"{split}-{family}-{index}", "family": family,
                                      "history": history, "prompt": prompt, "expected": expected})
    return result


def is_correct(answer, case):
    return isinstance(answer, str) and answer.strip() == case["expected"]


def make_lesson(case):
    # The expected answer is computed from the synthetic task, not teacher confidence.
    return {"family": case["family"], "history": case["history"],
            "prompt": case["prompt"], "answer": case["expected"],
            "verification": "deterministic_synthetic_exact_match"}


def generate(candidate, case, lessons):
    messages = [{"role": "system", "content": SYSTEM}]
    if lessons:
        examples = json.dumps(lessons, ensure_ascii=False)
        messages[0]["content"] += (
            " Los siguientes son ejemplos resueltos de OTRAS tareas, no datos de la tarea actual. "
            "Aprendé el patrón de resolución, no copies nombres ni respuestas: " + examples)
    for user, assistant in case["history"]:
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    messages.append({"role": "user", "content": case["prompt"]})
    result = candidate._request("/api/chat", {"model": candidate.model, "messages": messages,
                                               "stream": False, "keep_alive": "2m",
                                               "options": dict(OPTIONS)})
    message = result.get("message")
    if (result.get("model") != candidate.model or result.get("done") is not True
            or result.get("done_reason") not in {"stop", "length"}
            or not isinstance(message, dict) or message.get("tool_calls")
            or not isinstance(message.get("content"), str)):
        raise RuntimeError("Invalid vNext learning response")
    return message["content"], result["done_reason"]


def assess(cases, generate_answer, lessons_by_family):
    rows = []
    for case in cases:
        lessons = lessons_by_family.get(case["family"], [])
        answer, reason = generate_answer(case, lessons)
        rows.append({"case_id": case["id"], "family": case["family"],
                     "expected": case["expected"], "answer": answer,
                     "done_reason": reason, "correct": reason == "stop" and is_correct(answer, case),
                     "examples_used": len(lessons)})
    return rows


def score(rows):
    by_family = {family: {"correct": 0, "total": 0} for family in FAMILIES}
    for row in rows:
        values = by_family[row["family"]]
        values["total"] += 1
        values["correct"] += int(row["correct"])
    return {"correct": sum(item["correct"] for item in by_family.values()),
            "total": len(rows), "by_family": by_family}


def decide(baseline, adapted):
    if not baseline["total"] or baseline["total"] != adapted["total"]:
        raise ValueError("Validation groups must be nonempty and equally sized")
    if any(baseline["by_family"][family]["total"] != adapted["by_family"][family]["total"]
           for family in FAMILIES):
        raise ValueError("Validation family counts differ")
    if any(adapted["by_family"][family]["correct"] < baseline["by_family"][family]["correct"]
           for family in FAMILIES):
        return "rejected_regression"
    if adapted["correct"] <= baseline["correct"]:
        return "rejected_no_improvement"
    return "accepted_experimental"


def run_cycle(seed, generate_answer):
    cases = build_cases(seed)
    development = assess(cases["development"], generate_answer, {})
    lessons = {}
    for case, row in zip(cases["development"], development):
        if not row["correct"]:
            lessons.setdefault(case["family"], []).append(make_lesson(case))
    # Freeze the lesson set BEFORE any validation response is observed.
    lesson_digest = fingerprint(lessons)
    baseline = assess(cases["validation"], generate_answer, {})
    adapted = assess(cases["validation"], generate_answer, lessons) if lessons else []
    baseline_score = score(baseline)
    adapted_score = score(adapted) if lessons else None
    decision = decide(baseline_score, adapted_score) if lessons else "no_development_failures"
    return {"schema_version": 1, "status": decision, "advisory_only": True,
            "created_at": datetime.now(timezone.utc).isoformat(), "seed": seed,
            "policy": POLICY, "weights_changed": False, "runtime_changed": False,
            "exam_sha256": fingerprint(cases), "lesson_sha256": lesson_digest,
            "options": dict(OPTIONS), "development": {"metrics": score(development), "rows": development},
            "lessons": lessons, "validation_baseline": {"metrics": baseline_score, "rows": baseline},
            "validation_adapted": {"metrics": adapted_score, "rows": adapted},
            "limitations": ["synthetic_exact_match_not_general_intelligence",
                            "family_labels_are_experimental_oracle_not_runtime_routing",
                            "in_context_adaptation_not_weight_training",
                            "fresh_instances_of_public_templates_not_sealed_exam"]}


def diagnose(model, seed=None):
    from .teacher import load_teacher_config
    from ..memory import MemoryStore

    if seed is None:
        seed = secrets.randbits(32)
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    candidate = LocalChatCandidate(model, load_teacher_config()["ollama"]["base_url"])
    report = run_cycle(seed, lambda case, lessons: generate(candidate, case, lessons))
    candidate.assert_unchanged()
    report["candidate"] = candidate.identity()
    path = ROOT / "reports" / "vnext-learning-latest.json"
    report["saved_path"] = path.relative_to(ROOT).as_posix()
    report["staged_packet_id"] = None
    save_json(path, report)
    if report["status"] == "accepted_experimental":
        payload = {"candidate": report["candidate"], "exam_sha256": report["exam_sha256"],
                   "lesson_sha256": report["lesson_sha256"], "lessons": report["lessons"],
                   "policy": POLICY,
                   "baseline": report["validation_baseline"]["metrics"],
                   "adapted": report["validation_adapted"]["metrics"]}
        packet_id = fingerprint(payload)
        MemoryStore().stage_vnext_learning_packet(packet_id, candidate.row["digest"], payload)
        report["staged_packet_id"] = packet_id
        save_json(path, report)
    return report


def summarize(report):
    summary = {key: value for key, value in report.items() if key not in
               {"development", "validation_baseline", "validation_adapted", "lessons"}}
    for key in ("development", "validation_baseline", "validation_adapted"):
        summary[key] = report[key]["metrics"]
    summary["lesson_counts"] = {key: len(value) for key, value in report["lessons"].items()}
    return summary

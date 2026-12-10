"""Bounded vNext learning experiment: objective examples, fresh validation, staged memory."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import random
import re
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


def generate(candidate, case, lessons, feedback=None):
    messages = [{"role": "system", "content": SYSTEM}]
    if lessons:
        examples = json.dumps(lessons, ensure_ascii=False)
        messages[0]["content"] += (
            " Los siguientes son ejemplos resueltos de OTRAS tareas, no datos de la tarea actual. "
            "Aprendé el patrón de resolución, no copies nombres ni respuestas: " + examples)
    for user, assistant in case["history"]:
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    if feedback:
        messages[0]["content"] += " Una comprobación independiente de tu intento anterior indicó: " + feedback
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


MAX_EXAMPLES_PER_FAMILY = 2
SYNTHETIC_NAME = re.compile(r"[dv][0-9a-f]{12}_[0-9]{2}\.txt")


def _names(value):
    return set(SYNTHETIC_NAME.findall(json.dumps(value, ensure_ascii=False)))


def validate_lesson(example):
    """Recheck the original generator's task shape and answer."""
    history = example["history"]
    family = example["family"]
    if len(history) != (2 if family == "correction" else 1):
        return False
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2
           or not all(isinstance(value, str) for value in pair) for pair in history):
        return False
    names = SYNTHETIC_NAME.findall(history[0][0])
    if len(names) != 3 or len(set(names)) != 3 or any(not name.startswith("d") for name in names):
        return False
    if list(history[0]) != [
        f"Tenemos estos archivos en orden: {', '.join(names)}.",
        f"Anotado: primero {names[0]}, segundo {names[1]}, tercero {names[2]}."
    ]:
        return False
    if family == "correction" and list(history[1]) != [
        "Seleccioná los tres para un resumen.", "Seleccionados los tres."
    ]:
        return False
    ordinal = ("primero", "segundo", "tercero")
    for pos in range(3):
        if family == "reference":
            prompt = f"¿Cuál es el {ordinal[pos]}? Respondé únicamente con el nombre del archivo."
            if example["prompt"] == prompt and example["answer"] == names[pos]:
                return True
        elif family == "correction":
            prompt = f"No, cambié de idea: solo el {ordinal[pos]}. Escribí únicamente su nombre."
            if example["prompt"] == prompt and example["answer"] == names[pos]:
                return True
        else:
            for second in range(3):
                if second == pos:
                    continue
                prompt = (f"Devolvé el {ordinal[pos]} y luego el {ordinal[second]}, "
                          "separados por una barra vertical |, sin espacios ni otra explicación.")
                if example["prompt"] == prompt and example["answer"] == names[pos] + "|" + names[second]:
                    return True
    return False


def recover_lessons(packets, model_digest, cases):
    """Select bounded material before observing answers; old pilot packets compatible."""
    current_names = _names(cases)
    selected, used_packets, seen = {}, [], set()
    for packet_id, raw in packets:
        try:
            packet = json.loads(raw)
            if (not isinstance(packet, dict) or fingerprint(packet) != packet_id
                    or packet["candidate"]["digest"] != model_digest
                    or packet["policy"] != POLICY
                    or fingerprint(packet["lessons"]) != packet["lesson_sha256"]
                    or decide(packet["baseline"], packet["adapted"]) != "accepted_experimental"):
                continue
            groups = packet["lessons"]
            if not isinstance(groups, dict):
                continue
            contributed = False
            for family in FAMILIES:
                examples = groups.get(family, [])
                if not isinstance(examples, list):
                    continue
                for example in examples:
                    if len(selected.get(family, [])) >= MAX_EXAMPLES_PER_FAMILY:
                        break
                    if (not isinstance(example, dict)
                            or set(example) != {"family", "history", "prompt", "answer", "verification"}
                            or example["family"] != family
                            or example["verification"] != "deterministic_synthetic_exact_match"
                            or not isinstance(example["history"], (list, tuple))
                            or not isinstance(example["prompt"], str)
                            or not isinstance(example["answer"], str)
                            or len(json.dumps(example, ensure_ascii=False)) > 1200
                            or not _names(example) or current_names & _names(example)
                            or not validate_lesson(example)):
                        continue
                    digest = fingerprint(example)
                    if digest in seen:
                        continue
                    seen.add(digest)
                    selected.setdefault(family, []).append(example)
                    contributed = True
            if contributed:
                used_packets.append(packet_id)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return selected, used_packets


def run_cycle(seed, generate_answer, packets=(), model_digest=None):
    cases = build_cases(seed)
    prior, packet_ids = recover_lessons(packets, model_digest, cases)
    development = assess(cases["development"], generate_answer, prior)
    # Freeze recovered and fresh examples before observing validation.
    lessons = {family: list(examples) for family, examples in prior.items()}
    new_counts = {}
    for case, row in zip(cases["development"], development):
        if not row["correct"]:
            family = case["family"]
            lessons.setdefault(family, []).append(make_lesson(case))
            lessons[family] = lessons[family][-MAX_EXAMPLES_PER_FAMILY:]
            new_counts[family] = new_counts.get(family, 0) + 1
    lesson_digest = fingerprint(lessons)
    baseline = assess(cases["validation"], generate_answer, {})
    recalled = assess(cases["validation"], generate_answer, prior) if prior else []
    adapted = (recalled if prior and lesson_digest == fingerprint(prior)
               else assess(cases["validation"], generate_answer, lessons) if lessons else [])
    baseline_score = score(baseline)
    recalled_score = score(recalled) if prior else None
    adapted_score = score(adapted) if lessons else None
    decision = decide(baseline_score, adapted_score) if lessons else "no_development_failures"
    if prior and decision == "accepted_experimental" and new_counts:
        if decide(recalled_score, adapted_score) != "accepted_experimental":
            decision = "rejected_no_incremental_improvement"
    if prior and not new_counts:
        decision = {"accepted_experimental": "retained_experimental",
                    "rejected_regression": "retention_regression",
                    "rejected_no_improvement": "retention_not_demonstrated"}[decision]
    return {"schema_version": 2, "status": decision, "advisory_only": True,
            "created_at": datetime.now(timezone.utc).isoformat(), "seed": seed,
            "policy": POLICY, "weights_changed": False, "runtime_changed": False,
            "exam_sha256": fingerprint(cases), "lesson_sha256": lesson_digest,
            "options": dict(OPTIONS), "development": {"metrics": score(development), "rows": development},
            "lessons": lessons, "recovered_packet_ids": packet_ids,
            "recovered_lesson_counts": {key: len(value) for key, value in prior.items()},
            "new_lesson_counts": new_counts,
            "validation_recalled": {"metrics": recalled_score, "rows": recalled},
            "validation_baseline": {"metrics": baseline_score, "rows": baseline},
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
    store = MemoryStore()
    digest = candidate.row["digest"]
    packets = store.vnext_learning_packets(digest)
    report = run_cycle(seed, lambda case, lessons: generate(candidate, case, lessons), packets, digest)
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
        store.stage_vnext_learning_packet(packet_id, digest, payload)
        report["staged_packet_id"] = packet_id
        save_json(path, report)
    return report


def summarize(report):
    summary = {key: value for key, value in report.items() if key not in
               {"development", "validation_baseline", "validation_recalled", "validation_adapted", "lessons"}}
    for key in ("development", "validation_baseline", "validation_recalled", "validation_adapted"):
        summary[key] = report[key]["metrics"]
    summary["lesson_counts"] = {key: len(value) for key, value in report["lessons"].items()}
    return summary

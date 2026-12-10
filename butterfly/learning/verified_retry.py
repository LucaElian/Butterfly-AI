"""Verifier-first retries for objective tasks only. No production chat integration."""
from __future__ import annotations

import json
from collections import Counter

from .vnext_transfer import metrics, selector_input, validate_selection

POLICY = "verify_first_then_bounded_matched_retries_v1"
FEEDBACK = {
    "format": "La respuesta no respeta exactamente el formato pedido. Revisá mayúsculas, puntuación y texto adicional.",
    "content_or_other": "La respuesta no pasó la comprobación. Revisá la petición, los datos y su orden.",
    "incomplete": "La respuesta quedó incompleta. Revisá la petición y respondé de manera concisa.",
}


def verify_exact(answer, reason, expected):
    if reason != "stop":
        return "incomplete"
    if not isinstance(answer, str):
        return "content_or_other"
    if answer.strip() == expected:
        return "pass"
    # Diagnostic only; never relax exact-match acceptance or silently rewrite output.
    if answer.strip().rstrip(".").casefold() == expected.casefold():
        return "format"
    return "content_or_other"


def observation(answer, reason, expected):
    failure = verify_exact(answer, reason, expected)
    return {"answer": answer, "done_reason": reason, "correct": failure == "pass",
            "verification": failure}


def run_verified_retry(cases, pool, choose, answer):
    """answer(case, examples, feedback) is an isolated inference callback.

    Expected values remain in the harness. Both retry arms receive the same
    coarse verifier feedback. Only a passing result is accepted.
    """
    rows = []
    for case in cases:
        expected = case["expected"]
        raw, reason = answer(case, [], None)
        baseline = observation(raw, reason, expected)
        plain, assisted = baseline, baseline
        ids, error = [], None
        if not baseline["correct"]:
            feedback = FEEDBACK[baseline["verification"]]
            try:
                if pool:
                    ids = validate_selection(json.dumps({"ids": choose(selector_input(case, pool), pool)}), pool)
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
            raw, reason = answer(case, [], feedback)
            plain = observation(raw, reason, expected)
            if ids:
                raw, reason = answer(case, [pool[key] for key in ids], feedback)
                assisted = observation(raw, reason, expected)
            else:
                assisted = plain
        # Compare separate matched retry arms. The guarded union is an upper
        # bound available only when an independent correctness verifier exists.
        final = baseline if baseline["correct"] else plain if plain["correct"] else assisted
        rows.append({"case_id": case["id"], "group": case["group"], "prompt": case["prompt"],
                     "expected": expected, "selected_ids": ids, "selector_error": error,
                     "baseline": baseline, "plain_retry": plain,
                     "retrieval": assisted, "guarded_final": final,
                     "accepted": final["correct"]})
    base = metrics(rows, "baseline")
    plain = metrics(rows, "plain_retry")
    assisted = metrics(rows, "retrieval")
    final = metrics(rows, "guarded_final")
    errors = sum(row["selector_error"] is not None for row in rows)
    benefit = sum(bool(row["selected_ids"]) and row["retrieval"]["correct"] and
                  not row["plain_retry"]["correct"] for row in rows)
    harm = sum(bool(row["selected_ids"]) and row["plain_retry"]["correct"] and
               not row["retrieval"]["correct"] for row in rows)
    unnecessary = sum(row["group"] == "unrelated_control" and bool(row["selected_ids"]) for row in rows)
    status = ("selector_incomplete" if errors else
              "memory_benefit_experimental" if benefit > harm and not unnecessary else
              "memory_benefit_not_demonstrated")
    return {"status": status, "policy": POLICY,
            "baseline": base, "plain_retry": plain, "retrieval": assisted, "guarded_final": final,
            "baseline_failure_types": dict(Counter(row["baseline"]["verification"] for row in rows if not row["baseline"]["correct"])),
            "cases_with_retrieval": sum(bool(row["selected_ids"]) for row in rows),
            "memory_only_rescues": benefit, "memory_retry_losses": harm,
            "unnecessary_retrieval": unnecessary, "selector_errors": errors,
            "case_regressions": sum(row["baseline"]["correct"] and not row["guarded_final"]["correct"] for row in rows),
            "unresolved_cases": sum(not row["accepted"] for row in rows),
            "verification_scope": "synthetic_expected_answers_not_available_for_general_chat",
            "rows": rows}

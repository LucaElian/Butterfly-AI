from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
import re
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from .alignment_data import AssistantOnlyDialogueDataset
from .checkpoint import load_entry
from .config import ROOT, save_json
from .dialogue_curriculum import render_dialogue_model_prompt
from .generation import generate
from .learning.study_exam import study_microbenchmark
from .registry import get_active_entry, get_candidate_entry, get_lab_entry, get_seed_entry
from .runtime import _extract_neural_answer
from .training.runtime import best_device, configure_cpu


@dataclass(frozen=True)
class BindingCase:
    case_id: str
    split: str
    group: str
    level: int
    family: str
    key: str
    value: str
    wording_id: str
    history: tuple[tuple[str, str], ...]
    current_user_turn: str
    distractors: tuple[tuple[str, str], ...]
    seed: int

    def pair(self) -> tuple[str, str, str]:
        return (self.family, self.key, self.value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FAMILIES = {
    "person_color": {
        "keys": ("Ana", "Beto", "Ciro", "Dina", "Elena", "Fede", "Gala", "Hugo", "Iris", "Nico", "Omar", "Pia"),
        "heldout_keys": ("Rita", "Santi", "Uma", "Vera"),
        "values": ("rojo", "azul", "verde", "lila", "gris", "dorado", "negro", "blanco"),
        "heldout_values": ("celeste", "violeta", "marron"),
        "statement": "La clave de {key} es {value}.",
        "question": ("Cual es la clave de {key}?", "Que clave tiene {key}?", "Decime la clave de {key}.", "La clave de {key} cual era?"),
        "heldout_question": ("Que dato quedo para {key}?", "Me repetis la clave asociada a {key}?"),
    },
    "object_number": {
        "keys": ("Zeta", "Kilo", "Mora", "Tango", "Beta", "Delta", "Nube", "Rama", "Sello", "Tiza", "Vela", "Yunque"),
        "heldout_keys": ("Quipu", "Lince", "Faro", "Domo"),
        "values": ("13", "24", "37", "42", "58", "61", "75", "86"),
        "heldout_values": ("91", "104", "118"),
        "statement": "El codigo de {key} es {value}.",
        "question": ("Que codigo usa {key}?", "Cual era el codigo de {key}?", "Decime el codigo de {key}.", "{key} tenia que codigo?"),
        "heldout_question": ("Que numero quedo pegado a {key}?", "Me pasas el codigo asignado a {key}?"),
    },
    "file_label": {
        "keys": ("alpha.txt", "beta.txt", "gamma.txt", "notas.md", "tarea.md", "resumen.md", "plan.json", "datos.csv", "foto.png", "audio.wav", "main.py", "readme.md"),
        "heldout_keys": ("final.docx", "tabla.xlsx", "script.ps1", "mapa.svg"),
        "values": ("urgente", "archivo", "pausa", "revisar", "guardar", "externo", "local", "manual"),
        "heldout_values": ("privado", "temporal", "publico"),
        "statement": "El archivo {key} lleva la etiqueta {value}.",
        "question": ("Que etiqueta tiene {key}?", "Cual era la etiqueta de {key}?", "Decime la etiqueta de {key}.", "{key} quedo con que etiqueta?"),
        "heldout_question": ("Como quedo marcado {key}?", "Que marca tenia asignada {key}?"),
    },
    "city_code": {
        "keys": ("Noravia", "Talmeria", "Zarbelia", "Ormavia", "Veloria", "Tarsenia", "Lumora", "Cedria", "Bravia", "Solmia", "Ravena", "Marnox"),
        "heldout_keys": ("Beloria", "Xandia", "Novaris", "Auralia"),
        "values": ("AX", "BR", "C7", "D4", "K9", "L2", "M5", "Q8"),
        "heldout_values": ("R6", "T3", "V1"),
        "statement": "La ciudad ficticia {key} usa el codigo {value}.",
        "question": ("Que codigo usa {key}?", "Cual era el codigo de {key}?", "Decime el codigo de {key}.", "{key} tenia que codigo?"),
        "heldout_question": ("Que identificador quedo para {key}?", "Me repetis el codigo local de {key}?"),
    },
    "variable_value": {
        "keys": ("foo", "bar", "token", "modo", "nivel", "ruta", "indice", "estado", "perfil", "llave", "puerto", "fase"),
        "heldout_keys": ("alias", "umbral", "region", "marca"),
        "values": ("alfa", "bravo", "charlie", "delta", "eco", "foxtrot", "hotel", "india"),
        "heldout_values": ("juliet", "kilo", "lima"),
        "statement": "La variable {key} vale {value}.",
        "question": ("Cuanto vale {key}?", "Que valor tiene {key}?", "Decime el valor de {key}.", "{key} valia que?"),
        "heldout_question": ("Que quedo guardado en {key}?", "Me repetis el valor asignado a {key}?"),
    },
    "animal_name": {
        "keys": ("perro", "gato", "loro", "pez", "conejo", "caballo", "tortuga", "delfin", "pato", "zorro", "burro", "rana"),
        "heldout_keys": ("huron", "cisne", "puma", "tiburon"),
        "values": ("Luna", "Milo", "Nala", "Tomi", "Roco", "Kira", "Lolo", "Nina"),
        "heldout_values": ("Uma", "Tina", "Rex"),
        "statement": "El animal {key} se llama {value}.",
        "question": ("Como se llama el {key}?", "Que nombre tiene el {key}?", "Decime el nombre del {key}.", "El {key} tenia que nombre?"),
        "heldout_question": ("Que nombre quedo para el {key}?", "Me repetis como llamamos al {key}?"),
    },
}

ACKS = ("Entendido.", "Lo tengo presente.", "Queda anotado.", "Ok, guardo ese dato.")
FILLER_TURNS = (("Seguimos con otra cosa un segundo.", "Dale, sigo atento."), ("Ahora voy a preguntarte por eso.", "Listo."))
GENERIC_PATTERNS = ("hola", "buenas", "en que te puedo ayudar", "un archivo es", "un parametro es", "un placer", "no puedo determinarlo")


def _stable_int(*parts: object) -> int:
    value = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]
    return int(value, 16)


def _norm(text: str) -> str:
    text = str(text or "").casefold()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_answer(text: str) -> str:
    value = _norm(text)
    value = re.sub(r"^(la|el|valor|codigo|clave|etiqueta|nombre|es|era|vale|tiene)\s+", "", value)
    return value.strip(" .")


def _all_train_pairs() -> set[tuple[str, str, str]]:
    pairs: set[tuple[str, str, str]] = set()
    for family, spec in FAMILIES.items():
        keys = spec["keys"]
        values = spec["values"]
        for i, key in enumerate(keys):
            for offset in (0, 3, 5):
                pairs.add((family, key, values[(i + offset) % len(values)]))
    return pairs


RESERVED_UNSEEN_PAIRS = {
    (family, key, value)
    for family, spec in FAMILIES.items()
    for key, value in zip(spec["keys"][:6], reversed(spec["values"][:6]))
    if (family, key, value) not in _all_train_pairs()
}


def _statement(family: str, key: str, value: str) -> str:
    return FAMILIES[family]["statement"].format(key=key, value=value)


def _question(family: str, key: str, wording_index: int, heldout_wording: bool = False) -> tuple[str, str]:
    spec = FAMILIES[family]
    wordings = spec["heldout_question"] if heldout_wording else spec["question"]
    wording_id = ("heldout" if heldout_wording else "train") + f"-{wording_index % len(wordings)}"
    return wording_id, wordings[wording_index % len(wordings)].format(key=key)


def _make_case(
    *,
    split: str,
    group: str,
    level: int,
    family: str,
    key: str,
    value: str,
    wording_index: int,
    heldout_wording: bool,
    distractors: tuple[tuple[str, str], ...],
    seed: int,
) -> BindingCase:
    statement_parts = [_statement(family, key, value)]
    statement_parts.extend(_statement(family, dkey, dvalue) for dkey, dvalue in distractors)
    if level == 1:
        history = ((statement_parts[0], ACKS[seed % len(ACKS)]),)
    elif level == 2:
        history = ((" ".join(statement_parts), ACKS[seed % len(ACKS)]),)
    elif level == 3:
        history = ((statement_parts[0], ACKS[seed % len(ACKS)]), FILLER_TURNS[seed % len(FILLER_TURNS)])
    else:
        raise ValueError(f"Unknown level: {level}")
    wording_id, question = _question(family, key, wording_index, heldout_wording=heldout_wording)
    digest = hashlib.sha256(f"{split}:{group}:{level}:{family}:{key}:{value}:{wording_id}:{seed}".encode("utf-8")).hexdigest()[:16]
    return BindingCase(
        case_id=f"cb-{split}-{group.lower()}-{digest}",
        split=split,
        group=group,
        level=level,
        family=family,
        key=key,
        value=value,
        wording_id=wording_id,
        history=history,
        current_user_turn=question,
        distractors=distractors,
        seed=seed,
    )


def _sample_distractors(rng: random.Random, family: str, key: str, value: str, count: int) -> tuple[tuple[str, str], ...]:
    spec = FAMILIES[family]
    candidates = [(k, v) for k in spec["keys"] for v in spec["values"] if k != key and v != value]
    rng.shuffle(candidates)
    return tuple(candidates[:count])


def _build_train_cases() -> list[BindingCase]:
    rng = random.Random(11001)
    cases: list[BindingCase] = []
    idx = 0
    for family, spec in FAMILIES.items():
        for key_index, key in enumerate(spec["keys"]):
            for value_index, value in enumerate(spec["values"]):
                pair = (family, key, value)
                if pair in RESERVED_UNSEEN_PAIRS:
                    continue
                if (key_index + value_index) % 3 == 1:
                    continue
                level = (idx % 3) + 1
                distractors = _sample_distractors(rng, family, key, value, 2 if level == 2 else 0)
                cases.append(_make_case(split="train", group="TRAIN", level=level, family=family, key=key, value=value, wording_index=idx, heldout_wording=False, distractors=distractors, seed=idx))
                idx += 1
    rng.shuffle(cases)
    return cases[:384]


def _build_group_cases(group: str, count_per_level: int = 12) -> list[BindingCase]:
    rng = random.Random(_stable_int("context-binding", group))
    cases: list[BindingCase] = []
    families = list(FAMILIES)
    for level in (1, 2, 3):
        for i in range(count_per_level):
            family = families[(i + level) % len(families)]
            spec = FAMILIES[family]
            heldout_wording = group in {"unseen_wording", "unseen_key_wording"}
            if group == "seen_vocab_unseen_pair":
                reserved = sorted(p for p in RESERVED_UNSEEN_PAIRS if p[0] == family)
                _, key, value = reserved[i % len(reserved)]
            elif group == "unseen_key":
                key = spec["heldout_keys"][i % len(spec["heldout_keys"])]
                value = spec["values"][(i * 3 + level) % len(spec["values"])]
            elif group == "unseen_value":
                key = spec["keys"][(i * 5 + level) % len(spec["keys"])]
                value = spec["heldout_values"][i % len(spec["heldout_values"])]
            elif group == "unseen_wording":
                reserved = sorted(p for p in RESERVED_UNSEEN_PAIRS if p[0] == family)
                _, key, value = reserved[(i + 2) % len(reserved)]
            elif group == "unseen_key_wording":
                key = spec["heldout_keys"][(i + level) % len(spec["heldout_keys"])]
                value = spec["values"][(i * 7 + level) % len(spec["values"])]
            else:
                raise ValueError(f"Unknown group: {group}")
            distractors = _sample_distractors(rng, family, key, value, 2 if level == 2 else 0)
            cases.append(_make_case(split="heldout", group=group, level=level, family=family, key=key, value=value, wording_index=i + level, heldout_wording=heldout_wording, distractors=distractors, seed=_stable_int(group, level, i)))
    return cases


def build_context_binding_cases() -> tuple[list[BindingCase], dict[str, list[BindingCase]]]:
    heldouts = {group: _build_group_cases(group) for group in ("seen_vocab_unseen_pair", "unseen_key", "unseen_value", "unseen_wording", "unseen_key_wording")}
    return _build_train_cases(), heldouts


def _row(case: BindingCase) -> dict[str, Any]:
    return {
        "user": render_dialogue_model_prompt(list(case.history), case.current_user_turn),
        "assistant": case.value,
        "family": f"context_binding_{case.family}_level_{case.level}_{case.group}",
        "skill": f"context_binding:{case.family}:level_{case.level}",
        "source": "context_binding_probe_v1",
    }


def _prompt(case: BindingCase) -> str:
    return f"User: {render_dialogue_model_prompt(list(case.history), case.current_user_turn)}\nButterfly:"


def _score_case(case: BindingCase, answer: str) -> dict[str, Any]:
    low = _norm(answer)
    expected = _norm(case.value)
    cleaned = _clean_answer(answer)
    exact = cleaned == expected or low.startswith(expected + " ") or low == expected
    expected_present = expected in low.split() or expected == low
    distractor_values = {_norm(v) for _k, v in case.distractors}
    distractor_hits = sorted(v for v in distractor_values if v and (low == v or low.startswith(v + " ") or f" {v} " in f" {low} "))
    generic = any(pattern in low for pattern in GENERIC_PATTERNS)
    history_usage = expected_present and not generic
    return {
        "exact": exact,
        "expected_present": expected_present,
        "history_usage": history_usage,
        "generic": generic,
        "distractor_hits": distractor_hits,
        "distractor_resistant": not distractor_hits,
        "context_drop": not expected_present,
    }


def _evaluate_cases(model, tokenizer, cases: list[BindingCase]) -> dict[str, Any]:
    rows = []
    for case in cases:
        prompt = _prompt(case)
        output = generate(model, prompt, tokenizer, max_new_tokens=12, temperature=0.1, top_k=1, repetition_penalty=1.05, min_new_tokens=1)
        answer = _extract_neural_answer(output, prompt).strip()
        rows.append({"case": case.to_dict(), "answer": answer, "score_detail": _score_case(case, answer)})
    return _summarize_rows(rows)


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    by_level: dict[str, dict[str, int]] = defaultdict(lambda: {"exact": 0, "total": 0})
    for row in rows:
        level = str(row["case"]["level"])
        by_level[level]["exact"] += int(row["score_detail"]["exact"])
        by_level[level]["total"] += 1
    return {
        "cases": total,
        "exact_binding_accuracy": sum(row["score_detail"]["exact"] for row in rows) / max(1, total),
        "history_usage_rate": sum(row["score_detail"]["history_usage"] for row in rows) / max(1, total),
        "distractor_resistance": sum(row["score_detail"]["distractor_resistant"] for row in rows) / max(1, total),
        "generic_fallback_rate": sum(row["score_detail"]["generic"] for row in rows) / max(1, total),
        "context_drop_rate": sum(row["score_detail"]["context_drop"] for row in rows) / max(1, total),
        "level_accuracy": {level: data["exact"] / max(1, data["total"]) for level, data in sorted(by_level.items())},
        "failure_distribution": dict(Counter(_failure(row) for row in rows)),
        "rows": rows,
    }


def _failure(row: dict[str, Any]) -> str:
    s = row["score_detail"]
    if s["exact"]:
        return "SUCCESS"
    if s["distractor_hits"]:
        return "DISTRACTOR_SELECTED"
    if s["generic"]:
        return "GENERIC_ANSWER"
    if s["expected_present"]:
        return "PARTIAL_EXPECTED_PRESENT"
    return "BINDING_MISSED"


def _token_accuracy(logits: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    with torch.no_grad():
        mask = y != -100
        total = int(mask.sum().item())
        if total == 0:
            return {"target_token_accuracy": 0.0, "target_tokens": 0, "target_token_correct": 0}
        pred = logits.argmax(dim=-1)
        correct = int((pred[mask] == y[mask]).sum().item())
        return {"target_token_accuracy": correct / total, "target_tokens": total, "target_token_correct": correct}


def _grad_norm(parameters) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        value = float(param.grad.detach().norm(2).item())
        total += value * value
    return math.sqrt(total)


def dataset_stats(train: list[BindingCase], heldouts: dict[str, list[BindingCase]]) -> dict[str, Any]:
    train_pairs = {case.pair() for case in train}
    all_heldout = [case for cases in heldouts.values() for case in cases]
    return {
        "train_examples": len(train),
        "heldout_examples_by_group": {group: len(cases) for group, cases in heldouts.items()},
        "families": sorted(FAMILIES),
        "levels": sorted({case.level for case in train + all_heldout}),
        "train_seed": 11001,
        "heldout_seed_namespace": "context-binding:<group>",
        "train_pairs": len(train_pairs),
        "reserved_unseen_pairs": len(RESERVED_UNSEEN_PAIRS),
        "train_keys": sum(len(spec["keys"]) for spec in FAMILIES.values()),
        "heldout_keys": sum(len(spec["heldout_keys"]) for spec in FAMILIES.values()),
        "train_values": sum(len(spec["values"]) for spec in FAMILIES.values()),
        "heldout_values": sum(len(spec["heldout_values"]) for spec in FAMILIES.values()),
        "train_wordings_per_family": {family: len(spec["question"]) for family, spec in FAMILIES.items()},
        "heldout_wordings_per_family": {family: len(spec["heldout_question"]) for family, spec in FAMILIES.items()},
    }


def leakage_audit(train: list[BindingCase], heldouts: dict[str, list[BindingCase]]) -> dict[str, Any]:
    train_pairs = {case.pair() for case in train}
    train_keys = {(case.family, case.key) for case in train}
    train_values = {(case.family, case.value) for case in train}
    train_wordings = {(case.family, case.wording_id) for case in train}
    issues = {"seen_vocab_unseen_pair_pair_leaks": [], "unseen_key_leaks": [], "unseen_value_leaks": [], "unseen_wording_leaks": [], "unseen_key_wording_key_leaks": []}
    for case in heldouts["seen_vocab_unseen_pair"]:
        if case.pair() in train_pairs:
            issues["seen_vocab_unseen_pair_pair_leaks"].append(case.case_id)
    for case in heldouts["unseen_key"]:
        if (case.family, case.key) in train_keys:
            issues["unseen_key_leaks"].append(case.case_id)
    for case in heldouts["unseen_value"]:
        if (case.family, case.value) in train_values:
            issues["unseen_value_leaks"].append(case.case_id)
    for group in ("unseen_wording", "unseen_key_wording"):
        for case in heldouts[group]:
            if (case.family, case.wording_id) in train_wordings:
                issues["unseen_wording_leaks"].append(case.case_id)
    for case in heldouts["unseen_key_wording"]:
        if (case.family, case.key) in train_keys:
            issues["unseen_key_wording_key_leaks"].append(case.case_id)
    return {**issues, "passed": not any(issues.values())}


def _eval_checkpoint(model, tokenizer, train_sample: list[BindingCase], heldouts: dict[str, list[BindingCase]], fixed_cases: list[BindingCase], step: int, study: dict[str, Any] | None) -> dict[str, Any]:
    train_eval = _evaluate_cases(model, tokenizer, train_sample)
    groups = {group: _evaluate_cases(model, tokenizer, cases) for group, cases in heldouts.items()}
    fixed = _evaluate_cases(model, tokenizer, fixed_cases)
    return {
        "step": step,
        "train_generated": {k: v for k, v in train_eval.items() if k != "rows"},
        "groups": {group: {k: v for k, v in report.items() if k != "rows"} for group, report in groups.items()},
        "study": study,
        "qualitative_outputs": [
            {
                "group": row["case"]["group"],
                "level": row["case"]["level"],
                "family": row["case"]["family"],
                "history": row["case"]["history"],
                "current_user_turn": row["case"]["current_user_turn"],
                "expected": row["case"]["value"],
                "answer": row["answer"],
                "score_detail": row["score_detail"],
            }
            for row in fixed["rows"]
        ],
    }


def _success_decision(eval_curve: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
    last = eval_curve[-1]
    groups = last["groups"]
    unseen_pair = groups["seen_vocab_unseen_pair"]["exact_binding_accuracy"]
    unseen_key = groups["unseen_key"]["exact_binding_accuracy"]
    unseen_wording = groups["unseen_wording"]["exact_binding_accuracy"]
    generated = last["train_generated"]["exact_binding_accuracy"]
    confirmed = generated >= 0.70 and unseen_pair >= 0.50 and unseen_wording >= 0.30
    return {
        "result": "CONTEXT_BINDING_CAPACITY_CONFIRMED" if confirmed else "CONTEXT_BINDING_CAPACITY_NOT_CONFIRMED",
        "confirmed": confirmed,
        "stop_reason": stop_reason,
        "train_generated": generated,
        "unseen_pair_accuracy": unseen_pair,
        "unseen_key_accuracy": unseen_key,
        "unseen_wording_accuracy": unseen_wording,
        "summary": "Binding transferred to held-out procedural cases." if confirmed else "Binding did not transfer clearly enough; inspect attention/plasticity before scaling semantic dialogue.",
    }


def run_context_binding_probe() -> dict[str, Any]:
    started = time.strftime("%Y%m%d-%H%M%S")
    train, heldouts = build_context_binding_cases()
    audit = leakage_audit(train, heldouts)
    if not audit["passed"]:
        raise RuntimeError(f"Context binding leakage audit failed: {audit}")
    device = best_device()
    threads = configure_cpu()
    seed_entry = get_seed_entry()
    if not seed_entry:
        raise RuntimeError("No seed model registered")
    model, _payload, tokenizer = load_entry(seed_entry, device=device)
    train_ds = AssistantOnlyDialogueDataset([_row(case) for case in train], tokenizer, seq_len=256)
    loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    config = {
        "mode": "scratch_no_registry_candidate",
        "max_steps": 320,
        "eval_every_steps": 40,
        "study_every_steps": 80,
        "batch_size": 8,
        "seq_len": 256,
        "lr": 8e-5,
        "weight_decay": 0.01,
        "clip_grad_norm": 1.0,
        "early_stop_min_steps": 120,
        "early_stop_patience": 4,
        "study_regression_stop": 0.08,
        "generation": {"temperature": 0.1, "top_k": 1, "max_new_tokens": 12, "repetition_penalty": 1.05},
        "trainable_layers": "all",
    }
    train_sample = train[:72]
    fixed_cases = []
    for cases in heldouts.values():
        fixed_cases.extend(cases[:3])
    study0 = study_microbenchmark(model, tokenizer)
    eval_curve = [_eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, 0, study0)]
    print("context_binding step 0: " + " ".join(f"{g}={r['exact_binding_accuracy']:.3f}" for g, r in eval_curve[-1]["groups"].items()) + f" study={study0.get('study_score')}", flush=True)

    for param in model.parameters():
        param.requires_grad = True
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    loss_curve = []
    token_accuracy_curve = []
    grad_curve = []
    best_unseen_pair = 0.0
    bad_evals = 0
    stop_reason = "max_steps"
    it = iter(loader)
    step = 0
    for step in range(1, int(config["max_steps"]) + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x = x.to(device)
        y = y.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, loss = model(x, y)
        if not torch.isfinite(loss):
            stop_reason = "non_finite_loss"
            break
        loss.backward()
        raw_grad = _grad_norm([p for p in model.parameters() if p.requires_grad])
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(config["clip_grad_norm"]))
        opt.step()
        if step == 1 or step % 20 == 0:
            loss_curve.append({"step": step, "loss": float(loss.item()), "lr": float(config["lr"])})
            token_accuracy_curve.append({"step": step, **_token_accuracy(logits.detach(), y)})
            grad_curve.append({"step": step, "global_grad_norm_before_clip": raw_grad})
        if step % int(config["eval_every_steps"]) == 0:
            study = study_microbenchmark(model, tokenizer) if step % int(config["study_every_steps"]) == 0 else None
            checkpoint = _eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, step, study)
            eval_curve.append(checkpoint)
            unseen_pair = checkpoint["groups"]["seen_vocab_unseen_pair"]["exact_binding_accuracy"]
            if unseen_pair > best_unseen_pair + 1e-9:
                best_unseen_pair = unseen_pair
                bad_evals = 0
            else:
                bad_evals += 1
            study_score = None if study is None else study.get("study_score")
            print("context_binding step " + str(step) + ": train=" + f"{checkpoint['train_generated']['exact_binding_accuracy']:.3f}" + " " + " ".join(f"{g}={r['exact_binding_accuracy']:.3f}" for g, r in checkpoint["groups"].items()) + f" study={study_score}", flush=True)
            if study_score is not None and study0.get("study_score") is not None and study_score < float(study0["study_score"]) - float(config["study_regression_stop"]):
                stop_reason = "study_regression"
                break
            if step >= int(config["early_stop_min_steps"]) and bad_evals >= int(config["early_stop_patience"]):
                stop_reason = "unseen_pair_plateau"
                break
    final_study = study_microbenchmark(model, tokenizer)
    final_eval = _eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, step, final_study)
    if eval_curve[-1]["step"] == step:
        eval_curve[-1] = final_eval
    else:
        eval_curve.append(final_eval)
    report = {
        "schema_version": 1,
        "milestone": "Context Binding Probe v1",
        "started_at": started,
        "source_checkpoint": seed_entry,
        "dataset": dataset_stats(train, heldouts),
        "leakage_audit": audit,
        "config": config,
        "training": {
            "device": device,
            "cpu_threads": threads,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "target_tokens_total_dataset": train_ds.answer_tokens,
            "dataset_truncated_rows": train_ds.truncated,
            "steps_executed": step,
            "stop_reason": stop_reason,
            "loss_curve": loss_curve,
            "target_token_accuracy_curve": token_accuracy_curve,
            "gradient_curve": grad_curve,
            "eval_curve": eval_curve,
        },
        "decision": _success_decision(eval_curve, stop_reason),
        "candidate_decision": {
            "mode": "scratch_no_registered_candidate",
            "candidate_registered": False,
            "official_mutating_evaluation_ran": False,
            "result": "NO_CANDIDATE_CONTEXT_BINDING_PROBE",
            "skill_credit_used": False,
            "reason": "Context Binding Probe v1 is diagnostic; no LAB/ACTIVE mutation was attempted.",
        },
        "final_slots": {"active": get_active_entry(), "lab": get_lab_entry(), "candidate": get_candidate_entry()},
    }
    path = ROOT / "reports" / f"context-binding-probe-{started}.json"
    save_json(path, report)
    report["saved_path"] = str(path)
    return report


def print_context_binding_benchmark() -> int:
    train, heldouts = build_context_binding_cases()
    audit = leakage_audit(train, heldouts)
    device = best_device()
    seed = get_seed_entry()
    if not seed:
        raise RuntimeError("No seed model")
    model, _payload, tokenizer = load_entry(seed, device=device)
    report = {
        "schema_version": 1,
        "benchmark": "context_binding_probe_v1",
        "training_ran": False,
        "model_version": seed.get("version"),
        "model_status": seed.get("status"),
        "device": device,
        "dataset": dataset_stats(train, heldouts),
        "leakage_audit": audit,
        "groups": {group: {k: v for k, v in _evaluate_cases(model, tokenizer, cases).items() if k != "rows"} for group, cases in heldouts.items()},
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def print_context_binding_probe() -> int:
    report = run_context_binding_probe()
    last = report["training"]["eval_curve"][-1]
    summary = {
        "saved_path": report["saved_path"],
        "dataset": report["dataset"],
        "leakage_audit_passed": report["leakage_audit"]["passed"],
        "config": report["config"],
        "steps_executed": report["training"]["steps_executed"],
        "stop_reason": report["training"]["stop_reason"],
        "train_generated": last["train_generated"],
        "groups": last["groups"],
        "study_initial": report["training"]["eval_curve"][0]["study"],
        "study_final": last["study"],
        "loss_curve": report["training"]["loss_curve"],
        "target_token_accuracy_curve": report["training"]["target_token_accuracy_curve"],
        "decision": report["decision"],
        "candidate_decision": report["candidate_decision"],
        "active": (report["final_slots"]["active"] or {}).get("version"),
        "lab": (report["final_slots"]["lab"] or {}).get("version"),
        "candidate": report["final_slots"]["candidate"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


__all__ = ["BindingCase", "build_context_binding_cases", "dataset_stats", "leakage_audit", "run_context_binding_probe", "print_context_binding_benchmark", "print_context_binding_probe"]

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .alignment_data import AssistantOnlyDialogueDataset
from .brain_dialogue_benchmark import run_brain_dialogue_benchmark
from .checkpoint import load_entry
from .config import ROOT, save_json
from .dialogue_curriculum import render_dialogue_model_prompt
from .dialogue_dataset import HELD_OUT_DIALOGUES, TRAIN_DIALOGUES
from .dialogue_stress import build_dialogue_stress_dataset
from .generation import generate
from .learning.evaluator import behavior_benchmark
from .learning.study_exam import study_microbenchmark
from .registry import get_active_entry, get_candidate_entry, get_lab_entry, get_seed_entry
from .runtime import _extract_neural_answer
from .training.runtime import best_device, configure_cpu


@dataclass(frozen=True)
class Stage1Case:
    case_id: str
    skill: str
    topic: str
    category: str
    history: tuple[tuple[str, str], ...]
    current_user_turn: str
    target: str
    required: tuple[str, ...]
    split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TRAIN_TOPICS = (
    ("variable", "programacion", "una variable guarda un dato con un nombre", "variable"),
    ("HTTP", "computacion", "HTTP permite pedir y recibir datos entre cliente y servidor", "http"),
    ("bicicleta", "objetos cotidianos", "una bicicleta sirve para moverse usando pedales", "bicicleta"),
    ("plaza", "lugares", "una plaza es un espacio publico para descansar o reunirse", "plaza"),
    ("perro", "animales", "un perro es un animal domestico que suele convivir con personas", "perro"),
    ("API", "computacion", "una API conecta programas con reglas claras", "api"),
    ("clase en Java", "programacion", "una clase en Java describe objetos con datos y metodos", "clase"),
    ("montania", "lugares", "una montania es una elevacion grande del terreno", "montania"),
    ("teclado", "objetos cotidianos", "un teclado permite escribir instrucciones o texto", "teclado"),
    ("memoria RAM", "computacion", "la RAM guarda datos temporales mientras un programa corre", "ram"),
    ("gato", "animales", "un gato es un animal agil y curioso", "gato"),
    ("arbol", "conceptos simples", "un arbol crece con raiz tronco ramas y hojas", "arbol"),
    ("SQL", "programacion", "SQL sirve para consultar y modificar datos en tablas", "sql"),
    ("puente", "lugares", "un puente conecta dos zonas separadas", "puente"),
    ("cache", "computacion", "una cache guarda datos para reutilizarlos mas rapido", "cache"),
    ("libro", "objetos cotidianos", "un libro organiza ideas o historias en paginas", "libro"),
    ("nube", "conceptos simples", "una nube junta gotas pequenas de agua en el cielo", "nube"),
    ("Docker", "computacion", "Docker empaqueta aplicaciones en contenedores", "docker"),
    ("funcion", "programacion", "una funcion agrupa pasos reutilizables", "funcion"),
    ("rio", "lugares", "un rio es una corriente natural de agua", "rio"),
    ("mesa", "objetos cotidianos", "una mesa sostiene objetos para trabajar o comer", "mesa"),
    ("base de datos", "computacion", "una base de datos organiza informacion para consultarla", "base"),
    ("ave", "animales", "un ave tiene plumas y muchas pueden volar", "ave"),
    ("energia", "conceptos simples", "la energia permite que algo produzca cambios o movimiento", "energia"),
)

HELDOUT_TOPICS = (
    ("Git", "programacion", "Git guarda historial de cambios de un proyecto", "git"),
    ("router", "computacion", "un router dirige trafico entre redes", "router"),
    ("cafetera", "objetos cotidianos", "una cafetera prepara cafe calentando agua", "cafetera"),
    ("biblioteca", "lugares", "una biblioteca guarda libros y material de consulta", "biblioteca"),
    ("caballo", "animales", "un caballo es un animal fuerte usado para transporte o trabajo", "caballo"),
    ("array", "programacion", "un array guarda elementos en posiciones ordenadas", "array"),
    ("firewall", "computacion", "un firewall filtra conexiones para proteger una red", "firewall"),
    ("parque", "lugares", "un parque es un espacio verde para caminar o descansar", "parque"),
    ("lapiz", "objetos cotidianos", "un lapiz sirve para escribir o dibujar", "lapiz"),
    ("tortuga", "animales", "una tortuga tiene caparazon y se mueve despacio", "tortuga"),
    ("algoritmo", "programacion", "un algoritmo es una serie de pasos para resolver algo", "algoritmo"),
    ("servidor", "computacion", "un servidor responde pedidos de otros equipos", "servidor"),
    ("estacion", "lugares", "una estacion organiza salidas y llegadas de transporte", "estacion"),
    ("silla", "objetos cotidianos", "una silla sirve para sentarse", "silla"),
    ("delfin", "animales", "un delfin es un mamifero marino inteligente", "delfin"),
    ("gravedad", "conceptos simples", "la gravedad atrae los cuerpos entre si", "gravedad"),
)

FOLLOW_UP_TURNS = (
    "me quedo una duda de lo anterior", "me explicas la utilidad de esa idea",
    "como se usa en la practica", "que tendria que recordar de eso",
    "decilo mas facil sin cambiar de tema", "que ejemplo simple tiene",
    "por donde sigo con esa idea", "que problema resuelve eso",
    "sumame un detalle practico", "bajalo a algo cotidiano",
    "que significa eso en pocas palabras", "cerrame esa idea",
)

TOPIC_CONTINUITY_TURNS = (
    "mantenete en ese asunto", "continua la misma linea",
    "agrega otro punto sin saltar", "seguimos hablando de lo mismo",
    "dame una segunda idea relacionada", "no abras otro tema todavia",
    "quedate ahi y amplia", "sumale un dato conectado",
    "hace una continuacion breve", "completa esa explicacion",
    "otra pieza del mismo tema", "extende esa idea un poco",
)
HELDOUT_FOLLOW_UP_TURNS = (
    "y pa que sirve eso?", "como funca eso?", "y eso q onda?", "segui con eso",
    "tirame otro detalle", "y en criollo?", "por q importa?", "y despues?",
)

HELDOUT_TOPIC_TURNS = (
    "dale segui", "mas de eso", "q mas hay?", "contame otra cosa", "segui nomas",
    "amplia eso", "otra sobre ese tema", "no cambies de tema y segui",
)


def _stable_id(*parts: str) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _norm(text: str) -> str:
    text = str(text or "").casefold()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _row(case: Stage1Case) -> dict[str, Any]:
    return {
        "user": render_dialogue_model_prompt(list(case.history), case.current_user_turn),
        "assistant": case.target,
        "family": f"stage1_{case.skill}_{case.split}_{case.case_id}",
        "skill": f"dialogue_stage1:{case.skill}",
        "source": "dialogue_stage1_pilot",
    }


def _prompt(case: Stage1Case) -> str:
    return f"User: {render_dialogue_model_prompt(list(case.history), case.current_user_turn)}\nButterfly:"


def _make_follow(topic: tuple[str, str, str, str], turn: str, split: str, index: int) -> Stage1Case:
    name, category, definition, keyword = topic
    if split == "train":
        variants = [
            (f"Quiero ubicar la idea de {name}.", f"Punto base: {definition}.", f"Mantengo {name}: {definition}, y sirve como referencia clara para seguir el hilo."),
            (f"Tengo una nota inicial de {name}.", f"Anotado: {definition}.", f"Vuelvo a {name}: {definition}; acordate de la clave {keyword}."),
            (f"Arranque con el concepto {name}.", f"Base de la charla: {definition}.", f"La continuacion sobre {name} es simple: {definition}."),
        ]
    else:
        variants = [
            (f"Me hablaron hace un rato de {name}.", f"La base era esta: {definition}.", f"Retomo {name}: {definition}; lo importante es {keyword}."),
            (f"Tengo curiosidad por {name} desde antes.", f"Lo dejamos asi: {definition}.", f"Siguiendo con {name}, {definition}."),
            (f"Quiero entender rapido {name}.", f"Habia quedado: {definition}.", f"Sobre {name}, la continuacion corta es: {definition}."),
        ]
    user, assistant, target = variants[index % len(variants)]
    return Stage1Case(
        case_id=f"stage1-{split}-follow-{_stable_id(name, turn, index)}",
        skill="follow_up",
        topic=name,
        category=category,
        history=((user, assistant),),
        current_user_turn=turn,
        target=target,
        required=(keyword,),
        split=split,
    )

def _make_topic(topic: tuple[str, str, str, str], turn: str, split: str, index: int) -> Stage1Case:
    name, category, definition, keyword = topic
    if split == "train":
        variants = [
            (f"La conversacion viene por {name}.", f"Correcto, venimos siguiendo {name}: {definition}.", f"Sin cambiar de eje, {name} se entiende asi: {definition}; la pista es {keyword}."),
            (f"Estamos usando {name} como hilo principal.", f"Bien, dejo {name} como centro.", f"Otra parte conectada con {name}: {definition}."),
            (f"El asunto que venimos mirando es {name}.", f"Ok, conservo {name} como referencia.", f"Sigo desde {name}: {definition}."),
        ]
    else:
        variants = [
            (f"El foco pendiente era {name}.", f"Si, quedamos en {name}: {definition}.", f"Mantengo ese foco en {name}: {definition}."),
            (f"La charla quedo parada en {name}.", f"Exacto, la referencia es {name}.", f"Un punto mas de {name}: {definition}."),
            (f"Quedamos mirando {name}.", f"Dale, ese sigue siendo el tema.", f"Continua por {name}: {definition}."),
        ]
    user, assistant, target = variants[index % len(variants)]
    return Stage1Case(
        case_id=f"stage1-{split}-topic-{_stable_id(name, turn, index)}",
        skill="topic_continuity",
        topic=name,
        category=category,
        history=((user, assistant),),
        current_user_turn=turn,
        target=target,
        required=(keyword,),
        split=split,
    )

def build_stage1_cases() -> tuple[list[Stage1Case], list[Stage1Case]]:
    train: list[Stage1Case] = []
    for i in range(100):
        train.append(_make_follow(TRAIN_TOPICS[i % len(TRAIN_TOPICS)], FOLLOW_UP_TURNS[i % len(FOLLOW_UP_TURNS)], "train", i))
        train.append(_make_topic(TRAIN_TOPICS[(i * 5 + 3) % len(TRAIN_TOPICS)], TOPIC_CONTINUITY_TURNS[i % len(TOPIC_CONTINUITY_TURNS)], "train", i))

    heldout: list[Stage1Case] = []
    for i in range(24):
        heldout.append(_make_follow(HELDOUT_TOPICS[i % len(HELDOUT_TOPICS)], HELDOUT_FOLLOW_UP_TURNS[i % len(HELDOUT_FOLLOW_UP_TURNS)], "heldout", i))
        heldout.append(_make_topic(HELDOUT_TOPICS[(i * 3 + 2) % len(HELDOUT_TOPICS)], HELDOUT_TOPIC_TURNS[i % len(HELDOUT_TOPIC_TURNS)], "heldout", i))
    return train, heldout


def _score_case(case: Stage1Case, answer: str) -> dict[str, Any]:
    low = _norm(answer)
    required_hits = [term for term in case.required if _norm(term) in low]
    topic_hit = _norm(case.topic) in low or bool(required_hits)
    generic_bad = any(phrase in low for phrase in ("en que te puedo ayudar", "decime que queres", "un archivo es", "un parametro es"))
    ok = topic_hit and not generic_bad
    return {
        "ok": ok,
        "topic_hit": topic_hit,
        "required_hits": required_hits,
        "generic_bad": generic_bad,
        "context_drop": not topic_hit,
    }


def _evaluate_cases(model, tokenizer, cases: list[Stage1Case]) -> dict[str, Any]:
    rows = []
    totals = {"follow_up": {"ok": 0, "total": 0}, "topic_continuity": {"ok": 0, "total": 0}}
    context_drop = 0
    for case in cases:
        prompt = _prompt(case)
        output = generate(model, prompt, tokenizer, max_new_tokens=44, temperature=0.15, top_k=1, repetition_penalty=1.08, min_new_tokens=1)
        answer = _extract_neural_answer(output, prompt).strip()
        score = _score_case(case, answer)
        totals[case.skill]["ok"] += int(score["ok"])
        totals[case.skill]["total"] += 1
        context_drop += int(score["context_drop"])
        rows.append({
            "case": case.to_dict(),
            "answer": answer,
            "ok": score["ok"],
            "score_detail": score,
        })
    total = len(cases)
    ok = sum(1 for row in rows if row["ok"])
    return {
        "score": ok / max(1, total),
        "correct": ok,
        "total": total,
        "follow_up_score": totals["follow_up"]["ok"] / max(1, totals["follow_up"]["total"]),
        "topic_continuity_score": totals["topic_continuity"]["ok"] / max(1, totals["topic_continuity"]["total"]),
        "context_drop_rate": context_drop / max(1, total),
        "rows": rows,
    }


def _overlap_audit(train: list[Stage1Case], heldout: list[Stage1Case]) -> dict[str, Any]:
    reserved: list[tuple[str, str]] = []
    for case in heldout:
        reserved.append((case.case_id + ":current", case.current_user_turn))
        reserved.extend((case.case_id + f":history:{i}", turn[0]) for i, turn in enumerate(case.history))
    for label, dialogues in (("dialogue_train", TRAIN_DIALOGUES), ("dialogue_heldout", HELD_OUT_DIALOGUES)):
        for dialogue in dialogues:
            for turn in dialogue.get("turns") or []:
                reserved.append((f"{label}:{dialogue.get('id')}", str(turn.get("user") or "")))
    for dialogue in build_dialogue_stress_dataset():
        for turn in dialogue.get("turns") or []:
            reserved.append((f"dialogue_stress:{dialogue.get('id')}", str(turn.get("user") or "")))
    try:
        from .brain_dialogue_benchmark import build_brain_dialogue_cases
        for case in build_brain_dialogue_cases():
            reserved.append((f"brain_dialogue:{case.case_id}:current", case.current_user_turn))
            for i, turn in enumerate(case.history):
                reserved.append((f"brain_dialogue:{case.case_id}:history:{i}", turn[0]))
    except Exception:
        pass

    own: list[tuple[str, str]] = []
    for case in train:
        own.append((case.case_id + ":current", case.current_user_turn))
        own.extend((case.case_id + f":history:{i}", turn[0]) for i, turn in enumerate(case.history))
    exact = []
    similar = []
    reserved_norm = [(label, text, _norm(text)) for label, text in reserved if _norm(text)]
    for own_label, own_text in own:
        own_norm = _norm(own_text)
        if not own_norm:
            continue
        for label, text, other_norm in reserved_norm:
            if own_norm == other_norm:
                exact.append({"train": own_label, "reserved": label, "text": own_text})
            else:
                ratio = SequenceMatcher(None, own_norm, other_norm).ratio()
                if ratio >= 0.92:
                    similar.append({"train": own_label, "reserved": label, "ratio": round(ratio, 4), "train_text": own_text, "reserved_text": text})
    return {
        "checked_train_surfaces": len(own),
        "reserved_surfaces": len(reserved_norm),
        "exact_overlaps": exact,
        "similar_overlaps": similar[:50],
        "passed": not exact and not similar,
    }


def _token_accuracy(logits, labels):
    mask = labels != -100
    total = int(mask.sum().item())
    if total <= 0:
        return {"target_token_accuracy": 0.0, "target_tokens": 0}
    pred = logits.argmax(dim=-1)
    correct = int((pred[mask] == labels[mask]).sum().item())
    return {"target_token_accuracy": correct / total, "target_tokens": total, "target_token_correct": correct}


def _grad_norm(parameters) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        value = float(param.grad.detach().norm(2).item())
        total += value * value
    return math.sqrt(total)


def run_stage1_pilot() -> dict[str, Any]:
    started = time.strftime("%Y%m%d-%H%M%S")
    train_cases, heldout_cases = build_stage1_cases()
    audit = _overlap_audit(train_cases, heldout_cases)
    if not audit["passed"]:
        raise RuntimeError(f"Stage1 overlap audit failed: {audit}")

    device = best_device()
    threads = configure_cpu()
    seed_entry = get_seed_entry()
    if not seed_entry:
        raise RuntimeError("No seed model registered")
    model, payload, tokenizer = load_entry(seed_entry, device=device)
    if model.cfg.vocab_size != tokenizer.vocab_size:
        raise RuntimeError("Model/tokenizer mismatch")

    train_rows = [_row(case) for case in train_cases]
    train_ds = AssistantOnlyDialogueDataset(train_rows, tokenizer, seq_len=384)
    loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)

    config = {
        "mode": "scratch_no_registry_candidate",
        "max_steps": 360,
        "eval_every_steps": 40,
        "batch_size": 4,
        "seq_len": 384,
        "lr": 6e-5,
        "weight_decay": 0.01,
        "clip_grad_norm": 1.0,
        "early_stop_patience": 3,
        "early_stop_min_steps": 120,
        "generation": {"temperature": 0.15, "top_k": 1, "max_new_tokens": 44, "repetition_penalty": 1.08},
        "trainable_layers": "all",
    }

    before_heldout = _evaluate_cases(model, tokenizer, heldout_cases)
    before_train = _evaluate_cases(model, tokenizer, train_cases[:48])
    before_brain = run_brain_dialogue_benchmark(include_system_assisted=False, save=False)
    before_study = study_microbenchmark(model, tokenizer)
    before_protected = behavior_benchmark(model, tokenizer)

    for param in model.parameters():
        param.requires_grad = True
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=config["weight_decay"])

    eval_curve = [{
        "step": 0,
        "train_score_sample": before_train["score"],
        "heldout_score": before_heldout["score"],
        "follow_up_score": before_heldout["follow_up_score"],
        "topic_continuity_score": before_heldout["topic_continuity_score"],
        "context_drop_rate": before_heldout["context_drop_rate"],
    }]
    loss_curve = []
    token_accuracy_curve = []
    grad_curve = []
    best_heldout = before_heldout["score"]
    bad_evals = 0
    stop_reason = "max_steps"
    it = iter(loader)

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
            loss_curve.append({"step": step, "loss": float(loss.item())})
            token_accuracy_curve.append({"step": step, **_token_accuracy(logits.detach(), y)})
            grad_curve.append({"step": step, "global_grad_norm_before_clip": raw_grad})
        if step % int(config["eval_every_steps"]) == 0:
            held = _evaluate_cases(model, tokenizer, heldout_cases)
            train_eval = _evaluate_cases(model, tokenizer, train_cases[:48])
            eval_curve.append({
                "step": step,
                "train_score_sample": train_eval["score"],
                "heldout_score": held["score"],
                "follow_up_score": held["follow_up_score"],
                "topic_continuity_score": held["topic_continuity_score"],
                "context_drop_rate": held["context_drop_rate"],
            })
            if held["score"] > best_heldout + 1e-9:
                best_heldout = held["score"]
                bad_evals = 0
            else:
                bad_evals += 1
            if step >= int(config["early_stop_min_steps"]) and bad_evals >= int(config["early_stop_patience"]):
                stop_reason = "heldout_plateau"
                break

    after_heldout = _evaluate_cases(model, tokenizer, heldout_cases)
    after_train = _evaluate_cases(model, tokenizer, train_cases[:48])
    after_brain = run_brain_dialogue_benchmark(generator=lambda current, history: _extract_neural_answer(generate(model, f"User: {render_dialogue_model_prompt(history, current)}\nButterfly:", tokenizer, max_new_tokens=90, temperature=0.15, top_k=1, repetition_penalty=1.18, min_new_tokens=1), f"User: {render_dialogue_model_prompt(history, current)}\nButterfly:"), model_info={"model_version": "stage1-scratch", "model_status": "scratch", "device": device}, include_system_assisted=False, save=False)
    after_study = study_microbenchmark(model, tokenizer)
    after_protected = behavior_benchmark(model, tokenizer)

    decision = {
        "mode": "scratch_no_registered_candidate",
        "candidate_registered": False,
        "official_mutating_evaluation_ran": False,
        "result": "NO_CANDIDATE_SCRATCH_STAGE1",
        "skill_credit_used": False,
        "reason": "Stage1 pilot measures limited dialogue generalization; no LAB/ACTIVE mutation was attempted.",
    }

    report = {
        "schema_version": 1,
        "milestone": "Dialogue Curriculum Staged Pilot v1 - Stage 1",
        "started_at": started,
        "source_checkpoint": seed_entry,
        "dataset": {
            "train_examples": len(train_cases),
            "train_examples_by_skill": {
                "follow_up": sum(1 for c in train_cases if c.skill == "follow_up"),
                "topic_continuity": sum(1 for c in train_cases if c.skill == "topic_continuity"),
            },
            "heldout_examples": len(heldout_cases),
            "heldout_examples_by_skill": {
                "follow_up": sum(1 for c in heldout_cases if c.skill == "follow_up"),
                "topic_continuity": sum(1 for c in heldout_cases if c.skill == "topic_continuity"),
            },
            "train_categories": sorted({c.category for c in train_cases}),
            "heldout_categories": sorted({c.category for c in heldout_cases}),
            "overlap_audit": audit,
        },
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
        "before": {
            "train_sample": before_train,
            "heldout": before_heldout,
            "official_brain_dialogue": before_brain["brain_dialogue_baseline"],
            "study": before_study,
            "protected_capabilities": before_protected,
        },
        "after": {
            "train_sample": after_train,
            "heldout": after_heldout,
            "official_brain_dialogue": after_brain["brain_dialogue_baseline"],
            "study": after_study,
            "protected_capabilities": after_protected,
        },
        "qualitative_outputs": [
            {
                "case_id": b["case"]["case_id"],
                "skill": b["case"]["skill"],
                "topic": b["case"]["topic"],
                "current_user_turn": b["case"]["current_user_turn"],
                "target": b["case"]["target"],
                "before": b["answer"],
                "after": a["answer"],
                "before_ok": b["ok"],
                "after_ok": a["ok"],
            }
            for b, a in zip(before_heldout["rows"][:20], after_heldout["rows"][:20])
        ],
        "candidate_decision": decision,
        "final_slots": {
            "active": get_active_entry(),
            "lab": get_lab_entry(),
            "candidate": get_candidate_entry(),
        },
    }
    path = ROOT / "reports" / f"dialogue-stage1-pilot-{started}.json"
    save_json(path, report)
    report["saved_path"] = str(path)
    return report


def print_stage1_benchmark() -> int:
    device = best_device()
    seed = get_seed_entry()
    if not seed:
        raise RuntimeError("No seed model")
    model, _, tokenizer = load_entry(seed, device=device)
    _train, heldout = build_stage1_cases()
    report = {
        "schema_version": 1,
        "benchmark": "dialogue_stage1_heldout",
        "model_version": seed.get("version"),
        "model_status": seed.get("status"),
        "device": device,
        "heldout": _evaluate_cases(model, tokenizer, heldout),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def print_stage1_pilot() -> int:
    report = run_stage1_pilot()
    summary = {
        "saved_path": report["saved_path"],
        "train_examples_by_skill": report["dataset"]["train_examples_by_skill"],
        "heldout_examples": report["dataset"]["heldout_examples"],
        "steps_executed": report["training"]["steps_executed"],
        "stop_reason": report["training"]["stop_reason"],
        "heldout_before": report["before"]["heldout"]["score"],
        "heldout_after": report["after"]["heldout"]["score"],
        "follow_up_before": report["before"]["heldout"]["follow_up_score"],
        "follow_up_after": report["after"]["heldout"]["follow_up_score"],
        "topic_before": report["before"]["heldout"]["topic_continuity_score"],
        "topic_after": report["after"]["heldout"]["topic_continuity_score"],
        "context_drop_before": report["before"]["heldout"]["context_drop_rate"],
        "context_drop_after": report["after"]["heldout"]["context_drop_rate"],
        "official_brain_before": report["before"]["official_brain_dialogue"]["overall_brain_dialogue_score"],
        "official_brain_after": report["after"]["official_brain_dialogue"]["overall_brain_dialogue_score"],
        "study_before": report["before"]["study"].get("study_score"),
        "study_after": report["after"]["study"].get("study_score"),
        "candidate_decision": report["candidate_decision"],
        "active": (report["final_slots"]["active"] or {}).get("version"),
        "lab": (report["final_slots"]["lab"] or {}).get("version"),
        "candidate": report["final_slots"]["candidate"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "Stage1Case",
    "build_stage1_cases",
    "run_stage1_pilot",
    "print_stage1_benchmark",
    "print_stage1_pilot",
]

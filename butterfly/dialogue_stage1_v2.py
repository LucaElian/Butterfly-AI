from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import hashlib
import json
import math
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
class Topic:
    name: str
    category: str
    definition: str
    keyword: str


@dataclass(frozen=True)
class V2Case:
    case_id: str
    split: str
    group: str
    skill: str
    topic: Topic
    opening_id: str
    opening: str
    intent: str
    followup_id: str
    followup: str
    response_form_id: str
    target: str

    @property
    def history(self) -> tuple[tuple[str, str], ...]:
        return ((self.opening, f"Base registrada: {self.topic.definition}."),)

    def signature(self) -> tuple[str, str, str, str, str]:
        return (self.topic.name, self.opening_id, self.intent, self.followup_id, self.response_form_id)

    def structural_signature(self) -> tuple[str, str, str, str]:
        return (self.opening_id, self.intent, self.followup_id, self.response_form_id)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["topic"] = asdict(self.topic)
        row["history"] = list(self.history)
        return row


def _topics(raw: str) -> tuple[Topic, ...]:
    rows = []
    for line in raw.strip().splitlines():
        name, category, definition, keyword = [part.strip() for part in line.split("|", 3)]
        rows.append(Topic(name, category, definition, keyword))
    return tuple(rows)


TRAIN_TOPICS = _topics("""
variable|programacion|una variable guarda un dato con un nombre|variable
funcion|programacion|una funcion agrupa pasos reutilizables|funcion
clase|programacion|una clase describe objetos con datos y metodos|clase
bucle|programacion|un bucle repite instrucciones mientras se cumple una condicion|bucle
array|programacion|un array guarda elementos en posiciones ordenadas|array
Git|programacion|Git guarda historial de cambios de un proyecto|git
SQL|programacion|SQL consulta y modifica datos en tablas|sql
API|programacion|una API conecta programas mediante reglas claras|api
HTTP|computacion|HTTP permite pedir y recibir datos entre cliente y servidor|http
cache|computacion|una cache guarda datos para reutilizarlos rapido|cache
router|computacion|un router dirige trafico entre redes|router
firewall|computacion|un firewall filtra conexiones para proteger una red|firewall
servidor|computacion|un servidor responde pedidos de otros equipos|servidor
sensor|computacion|un sensor mide cambios del entorno|sensor
pantalla|computacion|una pantalla muestra informacion visual|pantalla
teclado|objetos|un teclado permite escribir instrucciones o texto|teclado
lapiz|objetos|un lapiz sirve para escribir o dibujar|lapiz
mesa|objetos|una mesa sostiene objetos para trabajar o comer|mesa
cafetera|objetos|una cafetera prepara cafe calentando agua|cafetera
brujula|objetos|una brujula marca direccion usando el norte|brujula
bicicleta|objetos|una bicicleta sirve para moverse usando pedales|bicicleta
mapa|objetos|un mapa representa lugares y caminos|mapa
agenda|objetos|una agenda organiza tareas y fechas|agenda
perro|animales|un perro es un animal domestico que convive con personas|perro
gato|animales|un gato es un animal agil y curioso|gato
caballo|animales|un caballo es un animal fuerte usado para transporte o trabajo|caballo
tortuga|animales|una tortuga tiene caparazon y se mueve despacio|tortuga
delfin|animales|un delfin es un mamifero marino inteligente|delfin
plaza|lugares|una plaza es un espacio publico para descansar o reunirse|plaza
biblioteca|lugares|una biblioteca guarda libros y material de consulta|biblioteca
puente|lugares|un puente conecta dos zonas separadas|puente
parque|lugares|un parque es un espacio verde para caminar o descansar|parque
estacion|lugares|una estacion organiza salidas y llegadas de transporte|estacion
rio|naturaleza|un rio es una corriente natural de agua|rio
montania|naturaleza|una montania es una elevacion grande del terreno|montania
nube|naturaleza|una nube junta gotas pequenas de agua en el cielo|nube
volcan|naturaleza|un volcan puede expulsar lava y gases|volcan
semilla|naturaleza|una semilla puede crecer y formar una planta|semilla
cocinar|actividades|cocinar transforma ingredientes en comida|cocinar
leer|actividades|leer interpreta palabras para entender ideas|leer
dibujar|actividades|dibujar crea imagenes usando trazos|dibujar
caminar|actividades|caminar mueve el cuerpo paso a paso|caminar
energia|conceptos|la energia permite producir cambios o movimiento|energia
gravedad|conceptos|la gravedad atrae cuerpos entre si|gravedad
memoria|conceptos|la memoria conserva informacion para usarla despues|memoria
tiempo|conceptos|el tiempo ordena cambios y momentos|tiempo
algoritmo|programacion|un algoritmo es una serie de pasos para resolver algo|algoritmo
modulo|programacion|un modulo agrupa codigo relacionado|modulo
""")

HELDOUT_TOPICS = _topics("""
impresora|computacion|una impresora convierte documentos digitales en papel|impresora
laguna|naturaleza|una laguna es una acumulacion natural de agua|laguna
conejo|animales|un conejo es un animal pequeno que salta y come plantas|conejo
compilador|programacion|un compilador transforma codigo a una forma ejecutable|compilador
antena|computacion|una antena envia o recibe senales|antena
cuaderno|objetos|un cuaderno guarda notas en hojas|cuaderno
pinguino|animales|un pinguino es un ave marina que no vuela|pinguino
archivo|computacion|un archivo guarda datos con un nombre|archivo
mercado|lugares|un mercado reune personas para comprar y vender|mercado
jardin|lugares|un jardin cultiva plantas en un espacio cuidado|jardin
musica|actividades|la musica organiza sonidos con ritmo o melodia|musica
temperatura|conceptos|la temperatura indica que tan caliente o frio esta algo|temperatura
""")

TRAIN_OPENINGS = tuple((f"o{i:02d}", text) for i, text in enumerate((
    "quiero entender {topic}", "explicame la idea de {topic}", "arranquemos con {topic}",
    "tengo dudas sobre {topic}", "hablemos un minuto de {topic}", "estoy repasando {topic}",
    "anotame lo basico de {topic}", "necesito ubicar {topic}", "dame una base sobre {topic}",
    "estoy mirando el tema {topic}", "poneme en contexto con {topic}",
    "quiero una explicacion inicial de {topic}", "dejemos como tema {topic}",
    "tomemos {topic} como punto de partida", "me interesa aprender {topic}",
    "centrate primero en {topic}", "contame lo esencial de {topic}",
    "marquemos {topic} como hilo principal",
)))
HELDOUT_OPENINGS = tuple((f"ho{i:02d}", text) for i, text in enumerate((
    "venia pensando en {topic}", "tengo abierto el asunto de {topic}", "quiero retomar {topic}",
    "dejamos pendiente {topic}", "me quedo rondando {topic}", "la charla venia por {topic}",
)))
INTENTS = ("PURPOSE", "MECHANISM", "EXAMPLE", "CONTINUATION", "REASON", "PROPERTY")
TRAIN_FOLLOWUPS = {
    "PURPOSE": (("fp00", "para que sirve eso"), ("fp01", "que utilidad tiene"), ("fp02", "cuando me ayuda"), ("fp03", "en que caso lo usaria")),
    "MECHANISM": (("fm00", "como funciona por dentro"), ("fm01", "que pasa paso a paso"), ("fm02", "como se mueve esa idea"), ("fm03", "cual es el proceso")),
    "EXAMPLE": (("fe00", "dame un ejemplo simple"), ("fe01", "mostrame un caso concreto"), ("fe02", "ponele una situacion"), ("fe03", "bajalo a un ejemplo")),
    "CONTINUATION": (("fc00", "segui con ese tema"), ("fc01", "agrega otro dato conectado"), ("fc02", "continua sin cambiar de hilo"), ("fc03", "amplia la misma idea")),
    "REASON": (("fr00", "por que importa"), ("fr01", "cual es la razon de aprenderlo"), ("fr02", "por que deberia prestarle atencion"), ("fr03", "que lo hace importante")),
    "PROPERTY": (("fy00", "que caracteristica tiene"), ("fy01", "que rasgo principal tiene"), ("fy02", "que propiedad conviene recordar"), ("fy03", "que parte lo define mejor")),
}
HELDOUT_FOLLOWUPS = {
    "PURPOSE": (("hfp00", "que hago con eso"), ("hfp01", "para que me sirve entenderlo")),
    "MECHANISM": (("hfm00", "como opera esa cosa"), ("hfm01", "que logica sigue")),
    "EXAMPLE": (("hfe00", "tirame una muestra practica"), ("hfe01", "dame una escena posible")),
    "CONTINUATION": (("hfc00", "quedate ahi y segui"), ("hfc01", "otra parte del mismo asunto")),
    "REASON": (("hfr00", "por que vale la pena"), ("hfr01", "que motivo hay detras")),
    "PROPERTY": (("hfy00", "que detalle lo distingue"), ("hfy01", "cual es su rasgo clave")),
}
RESPONSE_FORMS = tuple((f"r{i:02d}", text) for i, text in enumerate((
    "Retomo {topic}: {answer}", "Sobre {topic}, {answer}",
    "Sin cambiar de tema: {topic} {answer}", "Mantengo {topic} como referencia: {answer}",
    "La continuacion de {topic} es esta: {answer}", "Para seguir el hilo de {topic}: {answer}",
    "El punto de {topic}: {answer}", "Con {topic} en mente, {answer}",
)))


def _stable_id(*parts: str) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _norm(text: str) -> str:
    text = str(text or "").casefold()
    text = re.sub(r"[^a-z0-9.]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _intent_answer(topic: Topic, intent: str) -> str:
    if intent == "PURPOSE":
        return f"sirve para usar {topic.keyword} con un objetivo claro: {topic.definition}"
    if intent == "MECHANISM":
        return f"funciona como una idea organizada: primero se identifica {topic.keyword} y despues se aplica que {topic.definition}"
    if intent == "EXAMPLE":
        return f"un ejemplo simple seria reconocer {topic.keyword} cuando ves que {topic.definition}"
    if intent == "CONTINUATION":
        return f"otro detalle conectado es que {topic.definition}"
    if intent == "REASON":
        return f"importa porque entender {topic.keyword} ayuda a recordar que {topic.definition}"
    if intent == "PROPERTY":
        return f"la caracteristica principal es esta: {topic.definition}"
    raise ValueError(f"Unknown intent: {intent}")


def _make_case(split: str, group: str, topic: Topic, opening: tuple[str, str], intent: str, followup: tuple[str, str], form: tuple[str, str], index: int) -> V2Case:
    target = form[1].format(topic=topic.name, answer=_intent_answer(topic, intent))
    return V2Case(
        case_id=f"v2-{split}-{group.lower()}-{_stable_id(topic.name, opening[0], intent, followup[0], form[0], index)}",
        split=split,
        group=group,
        skill="topic_continuity" if intent == "CONTINUATION" else "follow_up",
        topic=topic,
        opening_id=opening[0],
        opening=opening[1].format(topic=topic.name),
        intent=intent,
        followup_id=followup[0],
        followup=followup[1],
        response_form_id=form[0],
        target=target,
    )


def build_stage1_v2_cases() -> tuple[list[V2Case], dict[str, list[V2Case]]]:
    train = []
    for i in range(480):
        intent = INTENTS[i % len(INTENTS)]
        train.append(_make_case(
            "train", "TRAIN", TRAIN_TOPICS[(i * 7 + i // 11) % len(TRAIN_TOPICS)],
            TRAIN_OPENINGS[(i * 5 + i // 17) % len(TRAIN_OPENINGS)], intent,
            TRAIN_FOLLOWUPS[intent][(i * 3 + i // 13) % len(TRAIN_FOLLOWUPS[intent])],
            RESPONSE_FORMS[(i * 11 + i // 19) % len(RESPONSE_FORMS)], i,
        ))
    train_signatures = {case.signature() for case in train}
    heldouts = {"A": [], "B": [], "C": [], "D": []}
    i = 0
    while len(heldouts["A"]) < 24:
        intent = INTENTS[(i * 5 + 1) % len(INTENTS)]
        case = _make_case("heldout", "A", TRAIN_TOPICS[(i * 9 + 4) % len(TRAIN_TOPICS)], TRAIN_OPENINGS[(i * 7 + 3) % len(TRAIN_OPENINGS)], intent, TRAIN_FOLLOWUPS[intent][(i * 5 + 2) % len(TRAIN_FOLLOWUPS[intent])], RESPONSE_FORMS[(i * 3 + 1) % len(RESPONSE_FORMS)], i)
        if case.signature() not in train_signatures:
            heldouts["A"].append(case)
        i += 1
    train_structures = {case.structural_signature() for case in train}
    i = 0
    while len(heldouts["B"]) < 24:
        intent = INTENTS[(i * 2 + 1) % len(INTENTS)]
        case = _make_case("heldout", "B", HELDOUT_TOPICS[i % len(HELDOUT_TOPICS)], TRAIN_OPENINGS[(i * 5 + 2) % len(TRAIN_OPENINGS)], intent, TRAIN_FOLLOWUPS[intent][(i * 3 + 1) % len(TRAIN_FOLLOWUPS[intent])], RESPONSE_FORMS[(i * 7 + 1) % len(RESPONSE_FORMS)], i)
        if case.structural_signature() not in train_structures:
            heldouts["B"].append(case)
        i += 1
    for i in range(24):
        intent = INTENTS[(i * 4 + 2) % len(INTENTS)]
        heldouts["C"].append(_make_case("heldout", "C", TRAIN_TOPICS[(i * 11 + 5) % len(TRAIN_TOPICS)], HELDOUT_OPENINGS[(i * 3 + 1) % len(HELDOUT_OPENINGS)], intent, HELDOUT_FOLLOWUPS[intent][(i + 1) % len(HELDOUT_FOLLOWUPS[intent])], RESPONSE_FORMS[(i * 5 + 3) % len(RESPONSE_FORMS)], i))
    for i in range(24):
        intent = INTENTS[(i * 5 + 3) % len(INTENTS)]
        heldouts["D"].append(_make_case("heldout", "D", HELDOUT_TOPICS[(i * 7 + 2) % len(HELDOUT_TOPICS)], HELDOUT_OPENINGS[(i * 2 + 3) % len(HELDOUT_OPENINGS)], intent, HELDOUT_FOLLOWUPS[intent][i % len(HELDOUT_FOLLOWUPS[intent])], RESPONSE_FORMS[(i * 3 + 4) % len(RESPONSE_FORMS)], i))
    return train, heldouts


def _row(case: V2Case) -> dict[str, Any]:
    return {"user": render_dialogue_model_prompt(list(case.history), case.followup), "assistant": case.target, "family": f"stage1_v2_{case.skill}_{case.intent}_{case.case_id}", "skill": f"dialogue_stage1_v2:{case.skill}:{case.intent}", "source": "dialogue_stage1_v2_compositional"}


def _prompt(case: V2Case) -> str:
    return f"User: {render_dialogue_model_prompt(list(case.history), case.followup)}\nButterfly:"


GENERIC_PATTERNS = ("en que te puedo ayudar", "decime que queres", "que necesitas", "buenas", "hola", "un placer", "te lo explico de nuevo paso")
INTENT_SIGNALS = {
    "PURPOSE": ("sirve", "util", "objetivo", "usaria", "ayuda"),
    "MECHANISM": ("funciona", "proceso", "paso", "primero", "despues"),
    "EXAMPLE": ("ejemplo", "caso", "situacion"),
    "CONTINUATION": ("otro", "detalle", "conectado", "continu", "sigo", "ademas"),
    "REASON": ("importa", "porque", "razon", "motivo"),
    "PROPERTY": ("caracteristica", "propiedad", "rasgo", "define"),
}


def _has_any(text: str, terms) -> bool:
    low = _norm(text)
    return any(_norm(term) and _norm(term) in low for term in terms)


def _score_case(case: V2Case, answer: str) -> dict[str, Any]:
    low = _norm(answer)
    topic_binding = _has_any(answer, (case.topic.name, case.topic.keyword))
    generic = any(pattern in low for pattern in GENERIC_PATTERNS)
    followup_intent = _has_any(answer, INTENT_SIGNALS[case.intent]) and not generic
    return {"generation_ok": topic_binding and followup_intent and not generic, "topic_binding": topic_binding, "followup_intent": followup_intent, "history_usage": topic_binding, "generic": generic, "context_drop": not topic_binding}


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    return {"cases": total, "generation_score": sum(r["score_detail"]["generation_ok"] for r in rows) / max(1, total), "topic_binding_accuracy": sum(r["score_detail"]["topic_binding"] for r in rows) / max(1, total), "followup_intent_accuracy": sum(r["score_detail"]["followup_intent"] for r in rows) / max(1, total), "history_usage_rate": sum(r["score_detail"]["history_usage"] for r in rows) / max(1, total), "generic_fallback_rate": sum(r["score_detail"]["generic"] for r in rows) / max(1, total), "context_drop_rate": sum(r["score_detail"]["context_drop"] for r in rows) / max(1, total)}


def _evaluate_cases(model, tokenizer, cases: list[V2Case]) -> dict[str, Any]:
    rows = []
    for case in cases:
        prompt = _prompt(case)
        output = generate(model, prompt, tokenizer, max_new_tokens=58, temperature=0.15, top_k=1, repetition_penalty=1.08, min_new_tokens=1)
        answer = _extract_neural_answer(output, prompt).strip()
        rows.append({"case": case.to_dict(), "answer": answer, "score_detail": _score_case(case, answer)})
    return _summarize_rows(rows) | {"rows": rows}


def _shape_text(text: str) -> str:
    shaped = text
    for topic in sorted([t.name for t in TRAIN_TOPICS + HELDOUT_TOPICS], key=len, reverse=True):
        shaped = re.sub(re.escape(topic), "{topic}", shaped, flags=re.IGNORECASE)
    shaped = re.sub(r"Base registrada: [^.]+", "Base registrada: {definition}", shaped)
    shaped = re.sub(r"(sirve|funciona|ejemplo|importa|caracteristica|detalle)[^.]+", "{intent_answer}", shaped)
    return re.sub(r"\s+", " ", shaped).strip()


def dataset_stats(train: list[V2Case], heldouts: dict[str, list[V2Case]]) -> dict[str, Any]:
    def pair_count(rows, left, right):
        return len({((getattr(c, left).name if left == "topic" else getattr(c, left)), getattr(c, right)) for c in rows})
    return {"train_size": len(train), "heldout_sizes": {k: len(v) for k, v in heldouts.items()}, "factor_counts": {"unique_train_topics": len({c.topic.name for c in train}), "unique_train_categories": len({c.topic.category for c in train}), "unique_openings": len({c.opening_id for c in train}), "unique_followup_wordings": len({c.followup_id for c in train}), "unique_intents": len({c.intent for c in train}), "unique_target_structures": len({c.response_form_id for c in train})}, "structural_diversity": {"unique_train_structural_signatures": len({c.structural_signature() for c in train}), "unique_complete_signatures": len({c.signature() for c in train}), "unique_target_surface_shapes": len({_shape_text(c.target) for c in train})}, "pair_coverage": {"topic_intent": pair_count(train, "topic", "intent"), "intent_followup": pair_count(train, "intent", "followup_id"), "topic_followup": pair_count(train, "topic", "followup_id"), "opening_intent": pair_count(train, "opening_id", "intent")}, "eval_topic_counts": {g: len({c.topic.name for c in cases}) for g, cases in heldouts.items()}, "eval_total": sum(len(v) for v in heldouts.values())}


def leakage_audit(train: list[V2Case], heldouts: dict[str, list[V2Case]]) -> dict[str, Any]:
    train_full = {c.signature() for c in train}
    train_struct = {c.structural_signature() for c in train}
    train_topics = {_norm(c.topic.name) for c in train}
    train_openings = {c.opening_id for c in train}
    train_followups = {c.followup_id for c in train}
    exact_full, structural, topic_leak, wording_leak, prompt_overlaps = [], [], [], [], []
    train_prompts = [(_norm(_prompt(c)), c.case_id) for c in train]
    for group, cases in heldouts.items():
        for case in cases:
            if case.signature() in train_full:
                exact_full.append(case.case_id)
            if group != "A" and case.structural_signature() in train_struct:
                structural.append(case.case_id)
            if group in {"B", "D"} and _norm(case.topic.name) in train_topics:
                topic_leak.append(case.case_id)
            if group in {"C", "D"} and (case.opening_id in train_openings or case.followup_id in train_followups):
                wording_leak.append(case.case_id)
            case_prompt = _norm(_prompt(case))
            for train_prompt, train_id in train_prompts:
                if case_prompt == train_prompt or SequenceMatcher(None, case_prompt, train_prompt).ratio() >= 0.96:
                    prompt_overlaps.append({"heldout": case.case_id, "train": train_id})
                    break
    return {"exact_full_signature_overlaps": exact_full, "structural_overlaps_except_A": structural, "topic_leakage_BD": topic_leak, "wording_leakage_CD": wording_leak, "prompt_overlaps": prompt_overlaps[:50], "passed": not exact_full and not structural and not topic_leak and not wording_leak and not prompt_overlaps, "note": "A intentionally reuses seen components but not exact full train combinations."}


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
        if param.grad is not None:
            value = float(param.grad.detach().norm(2).item())
            total += value * value
    return math.sqrt(total)


def _eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, step, study):
    train_eval = _evaluate_cases(model, tokenizer, train_sample)
    groups = {g: _evaluate_cases(model, tokenizer, cases) for g, cases in heldouts.items()}
    fixed = _evaluate_cases(model, tokenizer, fixed_cases)
    return {"step": step, "train": {k: v for k, v in train_eval.items() if k != "rows"}, "groups": {g: {k: v for k, v in report.items() if k != "rows"} for g, report in groups.items()}, "study": study, "fixed_outputs": [{"case_id": r["case"]["case_id"], "group": r["case"]["group"], "topic": r["case"]["topic"]["name"], "intent": r["case"]["intent"], "followup": r["case"]["followup"], "answer": r["answer"], "score_detail": r["score_detail"]} for r in fixed["rows"]]}


def run_stage1_v2_pilot() -> dict[str, Any]:
    started = time.strftime("%Y%m%d-%H%M%S")
    train, heldouts = build_stage1_v2_cases()
    audit = leakage_audit(train, heldouts)
    if not audit["passed"]:
        raise RuntimeError(f"Stage1 v2 leakage audit failed: {audit}")
    device = best_device()
    threads = configure_cpu()
    seed_entry = get_seed_entry()
    if not seed_entry:
        raise RuntimeError("No seed model registered")
    model, _payload, tokenizer = load_entry(seed_entry, device=device)
    if model.cfg.vocab_size != tokenizer.vocab_size:
        raise RuntimeError("Model/tokenizer mismatch")
    train_ds = AssistantOnlyDialogueDataset([_row(c) for c in train], tokenizer, seq_len=384)
    loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    config = {"mode": "scratch_no_registry_candidate", "max_steps": 300, "eval_every_steps": 50, "study_every_steps": 100, "batch_size": 4, "seq_len": 384, "lr": 3e-5, "weight_decay": 0.01, "clip_grad_norm": 1.0, "early_stop_min_steps": 150, "early_stop_patience": 3, "study_regression_stop": 0.06, "generation": {"temperature": 0.15, "top_k": 1, "max_new_tokens": 58, "repetition_penalty": 1.08}, "trainable_layers": "all"}
    train_sample = train[:72]
    fixed_cases = heldouts["A"][:4] + heldouts["B"][:4] + heldouts["C"][:4] + heldouts["D"][:4]
    study0 = study_microbenchmark(model, tokenizer)
    eval_curve = [_eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, 0, study0)]
    print(f"stage1_v2 step 0: A={eval_curve[-1]['groups']['A']['generation_score']:.3f} B={eval_curve[-1]['groups']['B']['generation_score']:.3f} C={eval_curve[-1]['groups']['C']['generation_score']:.3f} D={eval_curve[-1]['groups']['D']['generation_score']:.3f} study={study0.get('study_score')}", flush=True)
    for param in model.parameters():
        param.requires_grad = True
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=config["weight_decay"])
    loss_curve, token_accuracy_curve, grad_curve = [], [], []
    best_bcd, bad_evals, stop_reason, step = 0.0, 0, "max_steps", 0
    it = iter(loader)
    for step in range(1, int(config["max_steps"]) + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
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
        if step == 1 or step % 25 == 0:
            loss_curve.append({"step": step, "loss": float(loss.item()), "lr": config["lr"]})
            token_accuracy_curve.append({"step": step, **_token_accuracy(logits.detach(), y)})
            grad_curve.append({"step": step, "global_grad_norm_before_clip": raw_grad})
        if step % int(config["eval_every_steps"]) == 0:
            study = study_microbenchmark(model, tokenizer) if step % int(config["study_every_steps"]) == 0 else None
            checkpoint = _eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, step, study)
            eval_curve.append(checkpoint)
            bcd = max(checkpoint["groups"][g]["generation_score"] for g in ("B", "C", "D"))
            if bcd > best_bcd + 1e-9:
                best_bcd, bad_evals = bcd, 0
            else:
                bad_evals += 1
            study_score = study.get("study_score") if isinstance(study, dict) else None
            print(f"stage1_v2 step {step}: train={checkpoint['train']['generation_score']:.3f} A={checkpoint['groups']['A']['generation_score']:.3f} B={checkpoint['groups']['B']['generation_score']:.3f} C={checkpoint['groups']['C']['generation_score']:.3f} D={checkpoint['groups']['D']['generation_score']:.3f} bcd_best={best_bcd:.3f} study={study_score}", flush=True)
            if step >= int(config["early_stop_min_steps"]) and bad_evals >= int(config["early_stop_patience"]):
                stop_reason = "bcd_plateau"
                break
            if isinstance(study, dict) and study0.get("study_score") is not None and float(study["study_score"]) < float(study0["study_score"]) - float(config["study_regression_stop"]) and bcd <= 0.0:
                stop_reason = "study_regression_without_generalization"
                break
    final_study = study_microbenchmark(model, tokenizer)
    final_eval = _eval_checkpoint(model, tokenizer, train_sample, heldouts, fixed_cases, step, final_study)
    if eval_curve[-1]["step"] == step:
        eval_curve[-1] = final_eval
    else:
        eval_curve.append(final_eval)
    report = {"schema_version": 1, "milestone": "Dialogue Stage1 v2 - Compositional Curriculum", "started_at": started, "source_checkpoint": seed_entry, "dataset": dataset_stats(train, heldouts), "leakage_audit": audit, "config": config, "training": {"device": device, "cpu_threads": threads, "total_params": sum(p.numel() for p in model.parameters()), "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad), "target_tokens_total_dataset": train_ds.answer_tokens, "dataset_truncated_rows": train_ds.truncated, "steps_executed": step, "stop_reason": stop_reason, "loss_curve": loss_curve, "target_token_accuracy_curve": token_accuracy_curve, "gradient_curve": grad_curve, "eval_curve": eval_curve}, "candidate_decision": {"mode": "scratch_no_registered_candidate", "candidate_registered": False, "official_mutating_evaluation_ran": False, "result": "NO_CANDIDATE_STAGE1_V2_DRY_RUN", "skill_credit_used": False, "reason": "Stage1 v2 is a scratch compositional pilot; no LAB/ACTIVE mutation attempted."}, "final_slots": {"active": get_active_entry(), "lab": get_lab_entry(), "candidate": get_candidate_entry()}}
    report["diagnosis"] = _diagnose(report["training"]["eval_curve"], stop_reason)
    path = ROOT / "reports" / f"dialogue-stage1-v2-pilot-{started}.json"
    save_json(path, report)
    report["saved_path"] = str(path)
    return report


def _diagnose(eval_curve: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
    first, last = eval_curve[0], eval_curve[-1]
    bcd_last = {g: last["groups"][g]["generation_score"] for g in ("B", "C", "D")}
    any_transfer = any(v > 0.0 for v in bcd_last.values())
    return {"stop_reason": stop_reason, "train_delta": last["train"]["generation_score"] - first["train"]["generation_score"], "A_delta": last["groups"]["A"]["generation_score"] - first["groups"]["A"]["generation_score"], "B_delta": last["groups"]["B"]["generation_score"] - first["groups"]["B"]["generation_score"], "C_delta": last["groups"]["C"]["generation_score"] - first["groups"]["C"]["generation_score"], "D_delta": last["groups"]["D"]["generation_score"] - first["groups"]["D"]["generation_score"], "any_BCD_transfer": any_transfer, "summary": "Some compositional transfer appeared." if any_transfer else "No B/C/D transfer appeared; investigate model capacity/context representation before simply scaling steps."}


def print_stage1_v2_benchmark() -> int:
    train, heldouts = build_stage1_v2_cases()
    audit = leakage_audit(train, heldouts)
    device = best_device()
    entry = get_seed_entry()
    if not entry:
        raise RuntimeError("No seed model registered")
    model, _payload, tokenizer = load_entry(entry, device=device)
    report = {"schema_version": 1, "benchmark": "dialogue_stage1_v2_abcd", "training_ran": False, "model_version": entry.get("version"), "model_status": entry.get("status"), "device": device, "dataset": dataset_stats(train, heldouts), "leakage_audit": audit, "groups": {g: {k: v for k, v in _evaluate_cases(model, tokenizer, cases).items() if k != "rows"} for g, cases in heldouts.items()}}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def print_stage1_v2_pilot() -> int:
    report = run_stage1_v2_pilot()
    last = report["training"]["eval_curve"][-1]
    summary = {"saved_path": report["saved_path"], "dataset": report["dataset"], "leakage_audit_passed": report["leakage_audit"]["passed"], "config": report["config"], "steps_executed": report["training"]["steps_executed"], "stop_reason": report["training"]["stop_reason"], "last_train": last["train"], "last_groups": last["groups"], "study_initial": report["training"]["eval_curve"][0]["study"], "study_final": last["study"], "loss_curve": report["training"]["loss_curve"], "target_token_accuracy_curve": report["training"]["target_token_accuracy_curve"], "diagnosis": report["diagnosis"], "candidate_decision": report["candidate_decision"], "active": (report["final_slots"]["active"] or {}).get("version"), "lab": (report["final_slots"]["lab"] or {}).get("version"), "candidate": report["final_slots"]["candidate"]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


__all__ = ["V2Case", "build_stage1_v2_cases", "dataset_stats", "leakage_audit", "run_stage1_v2_pilot", "print_stage1_v2_benchmark", "print_stage1_v2_pilot"]
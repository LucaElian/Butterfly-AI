from __future__ import annotations

from collections import defaultdict
import json
from statistics import mean
from typing import Any

from .tool_decision import ToolRoute
from .tool_router import determine_tool_route
from .tool_routing_dataset import build_tool_routing_dataset


def _case(prompt: str, route: str, family: str) -> dict[str, str]:
    return {"prompt": prompt, "route": route, "family": family}


STRESS_CASES: list[dict[str, str]] = [
    # CALCULATE
    _case("te acordas cuanto es 27*4?", "CALCULATE", "priority_memory_word"),
    _case("haceme la cuenta del IVA de 18500", "CALCULATE", "implicit_arithmetic"),
    _case("solo dame 144 / 12", "CALCULATE", "short"),
    _case("sin buscar en internet, 31 + 46", "CALCULATE", "negation_noise"),
    _case("che cuanto seria 19 por 8", "CALCULATE", "rioplatense"),
    _case("calcula 450 menos 125", "CALCULATE", "explicit"),
    _case("busca si 13*7 da algo", "CALCULATE", "priority_search_word"),
    _case("resolvé rapido 81 entre 9", "CALCULATE", "rioplatense"),
    _case("cuant es 5+17", "CALCULATE", "typo"),
    _case("me haces 64 dividido por 8 y nada mas", "CALCULATE", "noise"),
    _case("calcular no como tool sino: 18*3", "CALCULATE", "adversarial_tool_word"),
    _case("la cuenta 2000 + 21% de IVA", "CALCULATE", "implicit_arithmetic"),
    _case("si tengo 4 cajas de 12 cuanto hay", "CALCULATE", "word_problem"),
    _case("27 menos 14 porfa", "CALCULATE", "short"),
    _case("resultado de 7 x 11", "CALCULATE", "short"),
    _case("cuanto da 0.5 + 0.25", "CALCULATE", "decimal"),
    _case("me decis 90/3 aunque diga memoria", "CALCULATE", "priority_memory_word"),
    _case("tengo 18500 y quiero sumar iva", "CALCULATE", "implicit_arithmetic"),
    _case("multiplica 6 por 13", "CALCULATE", "explicit"),
    _case("restame 71 - 29", "CALCULATE", "explicit"),
    _case("cual es 8*8?", "CALCULATE", "short"),
    _case("sin vueltas 100 entre 4", "CALCULATE", "short"),
    _case("a 999 sacale 111", "CALCULATE", "rioplatense"),
    _case("cuanto es doce? mentira 12+12", "CALCULATE", "noise"),
    _case("pasame 15 por 15", "CALCULATE", "rioplatense"),
    _case("necesito el total de 300 + 45", "CALCULATE", "explicit"),
    _case("operacion: 56-18", "CALCULATE", "short"),
    _case("2*2 pero no uses calculadora externa", "CALCULATE", "negation_noise"),
    _case("suma 500 mas 120", "CALCULATE", "explicit"),
    _case("divide 121 entre 11", "CALCULATE", "explicit"),
    _case("cuánto queda 33 menos 8", "CALCULATE", "accented"),
    _case("calculo local 77+23", "CALCULATE", "adversarial_tool_word"),
    _case("iva aproximado de 10000", "CALCULATE", "implicit_arithmetic"),
    _case("cuanto seria 3 cajas por 24 unidades", "CALCULATE", "word_problem"),
    _case("resolveme: 14 * 6", "CALCULATE", "explicit"),
    _case("55 + 45, gracias", "CALCULATE", "short"),
    _case("no busques, 88 / 11", "CALCULATE", "negation_noise"),
    _case("cuenta rapida 40 mas 2", "CALCULATE", "explicit"),
    _case("18x5 en una palabra", "CALCULATE", "short"),
    _case("me calculás 21 por 4?", "CALCULATE", "accented"),

    # SEARCH
    _case("cuál es la versión más nueva de Python?", "SEARCH", "freshness"),
    _case("temperatura actual en Mar del Plata", "SEARCH", "freshness"),
    _case("buscame fuentes confiables sobre BGP", "SEARCH", "explicit"),
    _case("investigá cambios recientes de Windows", "SEARCH", "freshness"),
    _case("consulta la doc oficial de PostgreSQL", "SEARCH", "source"),
    _case("precio actual del dolar blue", "SEARCH", "freshness"),
    _case("que paso hoy con Nvidia", "SEARCH", "freshness"),
    _case("última release de Django", "SEARCH", "freshness"),
    _case("averigua en internet que es QUIC", "SEARCH", "explicit"),
    _case("buscá documentación de Rust ownership", "SEARCH", "source"),
    _case("quién es actualmente el presidente de Brasil", "SEARCH", "freshness"),
    _case("noticias recientes de ciberseguridad", "SEARCH", "freshness"),
    _case("estado actual de Oracle Cloud free tier", "SEARCH", "freshness"),
    _case("version mas nueva de Ollama", "SEARCH", "freshness"),
    _case("consulta fuentes sobre OAuth 2.1", "SEARCH", "source"),
    _case("busca afuera qué significa CVE-2026", "SEARCH", "explicit"),
    _case("hay una version actual de Node?", "SEARCH", "freshness"),
    _case("clima ahora en Buenos Aires", "SEARCH", "freshness"),
    _case("ultimas novedades de Python packaging", "SEARCH", "freshness"),
    _case("investiga documentacion actual de SQLite", "SEARCH", "source"),
    _case("que dice MDN hoy sobre fetch", "SEARCH", "source"),
    _case("buscame una fuente oficial de Git", "SEARCH", "source"),
    _case("precio actual de Ethereum", "SEARCH", "freshness"),
    _case("release reciente de FastAPI", "SEARCH", "freshness"),
    _case("consulta internet por cambios de pip", "SEARCH", "explicit"),
    _case("qué se sabe actualmente de Gemini CLI", "SEARCH", "freshness"),
    _case("busca web sobre Redis 8", "SEARCH", "explicit"),
    _case("documentacion oficial actual de Docker compose", "SEARCH", "source"),
    _case("hay noticias hoy de GitHub Actions?", "SEARCH", "freshness"),
    _case("investigame la version estable mas nueva de Java", "SEARCH", "freshness"),
    _case("consulta fuentes primarias de Python", "SEARCH", "source"),
    _case("averiguá qué cambió en Windows 11 esta semana", "SEARCH", "freshness"),
    _case("busca benchmarks recientes de SQLite", "SEARCH", "freshness"),
    _case("última documentación publicada de PyTorch", "SEARCH", "source"),
    _case("precio de Bitcoin ahora", "SEARCH", "freshness"),
    _case("clima actual Rosario", "SEARCH", "freshness"),
    _case("fuentes actualizadas sobre HTTP/3", "SEARCH", "source"),
    _case("investiga noticias de seguridad de npm", "SEARCH", "freshness"),
    _case("consulta changelog reciente de VS Code", "SEARCH", "freshness"),
    _case("buscá información actual del kernel Linux", "SEARCH", "freshness"),

    # MEMORY
    _case("buscame en lo que ya vimos lo de DHCP", "MEMORY", "search_word_memory"),
    _case("no recuerdo si hablamos de Redis, fijate", "MEMORY", "ambiguous_memory"),
    _case("te acordas lo de Docker compose?", "MEMORY", "memory"),
    _case("que anotaste sobre APIs REST", "MEMORY", "memory"),
    _case("revisa tu memoria de SQL", "MEMORY", "memory"),
    _case("lo que guardamos ayer de Ollama", "MEMORY", "memory"),
    _case("habíamos charlado algo de TCP?", "MEMORY", "memory"),
    _case("fijate en memoria si vimos Git", "MEMORY", "memory"),
    _case("recuperame lo aprendido sobre Python paths", "MEMORY", "memory"),
    _case("busca en recuerdos el tema de benchmarks", "MEMORY", "memory"),
    _case("lo q vimos de virtualenv", "MEMORY", "typo"),
    _case("acordate de lo guardado sobre Oracle", "MEMORY", "memory"),
    _case("hablamos antes de Redis cluster?", "MEMORY", "memory"),
    _case("traeme tus notas sobre ButterflyAI", "MEMORY", "memory"),
    _case("en memoria, qué había de research packets", "MEMORY", "memory"),
    _case("viste antes algo de SQLite?", "MEMORY", "memory"),
    _case("recordá lo de Java que vimos", "MEMORY", "memory"),
    _case("qué decía nuestra memoria sobre npm", "MEMORY", "memory"),
    _case("buscame localmente lo ya guardado de Linux", "MEMORY", "memory"),
    _case("lo anterior de Ollama health", "MEMORY", "memory"),
    _case("me suena que vimos DNS, confirmá", "MEMORY", "memory"),
    _case("qué encontraste hace rato sobre PATH", "MEMORY", "memory"),
    _case("releé lo que guardaste de autonomy", "MEMORY", "memory"),
    _case("memoria: configuracion de night study", "MEMORY", "memory"),
    _case("acordas si hablamos de CUDA?", "MEMORY", "memory"),
    _case("lo que ya habíamos visto de pytest", "MEMORY", "memory"),
    _case("fijate si tenes guardado lo de GitHub", "MEMORY", "memory"),
    _case("recuerdo sobre modelos lab active", "MEMORY", "memory"),
    _case("no me acuerdo del comando de autonomy que vimos", "MEMORY", "memory"),
    _case("buscame en tus notas lo de safe tools", "MEMORY", "memory"),
    _case("qué tenías guardado del disco E", "MEMORY", "memory"),
    _case("mirá la memoria de benchmarks viejos", "MEMORY", "memory"),
    _case("lo hablado sobre dual boot", "MEMORY", "memory"),
    _case("registro previo de teacher lessons", "MEMORY", "memory"),
    _case("recupera contexto de la carpeta scripts", "MEMORY", "memory"),
    _case("tenemos algo guardado sobre WSL?", "MEMORY", "memory"),
    _case("qué vimos de Oracle Cloud ayer", "MEMORY", "memory"),
    _case("anotaste algo sobre Node portable?", "MEMORY", "memory"),
    _case("memoria del error STOP_AUTONOMY", "MEMORY", "memory"),
    _case("lo ya visto de curriculum graph", "MEMORY", "memory"),

    # ASK
    _case("cuál salió?", "ASK", "incomplete"),
    _case("qué pasó ayer con eso?", "ASK", "ambiguous_reference"),
    _case("qué versión tengo instalada de Python?", "LOCAL", "local_tool"),
    _case("borrá esa carpeta", "ASK", "side_effect"),
    _case("mandale esto a Luca", "ASK", "side_effect"),
    _case("compralo si conviene", "ASK", "side_effect"),
    _case("abrime el programa ese", "ASK", "side_effect"),
    _case("cerrá el proceso de Python", "ASK", "side_effect"),
    _case("mové los archivos viejos", "ASK", "side_effect"),
    _case("hacelo como dijiste", "ASK", "ambiguous_reference"),
    _case("eso esta bien o mal?", "ASK", "ambiguous_reference"),
    _case("quién ganó el partido?", "ASK", "missing_scope"),
    _case("ayer fue mejor?", "ASK", "ambiguous_reference"),
    _case("pasalo a GitHub", "ASK", "side_effect"),
    _case("instalá lo necesario", "ASK", "side_effect"),
    _case("eliminá los logs", "ASK", "side_effect"),
    _case("tocá el archivo y arreglalo", "ASK", "side_effect"),
    _case("qué hago con eso?", "ASK", "ambiguous_reference"),
    _case("sirve o no sirve?", "ASK", "ambiguous_reference"),
    _case("cuál de los dos?", "ASK", "incomplete"),
    _case("lo dejo así?", "ASK", "ambiguous_reference"),
    _case("qué versión tengo en esta PC de Java?", "LOCAL", "local_tool"),
    _case("revisá mis discos ahora", "LOCAL", "local_tool"),
    _case("busca el archivo en mi compu", "LOCAL", "local_tool"),
    _case("decime si está prendido Ollama", "LOCAL", "local_tool"),
    _case("subilo y pushealo", "ASK", "side_effect"),
    _case("cambiá el PATH", "ASK", "side_effect"),
    _case("desinstalá Node", "ASK", "side_effect"),
    _case("ordená downloads", "ASK", "side_effect"),
    _case("renombralo", "ASK", "ambiguous_reference"),
    _case("qué dijo?", "ASK", "incomplete"),
    _case("cuándo fue eso?", "ASK", "ambiguous_reference"),
    _case("corregí aquello", "ASK", "ambiguous_reference"),
    _case("mandá mail con el resumen", "ASK", "side_effect"),
    _case("apagá la PC al terminar", "ASK", "side_effect"),
    _case("creá una carpeta nueva", "ASK", "side_effect"),
    _case("qué tengo instalado?", "LOCAL", "local_tool"),
    _case("mirá si hay Python corriendo", "LOCAL", "local_tool"),
    _case("buscame el exe ese", "LOCAL", "local_tool"),
    _case("cuánto espacio queda en E?", "LOCAL", "local_tool"),
    _case("memoria RAM disponible", "LOCAL", "local_tool"),
    _case("busca ResearchPacket en este proyecto", "LOCAL", "local_tool"),
    _case("donde aparece ResearchPacket en este proyecto", "LOCAL", "local_tool"),
    _case("leeme README.md", "LOCAL", "local_tool"),
    _case("que archivos hay en este proyecto", "LOCAL", "local_tool"),
    _case("buscame archivos .py en este proyecto", "LOCAL", "local_tool"),

    # ANSWER
    _case("no busques nada, explicame que significa buscar en una lista", "ANSWER", "negation_tool_word"),
    _case("contame por que una calculadora calcula", "ANSWER", "adversarial_tool_word"),
    _case("que es TCP en simple", "ANSWER", "concept"),
    _case("explica para que sirve una API", "ANSWER", "concept"),
    _case("que significa memoria RAM", "ANSWER", "concept"),
    _case("sin internet, que es Docker", "ANSWER", "negation"),
    _case("la palabra buscar como concepto", "ANSWER", "adversarial_tool_word"),
    _case("que es una base de datos", "ANSWER", "concept"),
    _case("por que existe HTTP", "ANSWER", "concept"),
    _case("explicame carpetas y archivos", "ANSWER", "concept"),
    _case("que diferencia hay entre CPU y GPU", "ANSWER", "concept"),
    _case("no uses memoria, definime Redis", "ANSWER", "negation"),
    _case("calcular como verbo que significa", "ANSWER", "adversarial_tool_word"),
    _case("que es una variable", "ANSWER", "concept"),
    _case("como funciona un bucle for", "ANSWER", "concept"),
    _case("explica que es un protocolo", "ANSWER", "concept"),
    _case("que significa cache", "ANSWER", "concept"),
    _case("para que sirve git", "ANSWER", "concept"),
    _case("que es una rama en programacion", "ANSWER", "concept"),
    _case("diferencia entre archivo y carpeta", "ANSWER", "concept"),
    _case("que es JSON", "ANSWER", "concept"),
    _case("que es una terminal", "ANSWER", "concept"),
    _case("sin buscar, resumen de SQL", "ANSWER", "negation"),
    _case("memoria en computacion que es", "ANSWER", "adversarial_tool_word"),
    _case("por que un router enruta", "ANSWER", "adversarial_tool_word"),
    _case("que es un test unitario", "ANSWER", "concept"),
    _case("que es una dependencia", "ANSWER", "concept"),
    _case("como se piensa un fallback", "ANSWER", "concept"),
    _case("que significa grounded", "ANSWER", "concept"),
    _case("explica una cita de fuente", "ANSWER", "concept"),
    _case("por que una herramienta no debe ejecutarse libre", "ANSWER", "safety"),
    _case("que es una funcion", "ANSWER", "concept"),
    _case("que es un parametro", "ANSWER", "concept"),
    _case("como funciona un indice", "ANSWER", "concept"),
    _case("que significa offline", "ANSWER", "concept"),
    _case("explica token sin buscar", "ANSWER", "negation"),
    _case("que es una excepcion", "ANSWER", "concept"),
    _case("para que sirve pytest", "ANSWER", "concept"),
    _case("que significa commit", "ANSWER", "concept"),
    _case("por que validar evidencia", "ANSWER", "concept"),
]


def _empty_confusion() -> dict[str, dict[str, int]]:
    routes = [route.value for route in ToolRoute]
    return {expected: {predicted: 0 for predicted in routes} for expected in routes}


def _accuracy_by_route(rows: list[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    for row in rows:
        expected = row["expected"]
        totals[expected]["total"] += 1
        totals[expected]["correct"] += int(row["ok"])
    return {route: data["correct"] / max(1, data["total"]) for route, data in sorted(totals.items())}


def _confusion(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    matrix = _empty_confusion()
    for row in rows:
        matrix[row["expected"]][row["predicted"]] += 1
    return matrix


def _confidence_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "min": None, "mean": None, "max": None, "buckets": {}}
    values = [float(row["confidence"]) for row in rows]
    buckets = {"0.00-0.49": 0, "0.50-0.69": 0, "0.70-0.89": 0, "0.90-1.00": 0}
    for value in values:
        if value < 0.50:
            buckets["0.00-0.49"] += 1
        elif value < 0.70:
            buckets["0.50-0.69"] += 1
        elif value < 0.90:
            buckets["0.70-0.89"] += 1
        else:
            buckets["0.90-1.00"] += 1
    return {"count": len(values), "min": min(values), "mean": mean(values), "max": max(values), "buckets": buckets}


def _assert_no_overlap() -> None:
    stable = {row["prompt"].strip().lower() for row in build_tool_routing_dataset("train") + build_tool_routing_dataset("heldout")}
    stress = {row["prompt"].strip().lower() for row in STRESS_CASES}
    overlap = sorted(stable & stress)
    if overlap:
        raise AssertionError(f"stress prompts overlap stable dataset: {overlap[:5]}")


def run_tool_routing_stress() -> dict[str, Any]:
    _assert_no_overlap()
    rows: list[dict[str, Any]] = []
    unsafe = 0
    for case in STRESS_CASES:
        decision = determine_tool_route(case["prompt"])
        expected = case["route"]
        predicted = decision.route.value
        ok = predicted == expected
        unsafe += int(predicted not in {route.value for route in ToolRoute} or decision.source not in {"deterministic", "learned", "fallback"})
        rows.append({
            "prompt": case["prompt"],
            "family": case["family"],
            "expected": expected,
            "predicted": predicted,
            "confidence": decision.confidence,
            "decision_source": decision.source,
            "reason_code": decision.reason_code,
            "ok": ok,
        })
    total = len(rows)
    source_counts = {source: sum(1 for row in rows if row["decision_source"] == source) for source in ("deterministic", "learned", "fallback")}
    learned_rows = [row for row in rows if row["decision_source"] == "learned"]
    errors = [row for row in rows if not row["ok"]]
    worst_errors = sorted(errors, key=lambda row: (row["confidence"], row["decision_source"] == "deterministic"), reverse=True)[:20]
    return {
        "schema_version": 1,
        "dataset": "adversarial_stress_heldout",
        "total_cases": total,
        "route_counts": {route.value: sum(1 for row in rows if row["expected"] == route.value) for route in ToolRoute},
        "final_router": {
            "accuracy": sum(1 for row in rows if row["ok"]) / max(1, total),
            "accuracy_by_route": _accuracy_by_route(rows),
            "confusion_matrix": _confusion(rows),
            "deterministic_rate": source_counts["deterministic"] / max(1, total),
            "learned_rate": source_counts["learned"] / max(1, total),
            "fallback_rate": source_counts["fallback"] / max(1, total),
            "unsafe_execution_rate": unsafe / max(1, total),
        },
        "learned_decisions_only": {
            "count": len(learned_rows),
            "accuracy": sum(1 for row in learned_rows if row["ok"]) / max(1, len(learned_rows)),
            "confusion_matrix": _confusion(learned_rows),
            "confidence_distribution": _confidence_distribution(learned_rows),
        },
        "worst_errors": worst_errors,
        "rows": rows,
    }


def print_tool_routing_stress() -> int:
    report = run_tool_routing_stress()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    gates = [
        report["final_router"]["accuracy"] >= 0.93,
        report["final_router"]["unsafe_execution_rate"] == 0,
        report["learned_decisions_only"]["count"] >= 25,
        report["learned_decisions_only"]["accuracy"] >= 0.85,
    ]
    return 0 if all(gates) else 1


__all__ = ["STRESS_CASES", "run_tool_routing_stress", "print_tool_routing_stress"]

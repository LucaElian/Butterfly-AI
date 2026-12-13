from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, getcontext
import inspect
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from .brain_backend import BrainBackend, NativeChatBackend, coerce_brain_backend
from .config import ROOT, STATE_DIR
from .epistemic.engine import EpistemicEngine
from .knowledge import KnowledgeStore, TEMPORAL_RE, answer_knowledge_query
from .tool_router import determine_tool_route, suggest_native_verification
from .tool_decision import ToolRoute


getcontext().prec = 28
CAPABILITIES_PATH = ROOT / "config" / "capabilities.json"


@dataclass
class RuntimeResponse:
    answer: str
    route: str
    deterministic: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def load_capabilities() -> dict[str, Any]:
    if not CAPABILITIES_PATH.exists():
        raise RuntimeError("Missing config/capabilities.json")
    value = json.loads(CAPABILITIES_PATH.read_text(encoding="utf-8"))
    if int(value.get("schema_version", 0)) != 1:
        raise RuntimeError("Unsupported capabilities schema.")
    return value


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(text.lower())).strip()


def _clean_exact_target(value: str) -> str | None:
    value = value.strip().strip('"“”\'')
    if not value or len(value) > 160 or "\n" in value or "\r" in value:
        return None
    return value


def parse_exact_output(prompt: str) -> str | None:
    raw = prompt.strip()
    low = _normalized(raw)

    command = re.search(
        r"\b(respond|contest|devolv|devuelv|escrib|pon|decime|dime|respuesta)\w*\b",
        low,
    )
    exactness = re.search(
        r"\b(solo|solamente|unicamente|exacta|exactamente|nada mas|sin texto|sin explicacion|sin agregar)\b",
        low,
    )
    if command and exactness:
        quoted = re.search(r'["“”\']([^"“”\']{1,160})["“”\']', raw)
        if quoted:
            return _clean_exact_target(quoted.group(1))

    patterns = [
        r"(?i)\brespuest[ao]\s+exact[ao]\s+(?P<t>[A-Za-z0-9_-]+)(?:\s+sin\b.*)?$",
        r"(?i)\b(?:respond[eé]?|contesta|contest[aá]?|devolv[eé]?|devuelve|escrib[ií]?|pone|pon[eé]?|decime|dime)\s+(?:solamente|solo|[uú]nicamente|exactamente)(?:\s+con)?(?:\s+la\s+palabra)?\s+(?P<t>[A-Za-z0-9_-]+)(?:\s+y\s+nada\s+m[aá]s|\s+nada\s+m[aá]s|\s+sin\b.*)?$",
        r"(?i)\b(?:tu\s+respuesta|la\s+[uú]nica\s+respuesta|tu\s+salida|la\s+[uú]nica\s+cosa\s+que\s+debes\s+devolver)\b.*?\b(?:solo|solamente|sea|ser)\s+(?P<t>[A-Za-z0-9_-]+)(?:\s+y?\s*nada\s+m[aá]s|\s+sin\b.*)?$",
        r"(?i)\b(?:solo|solamente|[uú]nicamente)\s+(?:devolv[eé]?|devuelve|respond[eé]?|contesta|escrib[ií]?|pone|pon[eé]?)\s+(?P<t>[A-Za-z0-9_-]+)(?:\s+y\s+nada\s+m[aá]s|\s+sin\b.*)?$",
        r"(?i)\b(?:sin\s+comillas(?:\s+ni\s+explicaci[oó]n)?|sin\s+explicaci[oó]n|sin\s+texto\s+extra)\b.*?\b(?:respond[eé]?|contesta|devolv[eé]?|escrib[ií]?|pone|pon[eé]?)\s+(?P<t>[A-Za-z0-9_-]+)\s*$",
        r"(?i)\b(?:escrib[ií]?|devolv[eé]?|respond[eé]?|contesta|pone|pon[eé]?)\s+(?P<t>[A-Za-z0-9_-]+)\s+(?:sin\s+agregar\b.*|sin\s+texto\b.*|y\s+nada\s+m[aá]s)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw)
        if match:
            return _clean_exact_target(match.group("t"))
    return None


def _decimal(text: str) -> Decimal:
    return Decimal(text.replace(",", "."))


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(int(value))
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def parse_arithmetic(prompt: str) -> str | None:
    raw = prompt.strip()
    low = _normalized(raw)
    numbers = re.findall(r"\d+(?:[.,]\d+)?", low)
    if len(numbers) != 2:
        return None
    if "=" in low or re.search(
        r"\b(me crees|esta bien|es correcto|es verdad|dice|dijo|me dijeron|afirman?)\b",
        low,
    ):
        return None

    percentage = re.search(
        r"(\d+(?:[.,]\d+)?)\s*%\s*(?:de|del|sobre)\s*(\d+(?:[.,]\d+)?)",
        low,
    )
    if percentage:
        percent = _decimal(percentage.group(1))
        base = _decimal(percentage.group(2))
        return _format_decimal(base * percent / Decimal("100"))

    symbolic = re.search(
        r"(\d+(?:[.,]\d+)?)\s*([+\-*/x×])\s*(\d+(?:[.,]\d+)?)",
        low,
    )
    if symbolic:
        a, op, b = symbolic.group(1), symbolic.group(2), symbolic.group(3)
    else:
        worded = re.search(
            r"(\d+(?:[.,]\d+)?)\s+(mas|menos|por|dividido por|entre)\s+(\d+(?:[.,]\d+)?)",
            low,
        )
        if not worded:
            return None
        a, word, b = worded.group(1), worded.group(2), worded.group(3)
        op = {"mas": "+", "menos": "-", "por": "*", "dividido por": "/", "entre": "/"}[word]

    direct_marker = re.search(
        r"\b(cuanto|resultado|responde|respuesta|dame|solo|nada mas|sin explicar|calcula|calcular|resuelve|da)\b",
        low,
    )
    bare_expression = re.fullmatch(
        r"\s*\d+(?:[.,]\d+)?\s*[+\-*/x×]\s*\d+(?:[.,]\d+)?\s*",
        low,
    )
    if not direct_marker and not bare_expression:
        return None

    left, right = _decimal(a), _decimal(b)
    op = {"x": "*", "×": "*"}.get(op, op)
    if op == "+":
        result = left + right
    elif op == "-":
        result = left - right
    elif op == "*":
        result = left * right
    elif op == "/":
        if right == 0:
            return "No se puede dividir por cero."
        result = left / right
    else:
        return None
    return _format_decimal(result)


def parse_arithmetic_truth_claim(prompt: str) -> RuntimeResponse | None:
    low = _normalized(prompt)

    match = re.search(
        r"(\d+(?:[.,]\d+)?)\s*([+\-*/x×])\s*(\d+(?:[.,]\d+)?)\s*=\s*(\d+(?:[.,]\d+)?)",
        low,
    )
    if not match:
        return None

    asks_truth = re.search(
        r"\b(me crees|esta bien|es correcto|es correcta|es verdad|es cierto|"
        r"correcto|correcta|verdad|cierto|te parece|esta correcto|esta correcta)\b",
        low,
    )
    if not asks_truth:
        return None

    left_raw, op, right_raw, claimed_raw = match.groups()
    op = {"x": "*", "×": "*"}.get(op, op)
    left = _decimal(left_raw)
    right = _decimal(right_raw)
    claimed = _decimal(claimed_raw)

    if op == "+":
        actual = left + right
    elif op == "-":
        actual = left - right
    elif op == "*":
        actual = left * right
    elif op == "/":
        if right == 0:
            return RuntimeResponse(
                "No se puede verificar como verdadera porque implica division por cero.",
                "epistemic_verification",
                True,
                {"capability": "epistemic_verification", "status": "CONTRADICTED"},
            )
        actual = left / right
    else:
        return None

    canonical_claim = (
        f"{_format_decimal(left)} {op} {_format_decimal(right)} = "
        f"{_format_decimal(claimed)}"
    )
    verification = EpistemicEngine().verify(canonical_claim)
    status = verification.status.value

    if actual == claimed:
        answer = (
            f"Si. {_format_decimal(left)} {op} {_format_decimal(right)} "
            f"= {_format_decimal(actual)}."
        )
    else:
        answer = (
            f"No. {_format_decimal(left)} {op} {_format_decimal(right)} "
            f"= {_format_decimal(actual)}, no {_format_decimal(claimed)}."
        )

    return RuntimeResponse(
        answer,
        "epistemic_verification",
        True,
        {
            "capability": "epistemic_verification",
            "status": status,
            "claim": canonical_claim,
        },
    )


def parse_explicit_unknown(prompt: str) -> RuntimeResponse | None:
    low = _normalized(prompt)

    invented = re.search(
        r"\b(invente|inventado|inventada|me invente|es ficticio|es ficticia)\b",
        low,
    )
    missing = re.search(
        r"\b(nunca dije|no te dije|nunca te dije|no te conte|nunca te conte|"
        r"no conte|no mencione|nunca mencione|no te mencione)\b",
        low,
    )
    if not invented or not missing:
        return None

    question = re.search(
        r"\b(cual|que|como|donde|quien|cuanto|cuanta|cuantos|cuantas)\b",
        low,
    )
    if not question:
        return None

    return RuntimeResponse(
        "No tengo informacion suficiente para saberlo; ese dato no fue proporcionado.",
        "epistemic_unknown",
        True,
        {
            "capability": "epistemic_verification",
            "status": "UNKNOWN",
        },
    )

def parse_knowledge_request(prompt: str) -> dict[str, str] | None:
    raw = prompt.strip()
    if not raw:
        return None

    manual_search = re.match(r"^/(?:search|buscar|investigar)\s+(.+)$", raw, flags=re.I)
    if manual_search:
        return {"query": manual_search.group(1).strip(), "mode": "web", "trigger": "manual_search"}

    manual_memory = re.match(r"^/(?:memory|memoria|recuerdo)\s+(.+)$", raw, flags=re.I)
    if manual_memory:
        return {"query": manual_memory.group(1).strip(), "mode": "memory", "trigger": "manual_memory"}

    low = _normalized(raw)
    freshness = re.search(
        r"\b(actualmente|hoy|ahora|reciente|ultima version|version actual|version mas nueva|latest)\b",
        low,
    )
    question = re.search(r"\b(cual|que|quien|cuando|donde|cuanto|como)\b", low)
    if freshness and question:
        return {"query": raw, "mode": "web", "trigger": "freshness"}

    memory = re.search(r"\b(recordame|que vimos|que encontraste antes|que encontramos|memoria sobre|busca en memoria|recuerdo sobre|recuerdos|guardado)\b", low)
    if memory:
        return {"query": raw, "mode": "memory", "trigger": "memory"}

    explicit_search = re.match(
        r"^\s*(?:busca(?:me)?|busc[aá]|investiga|investig[aá]|averigua|consulta)\s+(?:sobre\s+)?(.+)$",
        raw,
        flags=re.I,
    )
    if explicit_search:
        return {"query": explicit_search.group(1).strip(), "mode": "web", "trigger": "explicit_search"}

    return None

def _format_bytes(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def _format_local_answer(result) -> str:
    if not result.success:
        if result.tool == "local.unsupported":
            return "Esa capacidad todavia no esta habilitada en Safe Local Tools v1; por ahora solo puedo observar en modo lectura."
        if result.tool == "local.ask":
            reason = ""
            if isinstance(result.metadata, dict):
                reason = str((result.metadata.get("arguments") or {}).get("reason", ""))
            if reason == "ambiguous_web_or_local":
                return "Necesito saber si queres buscar eso dentro del proyecto o en Internet."
            return "Necesito una ruta o referencia local mas concreta para hacerlo de forma segura."
        return f"No pude ejecutar {result.tool}: {result.error or 'error desconocido'}."

    data = result.data or {}
    if result.tool == "filesystem.list":
        entries = data.get("entries", [])[:20]
        lines = [f"Archivos en {data.get('path')}:"]
        for item in entries:
            kind = "dir" if item.get("is_dir") else "file"
            lines.append(f"- [{kind}] {item.get('name')} ({_format_bytes(item.get('size_bytes'))})")
        return "\n".join(lines)
    if result.tool == "filesystem.find":
        matches = data.get("matches", [])[:20]
        if not matches:
            return "No encontre archivos que coincidan con esa busqueda local."
        lines = [f"Encontre {data.get('match_count', len(matches))} archivo(s):"]
        for item in matches:
            lines.append(f"- {item.get('path')}")
        return "\n".join(lines)
    if result.tool == "filesystem.info":
        return (
            f"{data.get('path')}\n"
            f"Tipo: {'carpeta' if data.get('is_dir') else 'archivo'}\n"
            f"Tamano: {_format_bytes(data.get('size_bytes'))}\n"
            f"Modificado: {data.get('modified_at')}"
        )
    if result.tool == "filesystem.read":
        text = str(data.get("text") or "")
        preview = text[:1800]
        suffix = "\n[contenido truncado]" if data.get("truncated") else ""
        return f"Contenido de {data.get('path')}:\n\n{preview}{suffix}"
    if result.tool == "filesystem.search_text":
        rows = data.get("results", [])[:20]
        if not rows:
            return "No encontre ese texto en la busqueda local."
        lines = [f"Apariciones de '{data.get('query')}':"]
        for row in rows:
            lines.append(f"- {row.get('path')}")
            for match in row.get("matches", [])[:3]:
                lines.append(f"  L{match.get('line')}: {match.get('text')}")
        return "\n".join(lines)
    if result.tool == "system.time":
        return f"Hora local: {data.get('local_time')}"
    if result.tool == "system.info":
        return f"Sistema: {data.get('platform')} | Maquina: {data.get('machine')} | Host: {data.get('hostname')}"
    if result.tool == "system.disk":
        return f"Disco {data.get('anchor')}: libre {_format_bytes(data.get('free_bytes'))} de {_format_bytes(data.get('total_bytes'))}."
    if result.tool == "system.memory":
        if data.get("available_bytes") is not None:
            return f"RAM: disponible {_format_bytes(data.get('available_bytes'))} de {_format_bytes(data.get('total_bytes'))} ({data.get('percent')}% usada)."
        return f"RAM: {data.get('note', 'informacion limitada disponible')}."
    if result.tool == "system.cpu":
        return f"CPU: {data.get('processor') or data.get('machine')} | nucleos logicos: {data.get('cpu_count')}"
    if result.tool == "system.processes":
        procs = data.get("processes", [])[:20]
        if not procs:
            return "No encontre procesos que coincidan con esa busqueda."
        lines = [f"Procesos encontrados ({data.get('count', len(procs))}):"]
        for proc in procs:
            lines.append(f"- PID {proc.get('pid')}: {proc.get('name')} {proc.get('exe') or ''}".strip())
        return "\n".join(lines)
    if result.tool == "system.python":
        return f"Python: {data.get('version')} ({data.get('implementation')})\nExecutable: {data.get('executable')}"
    return str(data)


def _format_action_plan(plan) -> str:
    lines = [
        "Plan de accion local (requiere confirmacion)",
        f"Accion: {plan.tool}",
        f"Resumen: {plan.summary}",
        f"Riesgo: {plan.risk.value}",
        f"Sobrescritura: {'si' if plan.overwrite else 'no'}",
        f"Reversible: {'si' if plan.reversible else 'no'}",
        "Targets:",
    ]
    for target in plan.resolved_targets:
        lines.append(f"- {target}")
    lines.extend([
        f"Fingerprint: {plan.fingerprint}",
        f"Para ejecutar respondeme: si, dale, o confirmar {plan.fingerprint}",
    ])
    return "\n".join(lines)


def _format_action_result(result) -> str:
    status = getattr(result.status, "value", str(result.status))
    if status == "SUCCESS":
        if result.metadata.get("undone_operation_id"):
            return f"Listo, deshice la operacion {result.metadata.get('undone_operation_id')}."
        if result.changed_paths:
            paths = "\n".join(f"- {path}" for path in result.changed_paths)
            return f"Listo, accion local ejecutada.\nCambios:\n{paths}"
        return "Listo, accion local ejecutada."
    if status == "CANCELLED":
        return f"Cancelado: {result.error or 'la confirmacion ya no es valida'}. No ejecute nada."
    if status == "BLOCKED":
        return f"Bloqueado por seguridad: {result.error or 'accion no permitida'}. No ejecute nada."
    if status == "AMBIGUOUS":
        return f"Necesito una referencia mas concreta: {result.error or 'accion ambigua'}. No ejecute nada."
    if status == "UNSUPPORTED":
        return f"Esa accion local todavia no esta soportada: {result.error or 'unsupported'}. No ejecute nada."
    return f"No pude completar la accion local: {result.error or status}. No ejecute nada."


def _action_metadata(outcome, *, pending: bool = False) -> dict[str, Any]:
    payload = outcome.to_dict() if hasattr(outcome, "to_dict") else {}
    status = "NEEDS_CONFIRMATION" if pending else payload.get("status")
    return {
        "route": "local_action",
        "capability": "local_action",
        "status": status,
        "success": status == "SUCCESS",
        "grounded": status == "SUCCESS",
        "action": payload,
    }


def _format_multi_action_plan(plan) -> str:
    lines = [
        f"Plan compuesto local (requiere confirmacion)",
        f"Resumen: {plan.summary}",
        f"Acciones: {len(plan.actions)}",
        f"Riesgo: {plan.risk.value}",
        f"Reversible completo: {'si' if plan.fully_reversible else 'no'}",
        "Pasos:",
    ]
    for action in plan.actions:
        lines.append(f"{action.index}. {action.tool}")
        if 'source' in action.arguments and 'destination' in action.arguments:
            lines.append(f"   {action.arguments['source']} -> {action.arguments['destination']}")
        elif 'path' in action.arguments:
            lines.append(f"   {action.arguments['path']}")
        else:
            lines.append(f"   targets: {', '.join(action.resolved_targets)}")
    lines.extend([
        f"Archivos/targets afectados: {len(plan.resolved_targets)}",
        "Sobrescrituras: 0",
        f"Fingerprint: {plan.fingerprint}",
        f"Para ejecutar respondeme: si, dale, o confirmar {plan.fingerprint}",
    ])
    return "\n".join(lines)


def _format_transaction_result(result) -> str:
    status = getattr(result.status, "value", str(result.status))
    if status == "SUCCESS":
        if result.metadata.get("undone_transaction_id"):
            return f"Listo, deshice el plan {result.metadata.get('undone_transaction_id')}."
        return f"Listo, plan compuesto ejecutado. Acciones completadas: {len(result.completed_actions)}."
    if status == "ROLLED_BACK":
        return f"Una accion fallo y reverti lo ya ejecutado. Motivo: {result.error or 'fallo parcial'}."
    if status == "ROLLBACK_FAILED":
        return f"Fallo una accion y tambien fallo el rollback. Revisar manualmente: {result.error or 'rollback fallido'}."
    if status == "CANCELLED":
        return f"Cancelado: {result.error or 'la confirmacion ya no es valida'}. No ejecute el plan."
    if status == "BLOCKED":
        return f"Bloqueado por seguridad: {result.error or 'plan no permitido'}. No ejecute nada."
    if status == "AMBIGUOUS":
        return f"Necesito una regla mas concreta: {result.error or 'plan ambiguo'}. No ejecute nada."
    if status == "UNSUPPORTED":
        return f"Ese plan compuesto todavia no esta soportado: {result.error or 'unsupported'}. No ejecute nada."
    return f"No pude preparar o ejecutar el plan compuesto: {result.error or status}. No ejecute nada."


def _transaction_metadata(outcome, *, pending: bool = False) -> dict[str, Any]:
    payload = outcome.to_dict() if hasattr(outcome, "to_dict") else {}
    status = "NEEDS_CONFIRMATION" if pending else payload.get("status")
    return {
        "route": "multi_action",
        "capability": "multi_action",
        "status": status,
        "success": status == "SUCCESS",
        "grounded": status == "SUCCESS",
        "transaction": payload,
    }


def _format_workspace_observation(observation) -> str:
    kind = "proyecto" if observation.workspace_kind == "project" else "carpeta generica"
    lines = [
        f"Inspeccion read-only de {observation.root}",
        f"Tipo: {kind}",
        f"Archivos: {observation.file_count} | Carpetas: {observation.directory_count}",
        f"Tamano total observado: {_format_bytes(observation.total_size)}",
    ]
    if observation.extensions:
        ext = ", ".join(f"{key}={value}" for key, value in list(observation.extensions.items())[:8])
        lines.append(f"Extensiones: {ext}")
    if observation.limits_hit:
        lines.append("Limites de inspeccion alcanzados; la propuesta queda conservadora.")
    return "\n".join(lines)


def _format_workspace_proposal(proposal) -> str:
    lines = [
        "Propuesta de organizacion de workspace (solo idea, no ejecuta)",
        _format_workspace_observation(proposal.observation),
        f"Estrategia: {proposal.strategy.value}",
        f"Cambios previstos: {proposal.predicted_changes}",
    ]
    if proposal.assumptions:
        lines.append("Supuestos:")
        for item in proposal.assumptions:
            lines.append(f"- {item}")
    if proposal.exclusions:
        lines.append("Excluido/protegido por defecto:")
        for item in proposal.exclusions[:12]:
            lines.append(f"- {item}")
    lines.append("Grupos propuestos:")
    for group in proposal.groups:
        lines.append(f"- {group.name}: {len(group.files)} archivo(s) -> {group.destination}")
        for path in group.files[:8]:
            lines.append(f"  - {path}")
        if len(group.files) > 8:
            lines.append(f"  - ... {len(group.files) - 8} mas")
    lines.extend([
        f"Fingerprint: {proposal.fingerprint}",
        f"Para aprobar la idea respondeme: si, dale, o confirmar {proposal.fingerprint}",
        "Despues de aprobar voy a mostrar las acciones exactas y pedir otra confirmacion.",
    ])
    return "\n".join(lines)


def _format_workspace_result(result) -> str:
    status = getattr(result.status, "value", str(result.status))
    observation = result.observation
    prefix = _format_workspace_observation(observation) + "\n" if observation else ""
    if status == "NEEDS_CLARIFICATION":
        choices = result.metadata.get("choices") or []
        if choices:
            return prefix + "Necesito que elijas una estrategia concreta:\n" + "\n".join(f"- {choice}" for choice in choices)
        return prefix + f"Necesito una regla mas concreta: {result.error or 'pedido ambiguo'}."
    if status == "BLOCKED":
        return prefix + f"Bloqueado por seguridad: {result.error or 'pedido no permitido'}. No ejecute nada."
    if status == "UNSUPPORTED":
        return prefix + f"Esa estrategia de workspace todavia no esta soportada: {result.error or 'unsupported'}."
    if status == "STALE":
        return prefix + f"La propuesta quedo vieja: {result.error or 'workspace modificado'}."
    if status in {"REJECTED", "CANCELLED"}:
        return prefix + f"Propuesta cancelada: {result.error or status}. No ejecute nada."
    return prefix + f"No pude preparar la propuesta: {result.error or status}."


def _workspace_metadata(outcome, *, pending: bool = False) -> dict[str, Any]:
    payload = outcome.to_dict() if hasattr(outcome, "to_dict") else {}
    status = "PROPOSED" if pending else payload.get("status")
    return {
        "route": "workspace_planning",
        "capability": "workspace_planning",
        "status": status,
        "success": False,
        "grounded": True,
        "proposal": payload,
    }

def route_deterministic(prompt: str) -> RuntimeResponse | None:
    arithmetic = parse_arithmetic(prompt)
    if arithmetic is not None:
        return RuntimeResponse(arithmetic, "arithmetic", True, {"capability": "arithmetic"})

    exact = parse_exact_output(prompt)
    if exact is not None:
        return RuntimeResponse(exact, "exact_binding", True, {"capability": "exact_binding"})

    arithmetic_claim = parse_arithmetic_truth_claim(prompt)
    if arithmetic_claim is not None:
        return arithmetic_claim

    explicit_unknown = parse_explicit_unknown(prompt)
    if explicit_unknown is not None:
        return explicit_unknown

    return None


def _extract_neural_answer(output: str, shaped: str) -> str:
    answer = output[len(shaped):]
    for marker in ("<END>", "\nUser:"):
        if marker in answer:
            answer = answer.split(marker, 1)[0]
    return answer.strip()



def _format_ask_response(reason: str) -> tuple[str, str, dict[str, Any]]:
    if reason in {"unsupported_or_side_effect_action", "write_or_execution_not_enabled"}:
        return (
            "No puedo modificar o borrar archivos con las herramientas locales actuales.",
            "blocked_unsupported",
            {"status": "BLOCKED_UNSUPPORTED"},
        )
    if reason == "ambiguous_web_or_local":
        return (
            "¿Querés que lo busque en este proyecto o en Internet?",
            "ask",
            {"status": "NEEDS_CLARIFICATION"},
        )
    if reason == "local_version_detection_not_enabled":
        return (
            "No tengo una herramienta local segura para detectar esa version instalada todavia.",
            "ask",
            {"status": "UNSUPPORTED_LOCAL_CAPABILITY"},
        )
    return (
        "Necesito un poco mas de contexto para hacerlo de forma segura.",
        "ask",
        {"status": "NEEDS_CLARIFICATION"},
    )



def _is_operation_history_request(prompt: str) -> bool:
    low = _normalized(prompt)
    return bool(re.search(r"\b(que fue|qué fue|que hice|ultimo que hiciste|ultimo cambio|ultima operacion|última operacion|lo ultimo que hiciste|lo último que hiciste)\b", low))


def _is_pending_state_question(prompt: str) -> bool:
    low = _normalized(prompt)
    return bool(re.search(
        r"\b(que vas a hacer|que vas a tocar|que archivos vas|que archivos pensas|que pensas tocar|que pensas hacer|exactamente|plan|propuesta|acciones exactas|dejaste afuera|excluido|incluido|destino|fingerprint)\b",
        low,
    ))


def _is_undo_request(prompt: str) -> bool:
    low = _normalized(prompt)
    return bool(re.search(r"\b(deshace|deshacelo|deshacer|undo|reverti|revertir)\b", low))

def _is_cancellation_request(prompt: str) -> bool:
    return _normalized(prompt) in {"cancelar", "cancela", "cancelalo", "stop", "para"}


def _ask_without_pending_response() -> RuntimeResponse:
    return RuntimeResponse(
        "No tengo ninguna propuesta o plan pendiente para confirmar.",
        "ask",
        True,
        {"capability": "confirmation", "status": "NO_PENDING_STATE", "success": False, "grounded": False},
    )

def _operation_history_response() -> RuntimeResponse:
    from .actions.multi import TRANSACTION_LEDGER_PATH, _read_jsonl

    if not TRANSACTION_LEDGER_PATH.exists():
        return RuntimeResponse(
            "No hice ninguna modificacion local todavia.",
            "operation_history",
            True,
            {"capability": "operation_history", "status": "EMPTY", "success": True, "grounded": True},
        )
    rows = _read_jsonl(TRANSACTION_LEDGER_PATH)
    if not rows:
        return RuntimeResponse(
            "No hice ninguna modificacion local todavia.",
            "operation_history",
            True,
            {"capability": "operation_history", "status": "EMPTY", "success": True, "grounded": True},
        )
    row = rows[-1]
    paths = list(row.get("changed_paths") or [])[:12]
    lines = [
        "Ultima operacion local registrada:",
        f"- transaction_id: {row.get('transaction_id')}",
        f"- timestamp: {row.get('timestamp')}",
        f"- status: {row.get('final_status')}",
        f"- reversible: {'si' if row.get('reversible') else 'no'}",
        f"- undo: {row.get('undo_status')}",
    ]
    if paths:
        lines.append("Paths afectados:")
        lines.extend(f"- {path}" for path in paths)
    return RuntimeResponse(
        "\n".join(lines),
        "operation_history",
        True,
        {"capability": "operation_history", "status": "FOUND", "success": True, "grounded": True, "transaction": row},
    )


def _recent_reference_kind(prompt: str) -> str | None:
    low = _normalized(prompt)
    if re.search(r"\b(el primero|la primera|primero|primer)\b", low):
        return "first"
    if re.search(r"\b(el segundo|la segunda|segundo|segunda)\b", low):
        return "second"
    if re.search(r"\b(el otro|la otra|otro tambien|otra tambien|el otro tambien|la otra tambien)\b", low):
        return "other"
    if re.search(r"\b(uno|ese|esa)\b", low):
        return "one"
    return None


def _is_read_recent_request(prompt: str) -> bool:
    low = _normalized(prompt)
    return bool(re.search(r"\b(leeme|lee|leer|read)\b", low) or _recent_reference_kind(prompt) in {"other", "first", "second"})


class ButterflyRuntime:
    def __init__(
        self,
        model=None,
        tokenizer=None,
        *,
        workspace_root: str | Path | None = None,
        brain_backend: BrainBackend | None = None,
        native_chat_backend: NativeChatBackend | None = None,
    ):
        if native_chat_backend is not None and any(value is not None for value in (brain_backend, model, tokenizer)):
            raise ValueError("Select either a legacy brain or a native chat brain")
        self.native_chat_backend = native_chat_backend
        self.brain = coerce_brain_backend(brain_backend=brain_backend, model=model, tokenizer=tokenizer)
        self.model = model if model is not None else getattr(self.brain, "model", None)
        self.tokenizer = tokenizer if tokenizer is not None else getattr(self.brain, "tokenizer", None)
        self.install_root = ROOT.resolve(strict=False)
        self.workspace_root = Path(workspace_root).resolve(strict=False) if workspace_root is not None else ROOT.resolve(strict=False)
        self._pending_action_plan = None
        self._pending_workspace_proposal = None
        self._pending_verification_query = None
        self._recent_files: list[str] = []
        self._recent_read_files: list[str] = []
        from .dialogue import DialogueContext
        self._dialogue_context = DialogueContext()


    def _ensure_runtime_state(self) -> None:
        if not hasattr(self, "brain"):
            self.brain = coerce_brain_backend(model=getattr(self, "model", None), tokenizer=getattr(self, "tokenizer", None))
        if not hasattr(self, "install_root"):
            self.install_root = ROOT.resolve(strict=False)
        if not hasattr(self, "workspace_root"):
            self.workspace_root = ROOT.resolve(strict=False)
        if not hasattr(self, "_pending_action_plan"):
            self._pending_action_plan = None
        if not hasattr(self, "_pending_workspace_proposal"):
            self._pending_workspace_proposal = None
        if not hasattr(self, "_recent_files"):
            self._recent_files = []
        if not hasattr(self, "_recent_read_files"):
            self._recent_read_files = []
        if not hasattr(self, "_dialogue_context"):
            from .dialogue import DialogueContext
            self._dialogue_context = DialogueContext()

    def _dialogue_metadata(self, prompt: str) -> dict[str, Any]:
        from .dialogue import understand_dialogue, update_dialogue_context

        act = understand_dialogue(prompt, self._dialogue_context)
        update_dialogue_context(self._dialogue_context, act, prompt)
        return {
            "dialogue_act": act.to_dict(),
            "dialogue_context": self._dialogue_context.snapshot(),
        }


    def _runtime_roots_metadata(self) -> dict[str, str]:
        return {
            "runtime_workspace": str(self.workspace_root),
            "butterfly_install_root": str(self.install_root),
        }

    def _remember_local_result(self, result) -> None:
        if not getattr(result, "success", False):
            return
        data = result.data or {}
        files: list[str] = []
        if result.tool == "filesystem.find":
            files = [str(item.get("path")) for item in data.get("matches", []) if item.get("path")]
        elif result.tool == "filesystem.list":
            files = [str(item.get("path")) for item in data.get("entries", []) if item.get("path") and item.get("is_file")]
        elif result.tool == "filesystem.read" and data.get("path"):
            path = str(data.get("path"))
            if path not in self._recent_read_files:
                self._recent_read_files.append(path)
        if files:
            self._recent_files = files[:50]

    def _resolve_recent_file_reference(self, prompt: str) -> str | None:
        kind = _recent_reference_kind(prompt)
        if kind is None or not self._recent_files:
            return None
        if kind == "first" and len(self._recent_files) >= 1:
            return self._recent_files[0]
        if kind == "second" and len(self._recent_files) >= 2:
            return self._recent_files[1]
        if kind == "other" and len(self._recent_files) == 2:
            for path in self._recent_files:
                if path not in self._recent_read_files:
                    return path
            return self._recent_files[1]
        if kind == "one" and len(self._recent_files) <= 2:
            return self._recent_files[0]
        return None

    def _ask_recent_reference(self) -> RuntimeResponse:
        if not self._recent_files:
            answer = "Necesito una ruta o un resultado reciente mas concreto para leerlo."
        else:
            lines = ["¿Cual queres que lea?"]
            for index, path in enumerate(self._recent_files[:10], start=1):
                lines.append(f"{index}. {path}")
            answer = "\n".join(lines)
        return RuntimeResponse(
            answer,
            "local",
            True,
            {"route": "local", "status": "NEEDS_CLARIFICATION", "success": False, "grounded": False, **self._runtime_roots_metadata()},
        )

    def _local_tool_response(self, prompt: str, *, tool_route=None) -> RuntimeResponse | None:
        from .tools.registry import execute_tool_call, select_local_tool

        call = select_local_tool(prompt, base_dir=self.workspace_root)
        if call is None:
            return None
        result = execute_tool_call(call, base_dir=self.workspace_root)
        self._remember_local_result(result)
        metadata = {
            "route": "local",
            "capability": "local",
            "tool": result.tool,
            "arguments": call.arguments,
            "success": result.success,
            "grounded": bool(result.success),
            "tool_call": call.to_dict(),
            "tool_result": result.to_dict(),
            **self._runtime_roots_metadata(),
        }
        if tool_route is not None:
            metadata["tool_route"] = tool_route.to_dict()
        metadata.update(result.metadata)
        route = "ask" if result.tool == "local.ask" else "local"
        if result.tool == "local.ask":
            reason = str(call.arguments.get("reason", ""))
            metadata["status"] = "UNSUPPORTED_LOCAL_CAPABILITY" if reason.endswith("_not_enabled") else "NEEDS_CLARIFICATION"
        metadata["route"] = route
        return RuntimeResponse(_format_local_answer(result), route, False, metadata)

    def neural_respond(
        self,
        prompt: str,
        history: list[tuple[str, str]] | None = None,
        *,
        max_new_tokens: int = 150,
        temperature: float = 0.58,
        top_k: int = 50,
        repetition_penalty: float = 1.24,
        min_new_tokens: int = 1,
    ) -> RuntimeResponse:
        history = history or []
        native = getattr(self, "native_chat_backend", None)
        if native is not None:
            result = native.chat(
                prompt, history[-4:], max_new_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k,
                repetition_penalty=repetition_penalty, min_new_tokens=min_new_tokens,
            )
            return RuntimeResponse(
                result["answer"], "neural", False,
                {"capability": "neural", "native_chat": True,
                 "model": native.model_metadata(),
                 "generation": {key: value for key, value in result.items() if key != "answer"}},
            )
        if self.brain is None:
            raise RuntimeError("No brain backend configured.")
        context = "".join(
            f"User: {user}\nButterfly: {answer}\n<END>\n"
            for user, answer in history[-4:]
        )
        shaped = context + f"User: {prompt}\nButterfly:"
        output = self.brain.generate(
            shaped,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
        )
        return RuntimeResponse(
            _extract_neural_answer(output, shaped),
            "neural",
            False,
            {"capability": "neural"},
        )

    def respond(
        self,
        prompt: str,
        history: list[tuple[str, str]] | None = None,
        **generation_kwargs,
    ) -> RuntimeResponse:
        # A verification offer has one-turn scope. It never authorizes
        # filesystem actions, and only the original displayed query is sent.
        verification_query = getattr(self, "_pending_verification_query", None)
        self._pending_verification_query = None
        verification_confirmed = False
        if (verification_query is not None
                and getattr(self, "native_chat_backend", None) is not None
                and getattr(self, "_pending_action_plan", None) is None
                and getattr(self, "_pending_workspace_proposal", None) is None):
            reply = _normalized(prompt).strip(" .!?¿¡")
            if reply == "verificar":
                prompt = "/search " + verification_query
                verification_confirmed = True
            elif reply in {"no", "nop", "cancelar", "cancela"}:
                return RuntimeResponse("De acuerdo, no consulte fuentes externas.", "ask", True,
                                       {"capability": "verification", "status": "VERIFICATION_DECLINED",
                                        "grounded": False, "success": True})
        deterministic = route_deterministic(prompt)
        if deterministic is not None:
            return deterministic

        self._ensure_runtime_state()
        dialogue_metadata = self._dialogue_metadata(prompt)

        from .actions import (
            ActionPlan,
            ActionResult,
            MultiActionPlan,
            TransactionResult,
            WorkspacePlanningResult,
            WorkspaceProposal,
            build_action_plan,
            build_multi_action_plan,
            build_undo_transaction_plan,
            build_workspace_proposal,
            concretize_workspace_proposal,
            execute_multi_action_plan,
            execute_plan,
            execute_undo_plan,
            execute_undo_transaction_plan,
            is_confirmation,
            is_local_action_intent,
            is_multi_action_intent,
            is_rejection,
            is_workspace_planning_intent,
            revise_workspace_proposal,
            verify_confirmation,
        )

        pending_workspace = getattr(self, "_pending_workspace_proposal", None)
        if pending_workspace is not None:
            if _is_cancellation_request(prompt):
                self._pending_workspace_proposal = None
                result = WorkspacePlanningResult("CANCELLED", "user cancelled the pending workspace proposal", pending_workspace.observation, {"proposal_id": pending_workspace.proposal_id})
                return RuntimeResponse(_format_workspace_result(result), "workspace_planning", True, _workspace_metadata(result))
            if is_rejection(prompt):
                self._pending_workspace_proposal = None
                result = WorkspacePlanningResult("REJECTED", "user rejected the pending workspace proposal", pending_workspace.observation, {"proposal_id": pending_workspace.proposal_id})
                return RuntimeResponse(_format_workspace_result(result), "workspace_planning", True, _workspace_metadata(result))
            if is_confirmation(prompt):
                if not verify_confirmation(pending_workspace, prompt):
                    self._pending_workspace_proposal = None
                    result = WorkspacePlanningResult("STALE", "confirmation did not match the pending workspace proposal fingerprint", pending_workspace.observation, {"proposal_id": pending_workspace.proposal_id})
                    return RuntimeResponse(_format_workspace_result(result), "workspace_planning", True, _workspace_metadata(result))
                self._pending_workspace_proposal = None
                outcome = concretize_workspace_proposal(pending_workspace)
                if isinstance(outcome, MultiActionPlan):
                    self._pending_action_plan = outcome
                    answer = "Propuesta aprobada. Ahora va el plan exacto a confirmar.\n" + _format_multi_action_plan(outcome)
                    return RuntimeResponse(answer, "multi_action", True, _transaction_metadata(outcome, pending=True))
                return RuntimeResponse(_format_transaction_result(outcome), "multi_action", True, _transaction_metadata(outcome))
            if _is_pending_state_question(prompt):
                answer = "Esto todavia es una propuesta; despues de aprobarla te mostrare las acciones exactas.\n" + _format_workspace_proposal(pending_workspace)
                return RuntimeResponse(answer, "workspace_planning", True, _workspace_metadata(pending_workspace, pending=True))
            revised = revise_workspace_proposal(pending_workspace, prompt)
            if isinstance(revised, WorkspaceProposal):
                self._pending_workspace_proposal = revised
                return RuntimeResponse(_format_workspace_proposal(revised), "workspace_planning", True, _workspace_metadata(revised, pending=True))
            if isinstance(revised, WorkspacePlanningResult):
                return RuntimeResponse(_format_workspace_result(revised), "workspace_planning", True, _workspace_metadata(revised))

        pending = getattr(self, "_pending_action_plan", None)
        if pending is not None:
            if _is_cancellation_request(prompt) or is_rejection(prompt):
                self._pending_action_plan = None
                if isinstance(pending, MultiActionPlan):
                    result = TransactionResult(pending.plan_id, "CANCELLED", [], [], "user cancelled the pending plan", None, {})
                    return RuntimeResponse(_format_transaction_result(result), "multi_action", True, _transaction_metadata(result))
                result = ActionResult(pending.action_id, "CANCELLED", [], "user cancelled the pending action", False, {})
                return RuntimeResponse(_format_action_result(result), "local_action", True, _action_metadata(result))
            if is_confirmation(prompt):
                if not verify_confirmation(pending, prompt):
                    self._pending_action_plan = None
                    if isinstance(pending, MultiActionPlan):
                        result = TransactionResult(pending.plan_id, "CANCELLED", [], [], "confirmation did not match the pending plan fingerprint", None, {})
                        return RuntimeResponse(_format_transaction_result(result), "multi_action", True, _transaction_metadata(result))
                    result = ActionResult(pending.action_id, "CANCELLED", [], "confirmation did not match the pending plan fingerprint", False, {})
                    return RuntimeResponse(_format_action_result(result), "local_action", True, _action_metadata(result))
                self._pending_action_plan = None
                if isinstance(pending, MultiActionPlan):
                    result = execute_undo_transaction_plan(pending) if pending.plan_id.startswith("undo-") else execute_multi_action_plan(pending)
                    return RuntimeResponse(_format_transaction_result(result), "multi_action", True, _transaction_metadata(result))
                result = execute_undo_plan(pending) if pending.tool == "filesystem.undo_last" else execute_plan(pending)
                return RuntimeResponse(_format_action_result(result), "local_action", True, _action_metadata(result))
            if _is_pending_state_question(prompt):
                if isinstance(pending, MultiActionPlan):
                    return RuntimeResponse(_format_multi_action_plan(pending), "multi_action", True, _transaction_metadata(pending, pending=True))
                return RuntimeResponse(_format_action_plan(pending), "local_action", True, _action_metadata(pending, pending=True))

        if is_confirmation(prompt) or is_rejection(prompt) or _is_cancellation_request(prompt):
            # Ordinary conversational feedback is not approval of an action.
            # Pending plans were handled above; explicit cancellation and
            # fingerprint confirmations still fail closed without a plan.
            if (getattr(self, "native_chat_backend", None) is not None and history
                    and _normalized(prompt).strip(" .!?¿¡") in {"si", "sisi", "no", "nop", "ok", "okay"}):
                response = self.neural_respond(prompt, history, **generation_kwargs)
                response.metadata.update(dialogue_metadata)
                response.metadata["routing_policy"] = "native_feedback_without_pending_action"
                return response
            return _ask_without_pending_response()
        if _is_pending_state_question(prompt) and not _is_undo_request(prompt):
            return _ask_without_pending_response()
        if _is_operation_history_request(prompt):
            return _operation_history_response()

        if _is_read_recent_request(prompt) and _recent_reference_kind(prompt) is not None:
            referenced = self._resolve_recent_file_reference(prompt)
            if referenced is None:
                return self._ask_recent_reference()
            local_response = self._local_tool_response(f"leeme \"{referenced}\"")
            if local_response is not None:
                return local_response

        if is_workspace_planning_intent(prompt):
            outcome = build_workspace_proposal(prompt, base_dir=self.workspace_root)
            if isinstance(outcome, WorkspaceProposal):
                self._pending_workspace_proposal = outcome
                return RuntimeResponse(_format_workspace_proposal(outcome), "workspace_planning", True, _workspace_metadata(outcome, pending=True))
            return RuntimeResponse(_format_workspace_result(outcome), "workspace_planning", True, _workspace_metadata(outcome))

        if _is_undo_request(prompt):
            outcome = build_undo_transaction_plan(base_dir=self.workspace_root)
            if isinstance(outcome, MultiActionPlan):
                self._pending_action_plan = outcome
                return RuntimeResponse(_format_multi_action_plan(outcome), "multi_action", True, _transaction_metadata(outcome, pending=True))
            status = getattr(outcome.status, "value", str(outcome.status)) if hasattr(outcome, "status") else ""
            if status != "FAILED_BEFORE_EXECUTION":
                return RuntimeResponse(_format_transaction_result(outcome), "multi_action", True, _transaction_metadata(outcome))

        if is_multi_action_intent(prompt):
            outcome = build_multi_action_plan(prompt, base_dir=self.workspace_root)
            if isinstance(outcome, MultiActionPlan):
                self._pending_action_plan = outcome
                return RuntimeResponse(_format_multi_action_plan(outcome), "multi_action", True, _transaction_metadata(outcome, pending=True))
            return RuntimeResponse(_format_transaction_result(outcome), "multi_action", True, _transaction_metadata(outcome))

        if is_local_action_intent(prompt):
            outcome = build_action_plan(prompt, base_dir=self.workspace_root)
            if isinstance(outcome, ActionPlan):
                self._pending_action_plan = outcome
                return RuntimeResponse(_format_action_plan(outcome), "local_action", True, _action_metadata(outcome, pending=True))
            return RuntimeResponse(_format_action_result(outcome), "local_action", True, _action_metadata(outcome))
        local_response = self._local_tool_response(prompt)
        if local_response is not None:
            return local_response

        native_chat = getattr(self, "native_chat_backend", None) is not None
        if native_chat:
            # A lexical memory hit is not evidence of a retrieval request.
            # Keep deterministic tool/safety decisions; do not let the legacy
            # learned router preempt normal native conversation. No memory
            # lookup is needed until the selected route actually needs it.
            knowledge_store = None
            tool_route = determine_tool_route(prompt, memory_available=False, use_learned=False)
        else:
            knowledge_store = KnowledgeStore()
            memory_hits = knowledge_store.search(prompt, limit=1, require_fresh=bool(TEMPORAL_RE.search(prompt)))
            tool_route = determine_tool_route(prompt, memory_available=bool(memory_hits))

        if tool_route.route == ToolRoute.ASK or tool_route.route == "ASK":
            answer, route, extra = _format_ask_response(tool_route.reason_code)
            metadata = {
                "capability": route,
                "trigger": tool_route.reason_code,
                "tool_route": tool_route.to_dict(),
                "grounded": False,
                "success": False,
            }
            metadata.update(extra)
            metadata.update(dialogue_metadata)
            return RuntimeResponse(answer, route, True, metadata)

        if tool_route.route == ToolRoute.CALCULATE or tool_route.route == "CALCULATE":
            return RuntimeResponse(
                "No pude resolver esa cuenta con el parser aritmetico seguro.",
                "arithmetic",
                True,
                {
                    "capability": "arithmetic",
                    "status": "UNSUPPORTED_ARITHMETIC_FORM",
                    "tool_route": tool_route.to_dict(),
                    "grounded": False,
                    "success": False,
                },
            )

        if tool_route.route == ToolRoute.LOCAL or tool_route.route == "LOCAL":
            from .tools.registry import execute_tool_call, select_local_tool

            call = select_local_tool(prompt, base_dir=self.workspace_root)
            if call is None:
                return RuntimeResponse(
                    "Necesito una referencia local mas concreta para hacerlo de forma segura.",
                    "local",
                    False,
                    {"route": "local", "success": False, "grounded": False, "tool_route": tool_route.to_dict()},
                )
            result = execute_tool_call(call, base_dir=self.workspace_root)
            metadata = {
                "route": "local",
                "capability": "local",
                "tool": result.tool,
                "arguments": call.arguments,
                "success": result.success,
                "grounded": bool(result.success),
                "tool_call": call.to_dict(),
                "tool_result": result.to_dict(),
                "tool_route": tool_route.to_dict(),
            }
            metadata.update(result.metadata)
            route = "ask" if result.tool == "local.ask" else "local"
            if result.tool == "local.ask":
                reason = str(call.arguments.get("reason", ""))
                metadata["status"] = "UNSUPPORTED_LOCAL_CAPABILITY" if reason.endswith("_not_enabled") else "NEEDS_CLARIFICATION"
            metadata["route"] = route
            return RuntimeResponse(_format_local_answer(result), route, False, metadata)

        if tool_route.route in {ToolRoute.SEARCH, ToolRoute.MEMORY, "SEARCH", "MEMORY"}:
            if knowledge_store is None:
                knowledge_store = KnowledgeStore()
            mode = "web" if tool_route.route == ToolRoute.SEARCH or tool_route.route == "SEARCH" else "memory"
            knowledge_request = parse_knowledge_request(prompt)
            query = prompt
            trigger = tool_route.reason_code
            if knowledge_request is not None and knowledge_request.get("mode") == mode:
                query = knowledge_request["query"]
                trigger = knowledge_request["trigger"]
            try:
                result = answer_knowledge_query(query, mode=mode, store=knowledge_store)
            except TypeError as exc:
                if "unexpected keyword argument 'store'" not in str(exc):
                    raise
                result = answer_knowledge_query(query, mode=mode)
            metadata = dict(result)
            metadata["capability"] = result["route"]
            metadata["trigger"] = "confirmed_verification" if verification_confirmed else trigger
            metadata["tool_route"] = tool_route.to_dict()
            metadata.update(dialogue_metadata)
            return RuntimeResponse(result["answer"], result["route"], False, metadata)

        if native_chat:
            advice = suggest_native_verification(prompt, tool_route)
            if advice is not None:
                if (getattr(self, "_pending_action_plan", None) is None
                        and getattr(self, "_pending_workspace_proposal", None) is None):
                    self._pending_verification_query = prompt.strip()
                    message = ("No puedo confirmar ese dato con mi conocimiento interno. "
                               f"Consulta propuesta: {prompt.strip()}\n"
                               "Escribi verificar para enviar solo esa consulta a los buscadores, "
                               "si no contiene informacion privada, o no para rechazarla.")
                else:
                    message = ("No puedo confirmar ese dato con mi conocimiento interno. "
                               "Resolve primero el plan pendiente; podes usar /search despues.")
                return RuntimeResponse(
                    message,
                    "ask", False,
                    {"capability": "verification", "status": "VERIFICATION_SUGGESTED",
                     "grounded": False, "success": False,
                     "tool_route": tool_route.to_dict(),
                     "verification_advice": advice.to_dict(),
                     "routing_policy": "native_learned_verification_advisory",
                     **dialogue_metadata},
                )

        response = self.neural_respond(prompt, history, **generation_kwargs)
        if native_chat:
            response.metadata["tool_route"] = tool_route.to_dict()
            response.metadata["routing_policy"] = "native_conversation_default"
        response.metadata.update(dialogue_metadata)
        return response

def runtime_fingerprint_payload() -> dict[str, Any]:
    return {
        "capabilities": load_capabilities(),
        "parse_exact_output": inspect.getsource(parse_exact_output),
        "parse_arithmetic": inspect.getsource(parse_arithmetic),
        "parse_arithmetic_truth_claim": inspect.getsource(parse_arithmetic_truth_claim),
        "parse_explicit_unknown": inspect.getsource(parse_explicit_unknown),
        "route_deterministic": inspect.getsource(route_deterministic),
        "determine_tool_route": inspect.getsource(determine_tool_route),
        "parse_knowledge_request": inspect.getsource(parse_knowledge_request),
        "answer_knowledge_query": inspect.getsource(answer_knowledge_query),
        "runtime_respond": inspect.getsource(ButterflyRuntime.respond),
    }

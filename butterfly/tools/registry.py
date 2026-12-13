from __future__ import annotations

import re
from pathlib import Path
import unicodedata
from typing import Any

from ..config import CONFIG_DIR, ROOT, load_json
from .filesystem import DEFAULT_IGNORED_DIRS, LocalPathPolicy, find_files, get_file_info, list_directory, read_text_file, resolve_path, search_text
from .system import get_cpu_info, get_current_time, get_disk_usage, get_memory_usage, get_python_info, get_system_info, list_processes
from .types import PROHIBITED_TOOL_NAMES, READ_ONLY_TOOLS, ToolCall, ToolResult, is_read_only_tool

PATH_RE = re.compile(r"[A-Za-z]:\\[^\n\r\"']+|(?:\.{1,2}[\\/][^\n\r\"']+)|(?:[/~][^\n\r\"']+)")
EXT_RE = re.compile(r"\.([A-Za-z0-9_]{1,12})\b")
QUOTED_RE = re.compile(r'["\']([^"\']{1,260})["\']')


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(str(text or "").lower())).strip()


def _ignored_dirs_from_config() -> tuple[str, ...]:
    cfg = load_json(CONFIG_DIR / "local_tools.json", {})
    if not isinstance(cfg, dict):
        return DEFAULT_IGNORED_DIRS
    project_search = cfg.get("project_search")
    if not isinstance(project_search, dict):
        return DEFAULT_IGNORED_DIRS
    ignored = project_search.get("ignored_dirs")
    if not isinstance(ignored, list):
        return DEFAULT_IGNORED_DIRS
    values = tuple(str(item).strip() for item in ignored if str(item).strip())
    return values or DEFAULT_IGNORED_DIRS


def _policy(base_dir: Path | None = None, *, include_ignored: bool = False) -> LocalPathPolicy:
    return LocalPathPolicy(
        base_dir=(base_dir or Path.cwd()).resolve(strict=False),
        max_depth=6,
        max_files=3000,
        max_results=120,
        timeout_seconds=4.0,
        ignored_dirs=_ignored_dirs_from_config(),
        include_ignored=include_ignored,
    )


def _first_path(prompt: str) -> str | None:
    quoted = QUOTED_RE.search(prompt)
    if quoted and any(marker in quoted.group(1) for marker in ("\\", "/", ".")):
        return quoted.group(1).strip()
    match = PATH_RE.search(prompt)
    if match:
        return match.group(0).strip().rstrip("?.!,;")
    low = _normalized(prompt)
    if re.search(r"\breadme\b", low):
        return "README"
    if re.search(r"\b(este proyecto|el proyecto|esta carpeta|aca|aqui)\b", low):
        return "."
    if re.search(r"(?:^|\s)\.\s*$", prompt.strip()):
        return "."
    simple_file = re.search(r"\b([A-Za-z0-9_.-]+\.(?:md|txt|json|py|toml|yaml|yml|log|bat|sh|cfg|ini))\b", prompt, flags=re.I)
    if simple_file:
        return simple_file.group(1)
    return None


def _extension(prompt: str) -> str | None:
    matches = EXT_RE.findall(prompt)
    if matches:
        return "." + matches[-1].lower()
    low = _normalized(prompt)
    named = re.search(r"\b(py|python|txt|texto|textos|json|md|markdown|logs?|exe|csv|toml|ya?ml|png|jpe?g|bat|sh)\b", low)
    if named:
        value = named.group(1)
        return {
            "py": ".py",
            "python": ".py",
            "txt": ".txt",
            "texto": ".txt",
            "textos": ".txt",
            "json": ".json",
            "md": ".md",
            "markdown": ".md",
            "log": ".log",
            "logs": ".log",
            "exe": ".exe",
            "csv": ".csv",
            "toml": ".toml",
            "yaml": ".yaml",
            "yml": ".yml",
            "png": ".png",
            "jpg": ".jpg",
            "jpeg": ".jpeg",
            "bat": ".bat",
            "sh": ".sh",
        }[value]
    return None

def _query_after_markers(prompt: str, markers: tuple[str, ...]) -> str | None:
    low = _normalized(prompt)
    for marker in markers:
        index = low.find(marker)
        if index >= 0:
            return prompt[index + len(marker):].strip(" :?.!\"") or None
    return None



def _include_ignored_requested(low: str) -> bool:
    return bool(re.search(
        r"\b(inclui|incluye|incluir|tambien|también|con)\b.*\b(\.venv|venv|site-packages|node_modules|cache|caches|\.git)\b",
        low,
    ))

def _contains_write_intent(low: str) -> bool:
    return bool(re.search(
        r"\b(borra|borrame|elimina|renombra|renombralo|mueve|move|mov[eé]|copia|copy|escribi|escribe|append|"
        r"agrega|agreg[aá]|crea|cre[aá]|mkdir|kill|mata|cerr[aá]|instala|desinstala|descarga|ejecuta|run|shell|cmd|powershell)\b",
        low,
    ))


def _has_local_context(low: str, path: str | None, ext: str | None) -> bool:
    if path or ext:
        return True
    return bool(re.search(
        r"\b(en este proyecto|este proyecto|el proyecto|esta carpeta|dentro de|en mi compu|en esta pc|localmente|"
        r"mis archivos|archivo local|carpeta local)\b",
        low,
    ))


def _looks_like_web_or_concept_request(low: str) -> bool:
    return bool(re.search(
        r"\b(que es|qué es|explicame|explica|como funciona|que significa|para que sirve|"
        r"fuentes sobre|documentacion de|documentación de|docs oficiales|en internet|web|diferencia entre)\b",
        low,
    ))


def select_local_tool(prompt: str, *, base_dir: Path | None = None) -> ToolCall | None:
    raw = str(prompt or "").strip()
    low = _normalized(raw)
    if not raw:
        return None
    if _contains_write_intent(low):
        return ToolCall("local.unsupported", {"reason": "write_or_execution_not_enabled"})

    if re.fullmatch(r"[¿?¡! ]*(?:en que (?:ano|anio) estamos|que (?:ano|anio) es|cual es el (?:ano|anio) actual|(?:que|en que) (?:mes|dia) estamos)[¿?¡!. ]*", low):
        return ToolCall("system.time", {})
    if re.search(r"\b(hora|fecha|current time|que dia es)\b", low):
        return ToolCall("system.time", {})
    if re.search(r"\b(version(?: de)? python|python)\b", low) and re.search(r"\b(tengo|instalada|instalado|executable|exe|en esta pc|en mi pc)\b", low):
        return ToolCall("system.python", {})
    if re.search(r"\b(version.*ollama|ollama.*version)\b", low) and re.search(r"\b(tengo|instalada|instalado|en esta pc|en mi pc|local)\b", low):
        return ToolCall("local.ask", {"reason": "local_version_detection_not_enabled", "subject": "ollama"})
    if re.search(r"\b(espacio|discos?|disk|storage|libre en [a-z]:|queda en [a-z]:)\b", low):
        return ToolCall("system.disk", {"path": _first_path(raw)})
    if re.search(r"\b(memoria ram disponible|ram disponible|ram estoy usando|memoria disponible|memoria usada|memory usage)\b", low):
        return ToolCall("system.memory", {})
    if re.search(r"\b(mi cpu|cpu info|procesador|nucleos|cores)\b", low):
        return ToolCall("system.cpu", {})
    if re.search(r"\b(procesos?|python corriendo|ollama prendido|ollama corriendo|prendido ollama|corriendo ollama)\b", low):
        query = "python" if "python" in low else "ollama" if "ollama" in low else None
        return ToolCall("system.processes", {"query": query})
    if re.search(r"\b(info de sistema|sistema de esta pc|plataforma de esta pc|datos de computadora)\b", low) and not _first_path(raw):
        return ToolCall("system.info", {})
    if re.search(r"\b(que tengo instalado|tengo instalado|programas instalados|version.*java|java.*version)\b", low) and re.search(r"\b(tengo|instalado|instalada|esta pc|mi pc|en windows)\b", low):
        return ToolCall("system.info", {"query": "installed_or_java"})

    path = _first_path(raw)
    ext = _extension(raw)
    local_context = _has_local_context(low, path, ext)
    if _looks_like_web_or_concept_request(low) and not local_context:
        return None

    if re.search(r"\b(donde aparece|aparece|buscar texto|busca texto|search_text|contiene)\b", low):
        query = _query_after_markers(raw, ("donde aparece", "aparece", "buscar texto", "busca texto", "contiene"))
        if not path and re.search(r"\b(este proyecto|proyecto|esta carpeta)\b", low):
            path = "."
        if query:
            query = re.sub(r"\b(en|dentro de|este proyecto|el proyecto|esta carpeta)\b.*$", "", query, flags=re.I).strip(" :?.!") or query
        return ToolCall("filesystem.search_text", {"root": path or ".", "query": query or "", "extension": ext, "include_ignored": _include_ignored_requested(low)})
    if re.search(r"\b(leeme|lee|leer|read|resumilo|resumir)\b", low):
        return ToolCall("filesystem.read", {"path": path}) if path else ToolCall("local.ask", {"reason": "missing_path"})
    if re.search(r"\b(info|metadata|tamano|tamaño|fecha modificacion|modificado|modifique hoy|modificados hoy)\b", low):
        if "modifi" in low and (not path or re.search(r"\b(esta carpeta|este proyecto|proyecto)\b", low)):
            return ToolCall("filesystem.find", {"root": path or ".", "modified_today": True, "extension": ext, "include_ignored": _include_ignored_requested(low)})
        return ToolCall("filesystem.info", {"path": path}) if path else ToolCall("local.ask", {"reason": "missing_path"})
    if re.search(r"\b(que archivos hay|listar|lista|ls|dir|carpetas?)\b", low):
        return ToolCall("filesystem.list", {"path": path or "."})

    if re.search(r"\b(busca|buscame|encontra|encuentra|find|archivos?)\b", low):
        if not path and re.search(r"\b(en este proyecto|este proyecto|el proyecto|esta carpeta|dentro de)\b", low):
            path = "."
        if not path and re.search(r"\bresearchpacket\b", low):
            return ToolCall("local.ask", {"reason": "ambiguous_web_or_local"})
        if not _has_local_context(low, path, ext):
            return None
        query = None
        if not ext:
            query = _query_after_markers(raw, ("buscame", "busca", "buscar", "encontra", "encuentra", "find"))
            if query:
                query = re.sub(r"\b(de|en|aca|aqui|esta carpeta|este proyecto|el proyecto)\b.*$", "", query, flags=re.I).strip(" :?.!") or None
        return ToolCall("filesystem.find", {"root": path or ".", "extension": ext, "query": query, "include_ignored": _include_ignored_requested(low)})
    return None


def execute_tool_call(call: ToolCall, *, base_dir: Path | None = None) -> ToolResult:
    if call.tool in {"local.ask", "local.unsupported"}:
        return ToolResult(call.tool, False, None, call.arguments.get("reason", "local tool cannot run"), {"arguments": call.arguments})
    if not is_read_only_tool(call.tool):
        return ToolResult(call.tool, False, None, "tool is not in read-only allowlist", {"arguments": call.arguments})
    if any(word in call.tool for word in PROHIBITED_TOOL_NAMES):
        return ToolResult(call.tool, False, None, "prohibited tool name", {"arguments": call.arguments})

    args = dict(call.arguments)
    policy = _policy(base_dir, include_ignored=bool(args.get("include_ignored")))
    if call.tool == "filesystem.list":
        return list_directory(args.get("path"), policy=policy)
    if call.tool == "filesystem.find":
        return find_files(
            args.get("root"),
            query=args.get("query"),
            extension=args.get("extension"),
            modified_today=bool(args.get("modified_today")),
            policy=policy,
        )
    if call.tool == "filesystem.info":
        return get_file_info(args.get("path"), policy=policy)
    if call.tool == "filesystem.read":
        return read_text_file(args.get("path"), policy=policy)
    if call.tool == "filesystem.search_text":
        return search_text(args.get("root") or ".", args.get("query") or "", extension=args.get("extension"), policy=policy)
    if call.tool == "system.time":
        return get_current_time()
    if call.tool == "system.info":
        return get_system_info()
    if call.tool == "system.disk":
        return get_disk_usage(args.get("path") or base_dir or Path.cwd())
    if call.tool == "system.memory":
        return get_memory_usage()
    if call.tool == "system.cpu":
        return get_cpu_info()
    if call.tool == "system.processes":
        return list_processes(query=args.get("query"))
    if call.tool == "system.python":
        return get_python_info()
    return ToolResult(call.tool, False, None, "unhandled local tool", {"arguments": call.arguments})


__all__ = ["select_local_tool", "execute_tool_call"]

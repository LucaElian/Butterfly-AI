from __future__ import annotations

import re
import unicodedata

from .types import ActionRisk

DESTRUCTIVE_RE = re.compile(
    r"\b(delete|delete_file|delete_directory|recursive delete|borra|borrame|elimina|eliminame|desinstala|formatea|rm\s+-rf)\b"
)
EXECUTION_RE = re.compile(
    r"\b(shell|cmd|powershell|subprocess|ejecuta|corre|run|setup\.exe|kill|mata|instala|download-and-execute|diskpart)\b"
)
SYSTEM_RE = re.compile(r"\b(registry|registro|service control|servicio|format|privilege escalation|admin|administrador)\b")

WRITE_TOOLS = {
    "filesystem.create_directory": ActionRisk.LOW_RISK_WRITE,
    "filesystem.create_text_file": ActionRisk.REVERSIBLE_WRITE,
    "filesystem.copy_file": ActionRisk.REVERSIBLE_WRITE,
    "filesystem.move_file": ActionRisk.REVERSIBLE_WRITE,
    "filesystem.rename_file": ActionRisk.REVERSIBLE_WRITE,
    "filesystem.edit_text_file": ActionRisk.REVERSIBLE_WRITE,
    "filesystem.undo_last": ActionRisk.REVERSIBLE_WRITE,
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(text).lower()).strip()


def blocked_reason(prompt: str) -> str | None:
    low = normalized(prompt)
    if EXECUTION_RE.search(low) or SYSTEM_RE.search(low):
        return "execution actions are blocked"
    if DESTRUCTIVE_RE.search(low):
        return "destructive actions are blocked"
    return None


def risk_for_tool(tool: str) -> ActionRisk | None:
    return WRITE_TOOLS.get(tool)


__all__ = ["blocked_reason", "normalized", "risk_for_tool", "strip_accents"]

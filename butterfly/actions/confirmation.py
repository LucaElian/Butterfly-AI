from __future__ import annotations

import re

from .policy import normalized
from .types import ActionPlan

_CONFIRM_WORDS = {"si", "sí", "sisi", "confirmar", "confirmo", "dale", "ok", "okay", "va", "hacelo"}
_REJECT_WORDS = {"no", "nop", "cancelar", "cancela", "cancelalo", "stop", "para"}


def is_confirmation(prompt: str) -> bool:
    low = normalized(prompt)
    if low in {normalized(word) for word in _CONFIRM_WORDS}:
        return True
    return bool(re.fullmatch(r"(?:confirmar|confirmo)\s+[a-f0-9]{8,64}", low))


def is_rejection(prompt: str) -> bool:
    return normalized(prompt) in {normalized(word) for word in _REJECT_WORDS}


def verify_confirmation(plan: ActionPlan, prompt: str) -> bool:
    low = normalized(prompt)
    if re.search(r"[a-f0-9]{8,64}", low):
        return plan.fingerprint in low
    return is_confirmation(prompt)


__all__ = ["is_confirmation", "is_rejection", "verify_confirmation"]

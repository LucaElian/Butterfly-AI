from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ToolRoute(str, Enum):
    ANSWER = "ANSWER"
    MEMORY = "MEMORY"
    SEARCH = "SEARCH"
    ASK = "ASK"
    CALCULATE = "CALCULATE"
    LOCAL = "LOCAL"


VALID_DECISION_SOURCES = {"deterministic", "learned", "fallback"}


@dataclass(frozen=True)
class ToolDecision:
    route: ToolRoute
    confidence: float
    reason_code: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", coerce_tool_route(self.route))
        if self.source not in VALID_DECISION_SOURCES:
            raise ValueError(f"invalid tool decision source: {self.source}")
        confidence = max(0.0, min(1.0, float(self.confidence)))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "reason_code", str(self.reason_code or "unspecified"))

    @property
    def reason(self) -> str:
        return self.reason_code

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "route": self.route.value,
            "confidence": self.confidence,
            "reason": self.reason_code,
            "reason_code": self.reason_code,
            "source": self.source,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


def coerce_tool_route(value: str | ToolRoute) -> ToolRoute:
    if isinstance(value, ToolRoute):
        return value
    try:
        return ToolRoute(str(value).upper())
    except ValueError as exc:
        raise ValueError(f"unsupported tool route: {value!r}") from exc


__all__ = ["ToolDecision", "ToolRoute", "VALID_DECISION_SOURCES", "coerce_tool_route"]

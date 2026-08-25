from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .checkpoint import load_entry
from .generation import generate as legacy_generate
from .registry import get_active_entry


@dataclass(frozen=True)
class BrainGenerationConfig:
    max_new_tokens: int = 160
    temperature: float = 0.7
    top_k: int | None = 50
    repetition_penalty: float = 1.20
    min_new_tokens: int = 1


class BrainBackend(Protocol):
    @property
    def context_limit(self) -> int:
        ...

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_k: int | None = 50,
        repetition_penalty: float = 1.20,
        min_new_tokens: int = 1,
    ) -> str:
        ...

    def count_tokens(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> int:
        ...

    def model_metadata(self) -> dict[str, Any]:
        ...


@dataclass
class LegacyBrainBackend:
    model: Any
    tokenizer: Any
    entry: dict[str, Any] | None = None
    payload: dict[str, Any] | None = None
    device: str | None = None

    @classmethod
    def from_entry(cls, entry: dict[str, Any], *, device: str = "cpu") -> "LegacyBrainBackend":
        model, payload, tokenizer = load_entry(entry, device=device)
        return cls(model=model, tokenizer=tokenizer, entry=dict(entry), payload=payload, device=device)

    @classmethod
    def active(cls, *, device: str = "cpu") -> "LegacyBrainBackend":
        entry = get_active_entry()
        if not entry:
            raise FileNotFoundError("No ACTIVE Butterfly model.")
        return cls.from_entry(entry, device=device)

    @property
    def context_limit(self) -> int:
        cfg = getattr(self.model, "cfg", None)
        return int(getattr(cfg, "max_seq_len"))

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.7,
        top_k: int | None = 50,
        repetition_penalty: float = 1.20,
        min_new_tokens: int = 1,
    ) -> str:
        return legacy_generate(
            self.model,
            prompt,
            self.tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
        )

    def count_tokens(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> int:
        try:
            return len(self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos))
        except TypeError:
            tokens = list(self.tokenizer.encode(text))
            if add_bos and hasattr(self.tokenizer, "BOS"):
                tokens.insert(0, self.tokenizer.BOS)
            if add_eos and hasattr(self.tokenizer, "EOS"):
                tokens.append(self.tokenizer.EOS)
            return len(tokens)

    def model_metadata(self) -> dict[str, Any]:
        cfg = getattr(self.model, "cfg", None)
        entry = self.entry or {}
        payload = self.payload or {}
        tokenizer_vocab = getattr(self.tokenizer, "vocab_size", None)
        if tokenizer_vocab is None and cfg is not None:
            tokenizer_vocab = getattr(cfg, "vocab_size", None)
        return {
            "backend_name": "legacy17m",
            "backend_type": "legacy",
            "model_name": type(self.model).__name__,
            "model_version": entry.get("version"),
            "model_status": entry.get("status"),
            "model_path": entry.get("path"),
            "parameter_count": _parameter_count(self.model),
            "context_limit": self.context_limit,
            "tokenizer_identifier": type(self.tokenizer).__name__,
            "tokenizer_vocab": tokenizer_vocab,
            "supports_training": True,
            "checkpoint_format": payload.get("format"),
            "device": self.device or _model_device(self.model),
        }


def _parameter_count(model: Any) -> int | None:
    if hasattr(model, "parameter_count"):
        return int(model.parameter_count())
    if hasattr(model, "parameters"):
        return int(sum(param.numel() for param in model.parameters()))
    return None


def _model_device(model: Any) -> str | None:
    if not hasattr(model, "parameters"):
        return None
    try:
        return str(next(model.parameters()).device)
    except (StopIteration, TypeError):
        return None


def coerce_brain_backend(
    *,
    brain_backend: BrainBackend | None = None,
    model: Any = None,
    tokenizer: Any = None,
    entry: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    device: str | None = None,
) -> BrainBackend | None:
    if brain_backend is not None:
        return brain_backend
    if model is None or tokenizer is None:
        return None
    return LegacyBrainBackend(model=model, tokenizer=tokenizer, entry=entry, payload=payload, device=device)


def load_legacy_backend(entry: dict[str, Any], *, device: str = "cpu") -> LegacyBrainBackend:
    return LegacyBrainBackend.from_entry(entry, device=device)


def load_active_backend(*, device: str = "cpu") -> LegacyBrainBackend:
    entry = get_active_entry()
    if not entry:
        raise FileNotFoundError("No ACTIVE Butterfly model.")
    return LegacyBrainBackend.from_entry(entry, device=device)

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .checkpoint import load_entry
from .generation import generate as legacy_generate
from .registry import get_active_entry, get_candidate_entry, get_lab_entry

LEGACY_BACKEND_ID = "legacy17m"
VNEXT_BACKEND_ID = "vnext"
DEFAULT_BACKEND_ID = LEGACY_BACKEND_ID
DEFAULT_MODEL_REF = "active"
LEGACY_ACTIVE_MODEL_REF = "active"
LEGACY_LAB_MODEL_REF = "lab"
LEGACY_CANDIDATE_MODEL_REF = "candidate"


@dataclass(frozen=True)
class BrainSelection:
    backend_id: str = DEFAULT_BACKEND_ID
    model_ref: str = DEFAULT_MODEL_REF


@dataclass(frozen=True)
class BrainGenerationConfig:
    max_new_tokens: int = 160
    temperature: float = 0.7
    top_k: int | None = 50
    repetition_penalty: float = 1.20
    min_new_tokens: int = 1


@dataclass(frozen=True)
class BrainBackendDefinition:
    backend_id: str
    backend_name: str
    available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "backend_name": self.backend_name,
            "available": self.available,
            "reason": self.reason,
        }


class BrainBackendError(RuntimeError):
    pass


class UnknownBrainBackend(BrainBackendError):
    pass


class BrainBackendUnavailable(BrainBackendError):
    pass


class InvalidBrainModelRef(BrainBackendError):
    pass


class BrainModelRefUnavailable(BrainBackendError):
    pass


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


class NativeChatBackend(Protocol):
    """Conversation inference only; does not imply legacy tokenizer/training support."""

    def chat(self, prompt: str, history: list[tuple[str, str]], *,
             max_new_tokens: int, temperature: float, top_k: int,
             repetition_penalty: float, min_new_tokens: int) -> dict[str, Any]:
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
    model_ref: str = DEFAULT_MODEL_REF

    @classmethod
    def from_entry(
        cls,
        entry: dict[str, Any],
        *,
        device: str = "cpu",
        model_ref: str | None = None,
    ) -> "LegacyBrainBackend":
        model, payload, tokenizer = load_entry(entry, device=device)
        resolved_ref = normalize_model_ref(model_ref) or _model_ref_from_entry(entry)
        return cls(
            model=model,
            tokenizer=tokenizer,
            entry=dict(entry),
            payload=payload,
            device=device,
            model_ref=resolved_ref,
        )

    @classmethod
    def from_model_ref(cls, model_ref: str | None = None, *, device: str = "cpu") -> "LegacyBrainBackend":
        resolved_ref = resolve_model_ref(model_ref)
        entry = _legacy_entry_for_model_ref(resolved_ref)
        return cls.from_entry(entry, device=device, model_ref=resolved_ref)

    @classmethod
    def active(cls, *, device: str = "cpu") -> "LegacyBrainBackend":
        return cls.from_model_ref(LEGACY_ACTIVE_MODEL_REF, device=device)

    @classmethod
    def lab(cls, *, device: str = "cpu") -> "LegacyBrainBackend":
        return cls.from_model_ref(LEGACY_LAB_MODEL_REF, device=device)

    @classmethod
    def candidate(cls, *, device: str = "cpu") -> "LegacyBrainBackend":
        return cls.from_model_ref(LEGACY_CANDIDATE_MODEL_REF, device=device)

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
            "backend_id": LEGACY_BACKEND_ID,
            "backend_name": "legacy17m",
            "backend_type": "legacy",
            "model_ref": self.model_ref,
            "model_name": type(self.model).__name__,
            "model_version": entry.get("version"),
            "model_status": entry.get("status"),
            "model_path": entry.get("path"),
            "parameter_count": _parameter_count(self.model),
            "context_limit": self.context_limit,
            "tokenizer_identifier": type(self.tokenizer).__name__,
            "tokenizer_vocab": tokenizer_vocab,
            "supports_generation": True,
            "supports_training": True,
            "capabilities": {
                "generation": True,
                "training": True,
            },
            "checkpoint_format": payload.get("format"),
            "device": self.device or _model_device(self.model),
        }


def backend_definitions() -> dict[str, BrainBackendDefinition]:
    return {
        LEGACY_BACKEND_ID: BrainBackendDefinition(
            backend_id=LEGACY_BACKEND_ID,
            backend_name="Legacy Butterfly 17M",
            available=True,
        ),
        VNEXT_BACKEND_ID: BrainBackendDefinition(
            backend_id=VNEXT_BACKEND_ID,
            backend_name="Butterfly Brain vNext",
            available=False,
            reason="not installed",
        ),
    }


def installed_backend_ids() -> tuple[str, ...]:
    return tuple(
        backend_id
        for backend_id, definition in backend_definitions().items()
        if definition.available
    )


def known_backend_ids() -> tuple[str, ...]:
    return tuple(backend_definitions().keys())


def normalize_backend_id(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized or None


def normalize_model_ref(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized or None


def resolve_backend_id(
    explicit: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    default: str = DEFAULT_BACKEND_ID,
) -> str:
    explicit_id = normalize_backend_id(explicit)
    if explicit_id:
        return explicit_id
    config = config or {}
    for key in ("brain_backend", "brain"):
        configured = normalize_backend_id(config.get(key))
        if configured:
            return configured
    return default


def resolve_model_ref(
    explicit: str | None = None,
    *,
    config: dict[str, Any] | None = None,
    default: str = DEFAULT_MODEL_REF,
) -> str:
    explicit_ref = normalize_model_ref(explicit)
    if explicit_ref:
        return explicit_ref
    config = config or {}
    for key in ("brain_model", "brain_model_ref", "model_ref"):
        configured = normalize_model_ref(config.get(key))
        if configured:
            return configured
    return default


def resolve_brain_selection(
    backend_id: str | None = None,
    model_ref: str | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> BrainSelection:
    return BrainSelection(
        backend_id=resolve_backend_id(backend_id, config=config),
        model_ref=resolve_model_ref(model_ref, config=config),
    )


def load_brain_backend(
    backend_id: str | None = None,
    *,
    model_ref: str | None = None,
    device: str = "cpu",
    entry: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> BrainBackend:
    selection = resolve_brain_selection(backend_id, model_ref, config=config)
    definitions = backend_definitions()
    definition = definitions.get(selection.backend_id)
    if definition is None:
        raise UnknownBrainBackend(_backend_error_message(selection.backend_id))
    if not definition.available:
        raise BrainBackendUnavailable(_backend_error_message(selection.backend_id))
    if selection.backend_id == LEGACY_BACKEND_ID:
        if entry is not None:
            return LegacyBrainBackend.from_entry(entry, device=device, model_ref=model_ref)
        return LegacyBrainBackend.from_model_ref(selection.model_ref, device=device)
    raise UnknownBrainBackend(_backend_error_message(selection.backend_id))


def brain_backend_info(
    backend_id: str | None = None,
    *,
    model_ref: str | None = None,
    device: str = "cpu",
    entry: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selection = resolve_brain_selection(backend_id, model_ref, config=config)
    definitions = backend_definitions()
    definition = definitions.get(selection.backend_id)
    if definition is None:
        raise UnknownBrainBackend(_backend_error_message(selection.backend_id))
    if not definition.available:
        raise BrainBackendUnavailable(_backend_error_message(selection.backend_id))
    backend = load_brain_backend(
        selection.backend_id,
        model_ref=selection.model_ref,
        device=device,
        entry=entry,
        config=config,
    )
    metadata = backend.model_metadata()
    metadata["available_backends"] = [item.to_dict() for item in definitions.values()]
    metadata["available_model_refs"] = list(_legacy_model_refs()) if selection.backend_id == LEGACY_BACKEND_ID else []
    metadata["selection_precedence"] = ["cli", "config", "default"]
    return metadata


def _legacy_model_refs() -> tuple[str, ...]:
    return (LEGACY_ACTIVE_MODEL_REF, LEGACY_LAB_MODEL_REF, LEGACY_CANDIDATE_MODEL_REF)


def _legacy_entry_for_model_ref(model_ref: str) -> dict[str, Any]:
    ref = normalize_model_ref(model_ref) or DEFAULT_MODEL_REF
    getters = {
        LEGACY_ACTIVE_MODEL_REF: get_active_entry,
        LEGACY_LAB_MODEL_REF: get_lab_entry,
        LEGACY_CANDIDATE_MODEL_REF: get_candidate_entry,
    }
    getter = getters.get(ref)
    if getter is None:
        raise InvalidBrainModelRef(_model_ref_error_message(ref))
    entry = getter()
    if not entry:
        raise BrainModelRefUnavailable(_model_ref_error_message(ref, unavailable=True))
    return entry


def _model_ref_from_entry(entry: dict[str, Any]) -> str:
    status = normalize_model_ref(entry.get("status"))
    if status in _legacy_model_refs():
        return status
    return normalize_model_ref(entry.get("version")) or DEFAULT_MODEL_REF


def _model_ref_error_message(requested: str, *, unavailable: bool = False) -> str:
    known = ", ".join(_legacy_model_refs())
    if unavailable:
        return f"Requested legacy brain model_ref {requested!r} is not available. Known model refs: {known}."
    return f"Unknown legacy brain model_ref {requested!r}. Known model refs: {known}."


def _backend_error_message(requested: str) -> str:
    installed = ", ".join(installed_backend_ids()) or "none"
    known = ", ".join(known_backend_ids()) or "none"
    return (
        f"Requested brain backend {requested!r} is not available. "
        f"Installed backends: {installed}. Known backends: {known}."
    )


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


def load_legacy_backend(entry: dict[str, Any], *, device: str = "cpu", model_ref: str | None = None) -> LegacyBrainBackend:
    return LegacyBrainBackend.from_entry(entry, device=device, model_ref=model_ref)


def load_active_backend(*, device: str = "cpu") -> LegacyBrainBackend:
    return LegacyBrainBackend.active(device=device)

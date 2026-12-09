import json
import pytest
import torch

from butterfly.brain_backend import (
    DEFAULT_BACKEND_ID,
    DEFAULT_MODEL_REF,
    LEGACY_ACTIVE_MODEL_REF,
    LEGACY_BACKEND_ID,
    LEGACY_CANDIDATE_MODEL_REF,
    LEGACY_LAB_MODEL_REF,
    VNEXT_BACKEND_ID,
    BrainBackendUnavailable,
    BrainModelRefUnavailable,
    InvalidBrainModelRef,
    LegacyBrainBackend,
    UnknownBrainBackend,
    brain_backend_info,
    installed_backend_ids,
    known_backend_ids,
    load_active_backend,
    load_brain_backend,
    load_legacy_backend,
    resolve_backend_id,
    resolve_brain_selection,
    resolve_model_ref,
)
from butterfly.config import ModelConfig
from butterfly.generation import generate as legacy_generate
from butterfly.model import ButterflyTransformer
from butterfly.runtime import ButterflyRuntime
from butterfly.tokenizer import ByteTokenizer


class _FakeCfg:
    max_seq_len = 123
    vocab_size = 17


class _FakeModel:
    cfg = _FakeCfg()

    def __init__(self):
        self.param = torch.nn.Parameter(torch.zeros(1))

    def parameter_count(self):
        return 42

    def parameters(self):
        return iter([self.param])


class _FakeTokenizer:
    vocab_size = 99
    BOS = 0
    EOS = 1
    PAD = 2

    def encode(self, text, add_bos=False, add_eos=False):
        tokens = [3, 4, 5]
        if add_bos:
            tokens.insert(0, self.BOS)
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, ids):
        return "decoded"


class _FakeBackend:
    context_limit = 77

    def __init__(self, model_ref="lab"):
        self.model_ref = model_ref
        self.prompt = None
        self.kwargs = None

    def generate(self, prompt, **kwargs):
        self.prompt = prompt
        self.kwargs = kwargs
        return prompt + " backend answer\n<END>"

    def count_tokens(self, text, *, add_bos=False, add_eos=False):
        return len(text.split()) + int(add_bos) + int(add_eos)

    def model_metadata(self):
        return {
            "backend_id": LEGACY_BACKEND_ID,
            "backend_name": "fake",
            "model_ref": self.model_ref,
            "model_name": "FakeBackend",
            "model_version": "0.fake",
            "model_status": self.model_ref,
            "model_path": f"brain-{self.model_ref}.safetensors",
            "supports_training": False,
            "context_limit": self.context_limit,
        }


def _tiny_legacy_pair():
    cfg = ModelConfig(
        vocab_size=ByteTokenizer.vocab_size,
        max_seq_len=48,
        d_model=16,
        n_layers=1,
        n_heads=4,
        d_ff=32,
        dropout=0.0,
    )
    torch.manual_seed(7)
    model = ButterflyTransformer(cfg)
    return model, ByteTokenizer()


def test_legacy_backend_exposes_metadata_and_token_count():
    backend = LegacyBrainBackend(
        model=_FakeModel(),
        tokenizer=_FakeTokenizer(),
        entry={"version": "0.test", "status": "lab", "path": "brain-test.safetensors"},
        payload={"format": "butterfly-stable-v1"},
        device="cpu",
        model_ref=LEGACY_LAB_MODEL_REF,
    )

    assert backend.context_limit == 123
    assert backend.count_tokens("hello", add_bos=True, add_eos=True) == 5

    metadata = backend.model_metadata()
    assert metadata["backend_id"] == LEGACY_BACKEND_ID
    assert metadata["backend_name"] == "legacy17m"
    assert metadata["backend_type"] == "legacy"
    assert metadata["model_ref"] == LEGACY_LAB_MODEL_REF
    assert metadata["model_name"] == "_FakeModel"
    assert metadata["model_version"] == "0.test"
    assert metadata["model_status"] == "lab"
    assert metadata["model_path"] == "brain-test.safetensors"
    assert metadata["parameter_count"] == 42
    assert metadata["context_limit"] == 123
    assert metadata["tokenizer_identifier"] == "_FakeTokenizer"
    assert metadata["tokenizer_vocab"] == 99
    assert metadata["supports_training"] is True
    assert metadata["checkpoint_format"] == "butterfly-stable-v1"


def test_legacy_backend_generation_matches_legacy_generate_path():
    model, tokenizer = _tiny_legacy_pair()
    backend = LegacyBrainBackend(model=model, tokenizer=tokenizer, entry={"version": "tiny"}, payload={})
    prompt = "User: hola\nButterfly:"
    kwargs = {
        "max_new_tokens": 6,
        "temperature": 0.4,
        "top_k": 1,
        "repetition_penalty": 1.0,
        "min_new_tokens": 1,
    }

    torch.manual_seed(123)
    old_output = legacy_generate(model, prompt, tokenizer, **kwargs)
    torch.manual_seed(123)
    backend_output = backend.generate(prompt, **kwargs)

    assert backend_output == old_output


def test_backend_load_helpers_wrap_legacy_checkpoint(monkeypatch):
    entry = {"version": "0.test", "status": "lab", "path": "brain-test.safetensors"}

    def fake_load_entry(received_entry, device="cpu"):
        assert received_entry == entry
        assert device == "cpu"
        return _FakeModel(), {"format": "fake"}, _FakeTokenizer()

    monkeypatch.setattr("butterfly.brain_backend.load_entry", fake_load_entry)
    monkeypatch.setattr("butterfly.brain_backend.get_active_entry", lambda: entry)

    backend = load_legacy_backend(entry, device="cpu")
    active = load_active_backend(device="cpu")

    assert backend.model_metadata()["model_version"] == "0.test"
    assert backend.model_metadata()["model_ref"] == LEGACY_LAB_MODEL_REF
    assert active.model_metadata()["model_version"] == "0.test"
    assert active.model_metadata()["model_ref"] == LEGACY_ACTIVE_MODEL_REF
    assert active.model_metadata()["checkpoint_format"] == "fake"


def test_runtime_neural_response_uses_brain_backend():
    backend = _FakeBackend()
    runtime = ButterflyRuntime(brain_backend=backend)

    response = runtime.neural_respond(
        "y para que sirve?",
        history=[("Estoy viendo Redis.", "Redis guarda datos en memoria.")],
        max_new_tokens=5,
        temperature=0.2,
        top_k=1,
        repetition_penalty=1.0,
        min_new_tokens=1,
    )

    assert response.answer == "backend answer"
    assert response.route == "neural"
    assert response.metadata["capability"] == "neural"
    assert "Estoy viendo Redis." in backend.prompt
    assert backend.prompt.endswith("User: y para que sirve?\nButterfly:")
    assert backend.kwargs["max_new_tokens"] == 5
    assert backend.kwargs["temperature"] == 0.2


def test_runtime_preserves_model_tokenizer_constructor_compatibility():
    model, tokenizer = _tiny_legacy_pair()
    runtime = ButterflyRuntime(model, tokenizer)

    assert isinstance(runtime.brain, LegacyBrainBackend)
    assert runtime.model is model
    assert runtime.tokenizer is tokenizer


def test_backend_registry_tracks_installed_and_reserved_ids():
    assert DEFAULT_BACKEND_ID == LEGACY_BACKEND_ID
    assert DEFAULT_MODEL_REF == LEGACY_ACTIVE_MODEL_REF
    assert installed_backend_ids() == (LEGACY_BACKEND_ID,)
    assert LEGACY_BACKEND_ID in known_backend_ids()
    assert VNEXT_BACKEND_ID in known_backend_ids()


def test_backend_and_model_selection_precedence():
    assert resolve_backend_id() == LEGACY_BACKEND_ID
    assert resolve_backend_id(config={"brain_backend": VNEXT_BACKEND_ID}) == VNEXT_BACKEND_ID
    assert resolve_backend_id(config={"brain": VNEXT_BACKEND_ID}) == VNEXT_BACKEND_ID
    assert resolve_backend_id(LEGACY_BACKEND_ID, config={"brain_backend": VNEXT_BACKEND_ID}) == LEGACY_BACKEND_ID
    assert resolve_backend_id("  LEGACY17M  ") == LEGACY_BACKEND_ID

    assert resolve_model_ref() == LEGACY_ACTIVE_MODEL_REF
    assert resolve_model_ref(config={"brain_model": LEGACY_LAB_MODEL_REF}) == LEGACY_LAB_MODEL_REF
    assert resolve_model_ref(config={"brain_model_ref": LEGACY_LAB_MODEL_REF}) == LEGACY_LAB_MODEL_REF
    assert resolve_model_ref(config={"model_ref": LEGACY_LAB_MODEL_REF}) == LEGACY_LAB_MODEL_REF
    assert resolve_model_ref(LEGACY_ACTIVE_MODEL_REF, config={"brain_model": LEGACY_LAB_MODEL_REF}) == LEGACY_ACTIVE_MODEL_REF
    assert resolve_model_ref("  LAB  ") == LEGACY_LAB_MODEL_REF

    selection = resolve_brain_selection(config={"brain_backend": VNEXT_BACKEND_ID, "brain_model": LEGACY_LAB_MODEL_REF})
    assert selection.backend_id == VNEXT_BACKEND_ID
    assert selection.model_ref == LEGACY_LAB_MODEL_REF


def test_load_brain_backend_defaults_to_legacy_active_and_accepts_explicit_refs(monkeypatch):
    active_entry = {"version": "0.active", "status": "active", "path": "brain-active.safetensors"}
    lab_entry = {"version": "0.lab", "status": "lab", "path": "brain-lab.safetensors"}
    loaded = []

    def fake_load_entry(received_entry, device="cpu"):
        loaded.append(received_entry)
        assert device == "cpu"
        return _FakeModel(), {"format": "fake"}, _FakeTokenizer()

    monkeypatch.setattr("butterfly.brain_backend.get_active_entry", lambda: active_entry)
    monkeypatch.setattr("butterfly.brain_backend.get_lab_entry", lambda: lab_entry)
    monkeypatch.setattr("butterfly.brain_backend.load_entry", fake_load_entry)

    default_backend = load_brain_backend(device="cpu")
    explicit_active = load_brain_backend(LEGACY_BACKEND_ID, model_ref=LEGACY_ACTIVE_MODEL_REF, device="cpu")
    explicit_lab = load_brain_backend(LEGACY_BACKEND_ID, model_ref=LEGACY_LAB_MODEL_REF, device="cpu")

    assert default_backend.model_metadata()["backend_id"] == LEGACY_BACKEND_ID
    assert default_backend.model_metadata()["model_ref"] == LEGACY_ACTIVE_MODEL_REF
    assert default_backend.model_metadata()["model_version"] == "0.active"
    assert explicit_active.model_metadata()["model_version"] == "0.active"
    assert explicit_lab.model_metadata()["model_ref"] == LEGACY_LAB_MODEL_REF
    assert explicit_lab.model_metadata()["model_version"] == "0.lab"
    assert loaded == [active_entry, active_entry, lab_entry]


def test_model_ref_errors_fail_without_silent_fallback(monkeypatch):
    active_entry = {"version": "0.active", "status": "active", "path": "brain-active.safetensors"}
    monkeypatch.setattr("butterfly.brain_backend.get_active_entry", lambda: active_entry)
    monkeypatch.setattr("butterfly.brain_backend.get_candidate_entry", lambda: None)
    monkeypatch.setattr("butterfly.brain_backend.load_entry", lambda received_entry, device="cpu": (_FakeModel(), {"format": "fake"}, _FakeTokenizer()))

    with pytest.raises(InvalidBrainModelRef) as invalid:
        load_brain_backend(LEGACY_BACKEND_ID, model_ref="banana")
    assert "Unknown legacy brain model_ref 'banana'" in str(invalid.value)

    with pytest.raises(BrainModelRefUnavailable) as missing:
        load_brain_backend(LEGACY_BACKEND_ID, model_ref=LEGACY_CANDIDATE_MODEL_REF)
    assert "Requested legacy brain model_ref 'candidate' is not available" in str(missing.value)

    active = load_brain_backend(LEGACY_BACKEND_ID, model_ref=LEGACY_ACTIVE_MODEL_REF)
    assert active.model_metadata()["model_version"] == "0.active"


def test_unavailable_and_unknown_backends_fail_without_silent_fallback():
    with pytest.raises(BrainBackendUnavailable) as unavailable:
        load_brain_backend(VNEXT_BACKEND_ID)
    assert "Requested brain backend 'vnext' is not available" in str(unavailable.value)
    assert "Installed backends: legacy17m" in str(unavailable.value)

    with pytest.raises(UnknownBrainBackend) as unknown:
        load_brain_backend("mystery")
    assert "Requested brain backend 'mystery' is not available" in str(unknown.value)
    assert "Known backends: legacy17m, vnext" in str(unknown.value)


def test_brain_backend_info_uses_single_metadata_shape(monkeypatch):
    lab_entry = {"version": "0.lab", "status": "lab", "path": "brain-lab.safetensors"}
    monkeypatch.setattr("butterfly.brain_backend.get_lab_entry", lambda: lab_entry)
    monkeypatch.setattr("butterfly.brain_backend.load_entry", lambda received_entry, device="cpu": (_FakeModel(), {"format": "fake"}, _FakeTokenizer()))

    info = brain_backend_info(LEGACY_BACKEND_ID, model_ref=LEGACY_LAB_MODEL_REF, device="cpu")

    assert info["backend_id"] == LEGACY_BACKEND_ID
    assert info["model_ref"] == LEGACY_LAB_MODEL_REF
    assert info["model_version"] == "0.lab"
    assert info["model_status"] == "lab"
    assert info["model_path"] == "brain-lab.safetensors"
    assert info["supports_generation"] is True
    assert info["supports_training"] is True
    assert info["capabilities"] == {"generation": True, "training": True}
    assert info["available_model_refs"] == [LEGACY_ACTIVE_MODEL_REF, LEGACY_LAB_MODEL_REF, LEGACY_CANDIDATE_MODEL_REF]
    assert info["selection_precedence"] == ["cli", "config", "default"]
    assert [row["backend_id"] for row in info["available_backends"]] == [LEGACY_BACKEND_ID, VNEXT_BACKEND_ID]


def test_cli_parser_accepts_brain_selection():
    from butterfly.cli import build_parser

    chat = build_parser().parse_args(["chat", "--brain", LEGACY_BACKEND_ID, "--brain-model", LEGACY_LAB_MODEL_REF])
    benchmark = build_parser().parse_args(["brain-dialogue-benchmark", "--brain", LEGACY_BACKEND_ID, "--brain-model", LEGACY_LAB_MODEL_REF])
    info = build_parser().parse_args(["brain-info", "--brain", LEGACY_BACKEND_ID, "--brain-model", LEGACY_LAB_MODEL_REF])

    assert chat.brain == LEGACY_BACKEND_ID
    assert chat.brain_model == LEGACY_LAB_MODEL_REF
    assert benchmark.brain == LEGACY_BACKEND_ID
    assert benchmark.brain_model == LEGACY_LAB_MODEL_REF
    assert info.brain == LEGACY_BACKEND_ID
    assert info.brain_model == LEGACY_LAB_MODEL_REF


def test_brain_dialogue_default_generator_preserves_seed_default_when_model_ref_omitted(monkeypatch):
    from butterfly.brain_dialogue_benchmark import _default_generator

    entry = {"version": "0.lab", "status": "lab", "path": "brain-lab.safetensors"}
    captured = {}

    def fake_load_backend(backend_id=None, *, model_ref=None, device="cpu", entry=None, config=None):
        captured["backend_id"] = backend_id
        captured["model_ref"] = model_ref
        captured["entry"] = entry
        return _FakeBackend(model_ref=model_ref or entry["status"])

    monkeypatch.setattr("butterfly.registry.get_seed_entry", lambda: entry)
    monkeypatch.setattr("butterfly.brain_backend.load_brain_backend", fake_load_backend)

    generator, info = _default_generator(max_new_tokens=4, brain_backend_id=LEGACY_BACKEND_ID)

    assert generator("hola", []) == "backend answer"
    assert captured["backend_id"] == LEGACY_BACKEND_ID
    assert captured["model_ref"] is None
    assert captured["entry"] == entry
    assert info["model_ref"] == LEGACY_LAB_MODEL_REF
    assert info["model_version"] == "0.fake"

def test_brain_dialogue_default_generator_uses_selected_backend_and_model_ref(monkeypatch):
    from butterfly.brain_dialogue_benchmark import _default_generator

    captured = {}

    def fake_load_backend(backend_id=None, *, model_ref=None, device="cpu", entry=None, config=None):
        captured["backend_id"] = backend_id
        captured["model_ref"] = model_ref
        captured["device"] = device
        captured["entry"] = entry
        captured["config"] = config
        return _FakeBackend(model_ref=model_ref)

    monkeypatch.setattr("butterfly.brain_backend.load_brain_backend", fake_load_backend)

    generator, info = _default_generator(max_new_tokens=4, brain_backend_id=LEGACY_BACKEND_ID, brain_model_ref=LEGACY_LAB_MODEL_REF)

    assert generator("hola", []) == "backend answer"
    assert captured["backend_id"] == LEGACY_BACKEND_ID
    assert captured["model_ref"] == LEGACY_LAB_MODEL_REF
    assert captured["entry"] is None
    assert info["backend_id"] == LEGACY_BACKEND_ID
    assert info["brain_backend"] == "fake"
    assert info["model_ref"] == LEGACY_LAB_MODEL_REF
    assert info["model_version"] == "0.fake"


def test_brain_dialogue_report_preserves_weight_identity():
    from butterfly.brain_dialogue_benchmark import run_brain_dialogue_benchmark

    report = run_brain_dialogue_benchmark(
        generator=lambda _current, _history: "",
        model_info={
            "backend_id": LEGACY_BACKEND_ID,
            "backend_name": "legacy17m",
            "model_ref": LEGACY_LAB_MODEL_REF,
            "model_version": "0.lab",
            "model_status": "lab",
            "model_path": "brain-lab.safetensors",
            "device": "cpu",
        },
        include_system_assisted=False,
        save=False,
    )

    baseline = report["brain_dialogue_baseline"]
    assert baseline["backend_id"] == LEGACY_BACKEND_ID
    assert baseline["backend_name"] == "legacy17m"
    assert baseline["brain_backend"] == "legacy17m"
    assert baseline["model_ref"] == LEGACY_LAB_MODEL_REF
    assert baseline["model_version"] == "0.lab"
    assert baseline["model_status"] == "lab"
    assert baseline["model_path"] == "brain-lab.safetensors"


def test_cli_backend_error_is_clean(capsys):
    from argparse import Namespace
    from butterfly.cli import command_brain_info

    with pytest.raises(SystemExit) as exc:
        command_brain_info(Namespace(brain=VNEXT_BACKEND_ID, brain_model=None))

    assert exc.value.code == 2
    assert "Requested brain backend 'vnext' is not available" in capsys.readouterr().err


def test_real_lab_backend_info_is_read_only_when_available():
    from butterfly.config import REGISTRY_PATH
    from butterfly.registry import get_lab_entry

    if not get_lab_entry():
        pytest.skip("No LAB model registered in this workspace.")

    before = REGISTRY_PATH.read_bytes()
    info = brain_backend_info(LEGACY_BACKEND_ID, model_ref=LEGACY_LAB_MODEL_REF, device="cpu")
    after = REGISTRY_PATH.read_bytes()

    assert before == after
    assert info["model_ref"] == LEGACY_LAB_MODEL_REF
    assert info["model_status"] == "lab"

from pathlib import Path

from butterfly.dialogue import DialogueContext, DialogueIntent, understand_dialogue, update_dialogue_context
from butterfly.dialogue_benchmark import run_dialogue_benchmark
from butterfly.dialogue_stress import build_dialogue_stress_dataset, run_dialogue_stress
from butterfly.dialogue_dataset import assert_no_dialogue_overlap, family_counts
from butterfly.runtime import ButterflyRuntime, RuntimeResponse


class _NeuralRuntime(ButterflyRuntime):
    def __init__(self, *, workspace_root: Path):
        super().__init__(None, None, workspace_root=workspace_root)

    def neural_respond(self, prompt, history=None, **kwargs):
        return RuntimeResponse("ok", "neural", False, {"capability": "neural"})


def test_dialogue_dataset_is_split_by_dialogue_and_covers_required_families():
    assert_no_dialogue_overlap()
    required = {
        "topic_continuity",
        "follow_up",
        "reference_resolution",
        "correction",
        "clarification",
        "style_adaptation",
        "difficulty_adaptation",
        "intent_paraphrase",
        "context_dependent_instruction",
        "conversational_repair",
    }

    assert required <= set(family_counts("train"))
    assert required <= set(family_counts("heldout"))


def test_dialogue_benchmark_improves_over_context_naive_baseline():
    report = run_dialogue_benchmark()

    assert report["baseline_score"] == report["baseline"]["metrics"]["overall_dialogue_score"]
    assert report["after_score"] == report["after"]["metrics"]["overall_dialogue_score"]
    assert report["after_score"] > report["baseline_score"]
    assert report["after_score"] >= 0.95
    assert report["after"]["metrics"]["unsupported_context_invention_rate"] == 0
    assert report["after"]["metrics"]["context_drop_rate"] == 0
    assert report["after"]["errors"] == []
    assert report["after"]["source_counts"]["learned"] > report["after"]["source_counts"].get("fallback", 0)


def test_dialogue_understanding_tracks_topic_style_and_difficulty():
    context = DialogueContext()
    first = understand_dialogue("quiero aprender arrays en Java", context)
    update_dialogue_context(context, first, "quiero aprender arrays en Java")

    simpler = understand_dialogue("decimelo como para alguien que recien arranca", context)
    harder = understand_dialogue("subile un toque la dificultad", context)

    assert simpler.intent == DialogueIntent.CHANGE_STYLE
    assert simpler.target == "arrays en Java"
    assert "simpler" in simpler.modifiers
    assert harder.intent == DialogueIntent.CHANGE_DIFFICULTY
    assert harder.target == "arrays en Java"
    assert "harder" in harder.modifiers


def test_dialogue_understanding_resolves_file_references_and_repairs():
    context = DialogueContext()
    files = understand_dialogue("hay notas1.txt y notas2.txt", context)
    update_dialogue_context(context, files, "hay notas1.txt y notas2.txt")

    other = understand_dialogue("el otro tambien leelo", context)
    revised = understand_dialogue("bah, ese dejalo", context)

    assert other.intent == DialogueIntent.FOLLOW_UP
    assert other.target == "notas2.txt"
    assert other.references == ["notas2.txt"]
    assert revised.intent == DialogueIntent.MODIFY_PREVIOUS
    assert revised.target == "previous_item"
    assert "exclude" in revised.modifiers


def test_dialogue_understanding_does_not_invent_context_without_context():
    act = understand_dialogue("y eso?", DialogueContext())

    assert act.intent == DialogueIntent.CLARIFY
    assert act.target == "ambiguous"
    assert act.references == []


def test_runtime_exposes_ephemeral_dialogue_metadata_without_persisting(tmp_path, monkeypatch):
    import butterfly.runtime as runtime_module

    class _Route:
        route = "NEURAL"
        reason_code = "test_neural_route"

        def to_dict(self):
            return {"route": self.route, "reason_code": self.reason_code}

    monkeypatch.setattr(runtime_module, "determine_tool_route", lambda *args, **kwargs: _Route())
    runtime = _NeuralRuntime(workspace_root=tmp_path)

    first = runtime.respond("quiero aprender variables")
    second = runtime.respond("mas cortito y sin vueltas")

    assert first.route == "neural"
    assert second.route == "neural"
    assert second.metadata["dialogue_act"]["intent"] == "CHANGE_STYLE"
    assert second.metadata["dialogue_act"]["target"] == "variables"
    assert "shorter" in second.metadata["dialogue_act"]["modifiers"]
    assert second.metadata["dialogue_context"]["current_topic"] == "variables"

def test_dialogue_stress_is_large_separate_and_reports_generalization_metrics():
    dialogues = build_dialogue_stress_dataset()
    report = run_dialogue_stress()

    assert 100 <= len(dialogues) <= 150
    assert 250 <= report["turns"] <= 400
    assert report["dialogues"] == len(dialogues)
    assert report["overall_dialogue_score"] >= 0.85
    assert report["metrics"]["ambiguous_reference_abstention_rate"] >= 0.75
    assert report["metrics"]["unsupported_context_invention_rate"] == 0
    assert report["metrics"]["context_drop_rate"] <= 0.10
    assert report["learned_decisions"] > 0
    assert report["fallback_decisions"] > 0
    assert report["deterministic_decisions"] == 0
    assert len(report["representative_conversations"]) == 20
    assert report["ambiguous_ask_cases"]

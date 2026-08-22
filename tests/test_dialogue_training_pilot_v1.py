from butterfly.alignment_data import AssistantOnlyDialogueDataset
from butterfly.brain_dialogue_benchmark import (
    _direct_prompt,
    build_brain_dialogue_cases,
    score_brain_dialogue_answer,
)
from butterfly.corpus.skills import BUILDERS
from butterfly.dialogue_curriculum import (
    DIALOGUE_CURRICULUM_NODES,
    build_dialogue_training_examples,
    dialogue_corpus_rows,
    dialogue_overlap_audit,
    dialogue_training_rows,
    render_dialogue_model_prompt,
)
from butterfly.tokenizer import ButterflySubwordTokenizerV3


def test_dialogue_pilot_generates_verified_material_for_every_skill():
    examples = build_dialogue_training_examples(examples_per_skill=24)
    counts = {node: 0 for node in DIALOGUE_CURRICULUM_NODES}
    for example in examples:
        counts[example.curriculum_node] += 1
        assert example.provenance["verification"] == "deterministic_template_checked"
        assert example.expected_assistant_response
        assert example.current_user_turn

    assert set(counts) == set(DIALOGUE_CURRICULUM_NODES)
    assert all(20 <= value <= 40 for value in counts.values())
    assert len({example.example_id for example in examples}) == len(examples)


def test_dialogue_pilot_corpus_builder_uses_disjoint_train_valid_families():
    assert "dialogue_curriculum" in BUILDERS
    train, valid = dialogue_corpus_rows(examples_per_skill=24, valid_every=5)

    assert len(train) >= 160
    assert len(valid) >= 40
    assert {row["family"] for row in train}.isdisjoint({row["family"] for row in valid})
    assert all(row["source"] == "dialogue_curriculum" for row in train + valid)
    assert all(row["provenance"]["representation"] == "multi_turn_history_current_turn_expected_response" for row in train + valid)


def test_dialogue_prompt_shape_is_shared_between_training_and_brain_eval():
    example = build_dialogue_training_examples(examples_per_skill=1)[0]
    history_pairs = [(turn["user"], turn["assistant"]) for turn in example.conversation_history]

    training_prompt = render_dialogue_model_prompt(example.conversation_history, example.current_user_turn)
    eval_prompt = _direct_prompt(history_pairs, example.current_user_turn)

    assert eval_prompt == f"User: {training_prompt}\nButterfly:"
    assert "Historial de conversacion" in training_prompt
    assert example.conversation_history[0]["user"] in training_prompt
    assert example.current_user_turn in training_prompt


def test_dialogue_formatter_reaches_tokenizer_with_history_current_and_target():
    row = dialogue_training_rows(examples_per_skill=1)[0]
    tokenizer = ButterflySubwordTokenizerV3([])
    dataset = AssistantOnlyDialogueDataset([row], tokenizer, seq_len=1024)
    x_ids, labels = dataset[0]

    rendered_input = tokenizer.decode([int(token) for token in x_ids if int(token) != tokenizer.PAD])
    target_text = tokenizer.decode([int(token) for token in labels if int(token) != -100])

    assert "Historial de conversacion" in rendered_input
    assert "Turno actual del usuario" in rendered_input
    assert row["assistant"] in target_text
    assert dataset.answer_tokens > 0
    assert dataset.truncated == 0


def test_brain_dialogue_evaluator_controlled_outputs_cover_failure_modes():
    cases = {case.case_id: case for case in build_brain_dialogue_cases()}
    follow = cases["bd_follow_up_append"]
    clarify = cases["bd_clarify_that"]

    correct = score_brain_dialogue_answer(follow, "En una lista de Python podes usar append para agregar otro dato.")
    partial = score_brain_dialogue_answer(follow, "En Python podes seguir con ese caso.")
    context_drop = score_brain_dialogue_answer(follow, "Usa append para agregarlo.")
    wrong = score_brain_dialogue_answer(follow, "No se, cambiemos de tema.")
    invented = score_brain_dialogue_answer(clarify, "Lo hago con notas.txt ahora.")

    assert correct["ok"] is True
    assert partial["ok"] is False and partial["missing_required_groups"]
    assert context_drop["ok"] is False and context_drop["context_drop"] is True
    assert wrong["ok"] is False and wrong["missing_required_groups"]
    assert invented["ok"] is False and invented["unsupported_context_invention"] is True


def test_dialogue_pilot_overlap_audit_includes_brain_eval_surfaces():
    brain_surfaces = []
    for case in build_brain_dialogue_cases():
        brain_surfaces.append((f"brain_dialogue:{case.case_id}:current", case.current_user_turn))
        for index, turn in enumerate(case.history):
            brain_surfaces.append((f"brain_dialogue:{case.case_id}:history:{index}", turn[0]))

    audit = dialogue_overlap_audit(extra_reserved_surfaces=brain_surfaces)

    assert audit["passed"] is True
    assert audit["exact_overlaps"] == []
    assert audit["similar_overlaps"] == []

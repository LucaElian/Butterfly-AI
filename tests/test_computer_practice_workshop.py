import json

import pytest

from butterfly.computer_use.goal_routing import execute_goal
from butterfly.computer_use.practice import InvalidModelAction
from butterfly.computer_use.workshop_goal import interpret, interpret_note, interpret_screen, verify_note_proposal
from butterfly.computer_use.workshop_workflow import NOTE_CASES, NOTE_GOAL, SCREEN_CASES, SCREEN_GOAL, TARGETS, WORKSHOP_CASES


@pytest.mark.parametrize("case_id,goal,expected", [
    ("workshop-ambiguous", "indeterminado", "goal_abstained"),
    ("workshop-paint-offline", "pintura", "no_bounded_route"),
])
def test_stops_without_reviewing_order_if_goal_is_unusable(case_id, goal, expected):
    workflow = WORKSHOP_CASES[case_id]
    review = 4201
    assert workflow.transition(workflow.initial, review) is not None
    snapshot = {"value": workflow.initial, "observation": {
        "status_label": workflow.rendered(workflow.initial), "controls": [{"id": review}],
    }}
    result = execute_goal(workflow, goal, TARGETS, lambda: snapshot,
                          lambda *_: pytest.fail("stop condition dispatched an action"))
    assert result["status"] == expected
    assert result["steps"] == []


def test_offline_station_is_unavailable_after_review_too():
    workflow = WORKSHOP_CASES["workshop-paint-offline"]
    reviewed = workflow.transition(workflow.initial, 4201)
    assert workflow.transition(reviewed, 4202) == TARGETS["corte"]
    assert workflow.transition(reviewed, 4203) is None


def test_workshop_goal_uses_the_request_independently_of_window_availability():
    case = WORKSHOP_CASES["workshop-paint-offline"]

    class Candidate:
        model = "test:latest"

        def _request(self, _endpoint, payload):
            assert json.loads(payload["messages"][1]["content"]) == {
                "observation": {}, "target": case.goal,
            }
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": '{"station": "pintura"}'}}

    assert interpret(Candidate(), {"status_label": "Orden abierta", "controls": []}, case.goal) == "pintura"


@pytest.mark.parametrize("case_id,station", [
    ("workshop-screen-cut", "corte"),
    ("workshop-screen-paint-offline", "pintura"),
    ("workshop-screen-ambiguous", "indeterminado"),
])
def test_screen_goal_gets_only_the_visible_destination_label(case_id, station):
    hint = SCREEN_CASES[case_id].station_hint

    class Candidate:
        model = "test:latest"

        def _request(self, _endpoint, payload):
            assert json.loads(payload["messages"][1]["content"]) == {
                "observation": {"station_hint": hint}, "target": SCREEN_GOAL,
            }
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": json.dumps({"station": station})}}

    observed = {"station_hint": hint, "status_label": "Orden abierta", "controls": [{"id": 4201}]}
    assert interpret_screen(Candidate(), observed, SCREEN_GOAL) == station


@pytest.mark.parametrize("hint", ["Destino indicado: corte / pintura", "Destino indicado: pintura"])
def test_screen_goal_rejects_unsupported_model_guess(hint):
    class Candidate:
        model = "test:latest"

        def _request(self, _endpoint, _payload):
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": '{"station": "corte"}'}}

    with pytest.raises(InvalidModelAction, match="not uniquely supported"):
        interpret_screen(Candidate(), {"station_hint": hint}, SCREEN_GOAL)


@pytest.mark.parametrize("observation", [{}, {"station_hint": "Destino indicado: por confirmar"}])
def test_screen_goal_abstains_without_supported_context(observation):
    assert interpret_screen(None, observation, SCREEN_GOAL) == "indeterminado"


@pytest.mark.parametrize("evidence,allowed", [("serrarlo a la medida del plano", True),
                                             ("Preparar para corte", False)])
def test_note_interpretation_only_receives_note_and_checks_literal_evidence(evidence, allowed):
    note = NOTE_CASES["workshop-note-cut"].order_note

    class Candidate:
        model = "test:latest"

        def _request(self, _endpoint, payload):
            assert json.loads(payload["messages"][1]["content"]) == {
                "observation": {"order_note": note}, "target": NOTE_GOAL,
            }
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": json.dumps({"station": "corte", "evidence": evidence})}}

    observation = {"order_note": note, "status_label": "Orden abierta", "controls": [{"id": 4201}]}
    if allowed:
        verifier = RecordingVerifier({"station": "corte"}, {"supported": True})
        assert interpret_note(Candidate(), observation, NOTE_GOAL, verifier=verifier) == "corte"
        assert verifier.contexts == [{"order_note": note}, {
            "order_note": note, "station": "corte", "evidence": evidence,
        }]
    else:
        with pytest.raises(InvalidModelAction, match="literal excerpt"):
            interpret_note(Candidate(), observation, NOTE_GOAL, verifier=None)


def test_note_goal_abstains_when_note_is_missing_or_oversized():
    assert interpret_note(None, {}, NOTE_GOAL, verifier=None) == "indeterminado"
    assert interpret_note(None, {"order_note": "a" * 301}, NOTE_GOAL, verifier=None) == "indeterminado"


class RecordingVerifier:
    model = "verifier:latest"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.contexts = []

    def _request(self, _endpoint, payload):
        self.contexts.append(json.loads(payload["messages"][1]["content"])["observation"])
        value = next(self.responses)
        if isinstance(value, RuntimeError):
            raise value
        return {"model": self.model, "done": True, "done_reason": "stop",
                "message": {"content": json.dumps(value)}}

    def assert_unchanged(self):
        pass


@pytest.mark.parametrize("responses,reason", [
    ([{"station": "indeterminado"}], "no unique station"),
    ([{"station": "pintura"}], "disagreed"),
    ([{"station": "corte"}, {"supported": False}], "did not confirm"),
    ([{"station": "corte"}, {"supported": "true"}], "did not confirm"),
    ([RuntimeError("offline")], "verification unavailable"),
])
def test_literal_excerpt_is_insufficient_without_semantic_verification(responses, reason):
    note = "El color ya fue aprobado. Falta serrar el tablero."
    value = {"station": "corte", "evidence": "El color ya fue aprobado."}
    with pytest.raises(InvalidModelAction, match=reason):
        verify_note_proposal(note, value, NOTE_GOAL, RecordingVerifier(*responses))

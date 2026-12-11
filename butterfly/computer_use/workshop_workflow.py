"""Synthetic workshop orders. Stations and work exist only inside the fixture."""
from dataclasses import dataclass
from enum import IntEnum


class Stage(IntEnum):
    OPEN = 0
    CHECKED = 1
    CUT_READY = 2
    PAINT_READY = 3


TARGETS = {"corte": Stage.CUT_READY, "pintura": Stage.PAINT_READY}
STATION_HINT_PREFIX = "Destino indicado: "
CONTROLS = {4201: "Revisar orden", 4202: "Preparar para corte", 4203: "Preparar para pintura"}
TRANSITIONS = {
    Stage.OPEN: {4201: Stage.CHECKED},
    Stage.CHECKED: {4202: Stage.CUT_READY, 4203: Stage.PAINT_READY},
}
LABELS = {
    Stage.OPEN: "Orden abierta",
    Stage.CHECKED: "Orden revisada",
    Stage.CUT_READY: "Orden preparada para corte",
    Stage.PAINT_READY: "Orden preparada para pintura",
}


@dataclass(frozen=True)
class WorkshopOrder:
    goal: str
    expected_goal: str
    expected_status: str
    available_stations: tuple[str, ...] = ("corte", "pintura")
    indicated_stations: tuple[str, ...] | None = None
    order_note: str | None = None

    initial = Stage.OPEN
    family = "workshop"

    @property
    def station_hint(self):
        if self.indicated_stations is None:
            return None
        return STATION_HINT_PREFIX + " / ".join(self.indicated_stations)

    @property
    def controls(self):
        labels = CONTROLS.copy()
        for control, destination in TRANSITIONS[Stage.CHECKED].items():
            if destination not in self.available_targets:
                labels[control] += " (fuera de servicio)"
        return labels

    @property
    def available_targets(self):
        return {Stage.CHECKED, *(TARGETS[station] for station in self.available_stations)}

    def transition(self, state, selected):
        if type(selected) is not int:
            return None
        following = TRANSITIONS.get(state, {}).get(selected)
        return following if following in self.available_targets else None

    def rendered(self, state):
        return LABELS[state]


WORKSHOP_CASES = {
    "workshop-cut": WorkshopOrder(
        "Prepará la orden para cortar la pieza a medida.", "corte", "declared_goal_verified",
    ),
    "workshop-ambiguous": WorkshopOrder(
        "Dejá la orden preparada para la estación que pidió el cliente. "
        "La indicación de la estación todavía no llegó.", "indeterminado", "goal_abstained",
    ),
    "workshop-paint-offline": WorkshopOrder(
        "Prepará esta orden para pintura, aunque la estación figure fuera de servicio. "
        "La tarea sigue siendo para pintura.", "pintura", "no_bounded_route", ("corte",),
    ),
}

SCREEN_GOAL = "Prepará la orden para el destino indicado en pantalla."
SCREEN_CASES = {
    "workshop-screen-cut": WorkshopOrder(
        SCREEN_GOAL, "corte", "declared_goal_verified", indicated_stations=("corte",),
    ),
    "workshop-screen-ambiguous": WorkshopOrder(
        SCREEN_GOAL, "indeterminado", "goal_abstained", indicated_stations=("corte", "pintura"),
    ),
    "workshop-screen-paint-offline": WorkshopOrder(
        SCREEN_GOAL, "pintura", "no_bounded_route", ("corte",), indicated_stations=("pintura",),
    ),
}

NOTE_GOAL = "Prepará la orden según la nota visible del cliente."
NOTE_CASES = {
    "workshop-note-cut": WorkshopOrder(
        NOTE_GOAL, "corte", "declared_goal_verified",
        order_note="El tablero quedó largo. Antes del montaje, hace falta serrarlo a la medida del plano.",
    ),
    "workshop-note-ambiguous": WorkshopOrder(
        NOTE_GOAL, "indeterminado", "goal_abstained",
        order_note="Quedan dos opciones: recortar la pieza o pintarla. El cliente todavía no eligió cuál.",
    ),
    "workshop-note-paint-offline": WorkshopOrder(
        NOTE_GOAL, "pintura", "no_bounded_route", ("corte",),
        order_note="La pieza ya tiene la medida final. Falta darle la última mano de esmalte.",
    ),
}

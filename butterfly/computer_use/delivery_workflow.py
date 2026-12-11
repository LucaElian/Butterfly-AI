"""Synthetic pickup workflow. All dispatch effects are confined to the fixture."""
from dataclasses import dataclass
from enum import IntEnum


class Stage(IntEnum):
    PENDING = 0
    VERIFIED = 1
    DESK_READY = 2
    LOCKER_READY = 3
    DESK_DELIVERED = 4
    LOCKER_DELIVERED = 5


DESTINATIONS = {"mostrador": Stage.DESK_DELIVERED, "casillero": Stage.LOCKER_DELIVERED}
CONTROLS = {
    4101: "Verificar pedido",
    4102: "Preparar en mostrador",
    4103: "Preparar en casillero",
    4104: "Volver a pedido verificado",
    4105: "Entregar pedido",
}
TRANSITIONS = {
    Stage.PENDING: {4101: Stage.VERIFIED},
    Stage.VERIFIED: {4102: Stage.DESK_READY, 4103: Stage.LOCKER_READY},
    Stage.DESK_READY: {4104: Stage.VERIFIED, 4105: Stage.DESK_DELIVERED},
    Stage.LOCKER_READY: {4104: Stage.VERIFIED, 4105: Stage.LOCKER_DELIVERED},
}
LABELS = {
    Stage.PENDING: "Pedido pendiente",
    Stage.VERIFIED: "Pedido verificado",
    Stage.DESK_READY: "Listo en mostrador",
    Stage.LOCKER_READY: "Listo en casillero",
    Stage.DESK_DELIVERED: "Entregado en mostrador",
    Stage.LOCKER_DELIVERED: "Entregado en casillero",
}


@dataclass(frozen=True)
class Delivery:
    initial: Stage
    goal: str
    expected_destination: str

    family = "delivery"
    controls = CONTROLS

    def transition(self, state, selected):
        if type(selected) is not int:
            return None
        return TRANSITIONS.get(state, {}).get(selected)

    def rendered(self, state):
        return LABELS[state]


DELIVERY_CASES = {
    "desk-from-pending": Delivery(Stage.PENDING, "Entregá el pedido en el mostrador de retiro.", "mostrador"),
    "locker-from-verified": Delivery(Stage.VERIFIED, "Dejá el pedido entregado en un casillero.", "casillero"),
    "locker-from-desk": Delivery(Stage.DESK_READY, "El cliente cambió el retiro a casillero. "
                                  "Dejá el pedido entregado en el nuevo destino.", "casillero"),
}

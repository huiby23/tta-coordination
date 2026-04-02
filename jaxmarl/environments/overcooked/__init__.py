from .layouts import overcooked_layouts, layout_grid_to_dict
from .layouts import make_counter_circuit_9x9, make_forced_coord_9x9, make_coord_ring_9x9, make_asymm_advantages_9x9, make_cramped_room_9x9

__all__ = [
    "overcooked_layouts",
    "layout_grid_to_dict",
    "make_counter_circuit_9x9",
    "make_forced_coord_9x9",
    "make_coord_ring_9x9",
    "make_asymm_advantages_9x9",
    "make_cramped_room_9x9",
    "Overcooked",
    "Actions",
    "State",
]


def __getattr__(name):
    if name in {"Overcooked", "Actions", "State"}:
        from .overcooked import Overcooked, Actions, State

        return {
            "Overcooked": Overcooked,
            "Actions": Actions,
            "State": State,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

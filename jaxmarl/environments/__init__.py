from .multi_agent_env import MultiAgentEnv, State

__all__ = [
    "MultiAgentEnv",
    "State",
    "Overcooked",
    "overcooked_layouts",
    "make_counter_circuit_9x9",
    "make_forced_coord_9x9",
    "make_coord_ring_9x9",
    "make_asymm_advantages_9x9",
    "make_cramped_room_9x9",
    "OvercookedV2",
    "overcooked_v2_layouts",
    "ToyCoop",
]


def __getattr__(name):
    if name in {
        "Overcooked",
        "overcooked_layouts",
        "make_counter_circuit_9x9",
        "make_forced_coord_9x9",
        "make_coord_ring_9x9",
        "make_asymm_advantages_9x9",
        "make_cramped_room_9x9",
    }:
        from .overcooked import (
            Overcooked,
            overcooked_layouts,
            make_counter_circuit_9x9,
            make_forced_coord_9x9,
            make_coord_ring_9x9,
            make_asymm_advantages_9x9,
            make_cramped_room_9x9,
        )

        return {
            "Overcooked": Overcooked,
            "overcooked_layouts": overcooked_layouts,
            "make_counter_circuit_9x9": make_counter_circuit_9x9,
            "make_forced_coord_9x9": make_forced_coord_9x9,
            "make_coord_ring_9x9": make_coord_ring_9x9,
            "make_asymm_advantages_9x9": make_asymm_advantages_9x9,
            "make_cramped_room_9x9": make_cramped_room_9x9,
        }[name]

    if name in {"OvercookedV2", "overcooked_v2_layouts"}:
        from .overcooked_v2 import OvercookedV2, overcooked_v2_layouts

        return {
            "OvercookedV2": OvercookedV2,
            "overcooked_v2_layouts": overcooked_v2_layouts,
        }[name]

    if name == "ToyCoop":
        from .toy_coop import ToyCoop

        return ToyCoop

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

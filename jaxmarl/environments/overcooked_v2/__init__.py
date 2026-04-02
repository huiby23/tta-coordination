from .layouts import overcooked_v2_layouts, Layout

__all__ = ["overcooked_v2_layouts", "Layout", "OvercookedV2"]


def __getattr__(name):
    if name == "OvercookedV2":
        from .overcooked import OvercookedV2

        return OvercookedV2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

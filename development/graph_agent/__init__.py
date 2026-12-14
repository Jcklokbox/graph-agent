"""Online action selection from anonymous observations."""

from importlib import import_module

__all__ = ["Agent", "Alternative", "Arrival", "Decision", "Plan"]


def __getattr__(name):
    """Keep the original API without loading the JIT for pure Python policies."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".agent" if name == "Agent" else ".decision"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value

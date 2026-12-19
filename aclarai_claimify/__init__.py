"""Three-stage extraction with optional DSPy components."""

from importlib import import_module

API_VERSION = 1

# Keep the original top-level imports available without pulling model providers
# into the completion pipeline, config loader or package resource lookup.
_EXPORTS = {
    "ClaimifyState": ".components.state",
    "SelectionComponent": ".components.selection",
    "DisambiguationComponent": ".components.disambiguation",
    "DecompositionComponent": ".components.decomposition",
    "process_sentence_with_components": ".components.example",
    "process_sentences_with_components": ".components.example",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    try:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name in {"dspy", "json_repair"}:
            raise ImportError(
                "Install 'aclarai-claimify[dspy]' to use DSPy components"
            ) from exc
        raise
    globals()[name] = value
    return value

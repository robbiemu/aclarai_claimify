"""CLI errors shared with optional optimizer implementations."""


class ModelConfigError(Exception):
    """Raised when model configuration fails."""

    pass


class DSPyVersionError(Exception):
    """Raised when DSPy version compatibility issues occur."""

    pass


class OptimizationError(Exception):
    """Raised when DSPy optimization fails."""

    pass


class GenerationError(Exception):
    """Raised when dataset generation fails."""

    pass

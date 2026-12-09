"""Exceptions exposed by the alignment library."""


class InputError(ValueError):
    """An input violates the public shape or value contract."""


class BudgetExceeded(ValueError):
    """The requested work exceeds the caller's configured bound."""


class NoAlignment(ValueError):
    """No legal path emits the requested labels under the active windows."""

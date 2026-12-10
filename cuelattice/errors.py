"""Exceptions exposed by the alignment library."""


class InputError(ValueError):
    """An input violates the public shape or value contract."""


class BudgetExceeded(ValueError):
    """The requested work exceeds the caller's configured bound."""


class NoAlignment(ValueError):
    """No legal path emits the requested labels under the active windows."""


class RuleQCError(InputError):
    """Base class for the sentence-rule quality-inspection contract."""


class RuleConflictError(RuleQCError):
    """The same rule identity and version was submitted with different content."""

    def __init__(self, message: str, *, identity: object = None,
                 existing: object = None, incoming: object = None) -> None:
        super().__init__(message)
        self.identity = identity
        self.existing = existing
        self.incoming = incoming


class RulesIncomplete(RuleQCError):
    """Not every recording's declared rule identity/version is available."""

    def __init__(self, missing: "tuple[object, ...]") -> None:
        self.missing = tuple(missing)
        details = "; ".join(getattr(item, "display", str(item)) for item in self.missing)
        super().__init__(f"declared rules are not complete; missing: {details}")


class NoCompliantPath(NoAlignment):
    """A fully declared recording has no path satisfying every QC constraint."""

    def __init__(self, key: str, message: str | None = None) -> None:
        self.key = key
        super().__init__(message or f"{key}: no rule-accepted path with a keyword witness")


class RuleBatchInfeasible(NoAlignment):
    """One or more recordings still have no solution after rules are complete."""

    def __init__(self, keys: "tuple[str, ...]") -> None:
        self.keys = tuple(keys)
        super().__init__(f"recordings without a compliant solution: {', '.join(self.keys)}")

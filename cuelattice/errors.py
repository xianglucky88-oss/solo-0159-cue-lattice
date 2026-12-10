"""Exceptions exposed by the alignment library."""


class InputError(ValueError):
    """An input violates the public shape or value contract."""


class BudgetExceeded(ValueError):
    """The requested work exceeds the caller's configured bound."""


class NoAlignment(ValueError):
    """No legal path emits the requested labels under the active windows."""


class NoCommonExplanation(NoAlignment):
    """Segments of one recording admit no shared CTC category on common frames.

    The offending original recording identity is carried on ``recording_id`` so
    callers can attribute the failure even when segments are scattered or
    reordered in the physical batch.
    """

    def __init__(self, recording_id: str, detail: str = "overlap constraints admit no common CTC explanation"):
        self.recording_id = recording_id
        super().__init__(f"recording {recording_id!r}: {detail}")

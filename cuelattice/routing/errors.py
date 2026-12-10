"""Failure types for multi-channel route compliance.

The routing layer separates three stages that must never be conflated:

* :class:`ChannelsNotReady` -- a request declared channels and versions whose
  score bundles have not all arrived.  Missing arrivals are *not* dropout:
  per-frame availability is the only authoritative outage description.
* :class:`NoCompleteRoute` -- the declared per-frame channel sets together
  with the whole-segment switch cap admit no complete channel selection.
* :class:`TranscriptNoSolution` -- at least one complete route exists, but no
  route's CTC folding can satisfy the target transcript and its time windows.

Any failure inside a batch makes the whole batch fail with no submittable
gradient; :class:`RoutingBatchError` carries every recording-level report.
"""
from ..errors import InputError, NoAlignment


class RoutingError(ValueError):
    """Base class for all multi-channel routing contract failures."""

    kind = "routing"


class ChannelsNotReady(RoutingError):
    """Declared channel/version data has not all arrived at the endpoints."""

    kind = "channels_not_ready"

    def __init__(self, missing: tuple["ChannelVersionRef", ...], *,
                 key: str | None = None) -> None:
        self.missing = tuple(missing)
        self.key = key
        details = ", ".join(
            f"{ref.recording}/{ref.channel}@{ref.version!r}(station {ref.station!r})"
            for ref in self.missing
        )
        scope = f"{key}: " if key is not None else ""
        super().__init__(f"{scope}declared channel data not fully arrived: {details}")


class NoCompleteRoute(RoutingError):
    """No complete route satisfies per-frame availability and the switch cap."""

    kind = "no_complete_route"


class TranscriptNoSolution(NoAlignment, RoutingError):
    """A complete route exists but CTC cannot fold to the transcript/windows."""

    kind = "transcript_no_solution"


class RoutingBatchError(RoutingError):
    """One or more recordings failed; the batch publishes no gradients."""

    kind = "batch_failed"

    def __init__(self, failures: tuple["RoutingFailure", ...]) -> None:
        self.failures = tuple(failures)
        names = ", ".join(f"{item.key}[{item.kind}]" for item in self.failures)
        super().__init__(f"routing batch rejected with {len(self.failures)} failure(s): {names}")


class RoutingFailure:
    """Immutable per-recording failure report."""

    __slots__ = ("key", "kind", "message")

    def __init__(self, key: str, kind: str, message: str) -> None:
        self.key = key
        self.kind = kind
        self.message = message

    def __repr__(self) -> str:
        return f"RoutingFailure(key={self.key!r}, kind={self.kind!r})"

    def to_dict(self) -> dict:
        return {"key": self.key, "kind": self.kind, "message": self.message}


class ChannelVersionRef:
    """A declared (recording, channel, station, version) identity."""

    __slots__ = ("recording", "channel", "station", "version")

    def __init__(self, recording: str, channel: str, station: str, version: object) -> None:
        self.recording = recording
        self.channel = channel
        self.station = station
        self.version = version

    def key(self) -> tuple[str, str]:
        return (self.recording, self.channel)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelVersionRef):
            return NotImplemented
        return (self.recording, self.channel, self.station, self.version) == (
            other.recording, other.channel, other.station, other.version
        )

    def __hash__(self) -> int:
        return hash((self.recording, self.channel, self.station, str(self.version)))

    def __repr__(self) -> str:
        return (f"ChannelVersionRef(recording={self.recording!r}, channel={self.channel!r}, "
                f"station={self.station!r}, version={self.version!r})")

    def to_dict(self) -> dict:
        return {"recording": self.recording, "channel": self.channel,
                "station": self.station, "version": self.version}


# Re-exported for callers that want the input contract error in one namespace.
__all__ = [
    "RoutingError", "ChannelsNotReady", "NoCompleteRoute", "TranscriptNoSolution",
    "RoutingBatchError", "RoutingFailure", "ChannelVersionRef", "InputError",
]

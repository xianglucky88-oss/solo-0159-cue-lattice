"""Immutable request / station / result types for multi-channel routing.

The computation is canonicalised by *declaration order* of channels inside a
recording.  Station assignment, report arrival order and extra empty stations
are attribution views only and never influence loss, channel posteriors or
slot gradients.
"""
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..errors import InputError
from ..vocabulary import Vocabulary
from ..windows import Window
from .errors import ChannelVersionRef


def _as_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or isinstance(value, bool) or value < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}")
    return value


def _as_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise InputError(f"{name} must be a nonempty string")
    return value


def normalize_scores(scores: Sequence[Sequence[Any]], frames: int, width: int,
                    label: str) -> tuple[tuple[float, ...], ...]:
    """Validate and copy a T x V raw score matrix into Python floats."""
    rows = tuple(scores)
    if len(rows) != frames:
        raise InputError(f"{label}: expected {frames} frame rows, got {len(rows)}")
    normalized: list[tuple[float, ...]] = []
    for t, row in enumerate(rows):
        values = tuple(row)
        if len(values) != width:
            raise InputError(f"{label}: frame {t} has {len(values)} columns, expected {width}")
        out: list[float] = []
        for k, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InputError(f"{label}: score at frame {t} class {k} must be a number")
            number = float(value)
            if not (number == number and abs(number) != float("inf")) or abs(number) > 1_000_000.0:
                raise InputError(f"{label}: score at frame {t} class {k} is out of range")
            out.append(number)
        normalized.append(tuple(out))
    return tuple(normalized)


def normalize_windows(windows: Sequence[Any], positions: int, frames: int) -> tuple[Window, ...]:
    normalized: list[Window] = []
    for item in windows:
        if isinstance(item, Window):
            window = item
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            window = Window(int(item[0]), int(item[1]), int(item[2]))
        elif isinstance(item, Mapping):
            window = Window(int(item.get("position")), int(item.get("start")),
                            int(item.get("stop")))
        else:
            raise InputError("windows must be Window(position, start, stop) triples")
        # Window.__post_init__ checks shape; index_windows checks references.
        if window.position >= positions or window.stop > frames:
            raise InputError("window must refer to an existing target position and frame range")
        normalized.append(window)
    if len({w.position for w in normalized}) != len(normalized):
        raise InputError("each target position supports at most one window")
    return tuple(sorted(normalized, key=lambda w: w.position))


@dataclass(frozen=True, slots=True)
class ChannelDeclaration:
    """A channel declared by a recording request with its owning endpoint."""

    id: str
    station: str
    version: object

    def __post_init__(self) -> None:
        _as_text(self.id, "channel id")
        _as_text(self.station, "station id")
        if self.version is None or (isinstance(self.version, str) and not self.version):
            raise InputError("channel version must be provided")

    def ref(self, recording: str) -> ChannelVersionRef:
        return ChannelVersionRef(recording, self.id, self.station, self.version)


@dataclass(frozen=True, slots=True)
class ChannelBundle:
    """Raw frame scores of one channel, held at (and attributed to) a station."""

    recording: str
    channel: str
    station: str
    version: object
    scores: tuple[tuple[float, ...], ...]

    @classmethod
    def create(cls, *, recording: str, channel: str, station: str, version: object,
               scores: Sequence[Sequence[Any]]) -> "ChannelBundle":
        return cls(recording, _as_text(channel, "channel"), _as_text(station, "station"),
                  version, tuple(tuple(float(v) for v in row) for row in scores))

    def validate(self, frames: int, width: int) -> None:
        normalize_scores(self.scores, frames, width, f"{self.recording}/{self.channel}")


@dataclass(frozen=True, slots=True)
class StationReport:
    """One endpoint's arrival batch; order of reports is irrelevant."""

    station: str
    bundles: tuple[ChannelBundle, ...] = ()

    def __post_init__(self) -> None:
        _as_text(self.station, "station id")
        bundles = tuple(self.bundles)
        for bundle in bundles:
            if not isinstance(bundle, ChannelBundle):
                raise InputError("station report bundles must be ChannelBundle instances")
            if bundle.station != self.station:
                raise InputError(
                    f"bundle {bundle.recording}/{bundle.channel} is owned by station "
                    f"{bundle.station!r} but arrived at {self.station!r}")
        object.__setattr__(self, "bundles", bundles)


@dataclass(frozen=True, slots=True)
class RecordingRequest:
    """A recording declaration: channels/versions, axis, availability and label."""

    key: str
    vocabulary: Vocabulary
    channels: tuple[ChannelDeclaration, ...]
    max_switches: int = 0
    target: tuple[int, ...] = ()
    windows: tuple[Window, ...] = ()
    availability: tuple[tuple[str, ...], ...] | None = None
    axis: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _as_text(self.key, "recording key")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("recording requires a Vocabulary")
        channels = tuple(self.channels)
        if not channels:
            raise InputError(f"{self.key}: at least one channel must be declared")
        ids = [channel.id for channel in channels]
        if len(set(ids)) != len(ids):
            raise InputError(f"{self.key}: channel ids must be unique within a recording")
        max_switches = _as_int(self.max_switches, "max_switches")
        target = tuple(self.target)
        self.vocabulary.validate_target(target)
        frames = len(self.axis) if self.axis is not None else None
        windows = normalize_windows(self.windows, len(target), frames if frames is not None else 10**18)
        if self.axis is not None:
            axis = tuple(float(value) for value in self.axis)
            if any(not (v == v) for v in axis):
                raise InputError(f"{self.key}: time axis must contain finite numbers")
            object.__setattr__(self, "axis", axis)
        availability = self._normalize_availability(ids, self.availability, frames)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "max_switches", max_switches)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "availability", availability)

    @staticmethod
    def _normalize_availability(ids: Sequence[str], availability: Any,
                               frames: int | None) -> tuple[tuple[str, ...], ...] | None:
        if availability is None:
            return None
        rows = tuple(availability)
        if frames is not None and len(rows) != frames:
            raise InputError("availability must have one row per source frame")
        known = set(ids)
        normalized: list[tuple[str, ...]] = []
        for t, row in enumerate(rows):
            if isinstance(row, (str, bytes)):
                raise InputError("availability rows must be sequences of channel ids")
            if isinstance(row, Mapping):
                raise InputError("availability rows must be channel-id sequences or bool masks")
            items = tuple(row)
            if items and all(isinstance(item, bool) for item in items):
                if len(items) != len(ids):
                    raise InputError("boolean availability mask width must equal channel count")
                items = tuple(ids[i] for i, flag in enumerate(items) if flag)
            else:
                items = tuple(str(item) for item in items)
            if len(set(items)) != len(items):
                raise InputError(f"availability frame {t} lists a channel more than once")
            unknown = [item for item in items if item not in known]
            if unknown:
                raise InputError(f"availability frame {t} references undeclared channels {unknown}")
            normalized.append(items)
        return tuple(normalized)

    @property
    def frames(self) -> int:
        if self.axis is not None:
            return len(self.axis)
        if self.availability is not None:
            return len(self.availability)
        raise InputError("recording request needs a frame axis or availability rows")


@dataclass(frozen=True, slots=True)
class RoutingRequest:
    """A batch request declaring every recording and its channel versions."""

    recordings: tuple[RecordingRequest, ...]

    def __post_init__(self) -> None:
        recordings = tuple(self.recordings)
        if not recordings:
            raise InputError("routing request must contain at least one recording")
        keys = [recording.key for recording in recordings]
        if len(set(keys)) != len(keys):
            raise InputError("recording keys must be unique within a routing request")
        object.__setattr__(self, "recordings", recordings)

    def declared_refs(self) -> tuple[ChannelVersionRef, ...]:
        return tuple(
            channel.ref(recording.key)
            for recording in self.recordings
            for channel in recording.channels
        )


@dataclass(frozen=True, slots=True)
class ChannelRouting:
    """Per-channel answer for one recording."""

    channel: str
    station: str
    version: object
    posterior: tuple[float, ...]
    gradient: tuple[tuple[float, ...], ...]
    active: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class RoutingAnalysis:
    """Complete single-recording routing result."""

    key: str
    loss: float
    log_compliance_probability: float
    compliance_probability: float
    log_route_mass: float
    route_count: int
    frames: int
    max_switches: int
    channels: tuple[str, ...]
    stations: tuple[str, ...]
    versions: tuple[object, ...]
    channel_posteriors: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[tuple[float, ...], ...], ...]
    active_slots: tuple[tuple[bool, ...], ...]
    channel_routings: tuple[ChannelRouting, ...]

    def posterior_for(self, channel: str) -> tuple[float, ...]:
        return self.channel_routings[self.channels.index(channel)].posterior

    def gradient_for(self, channel: str) -> tuple[tuple[float, ...], ...]:
        return self.channel_routings[self.channels.index(channel)].gradient

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "loss": self.loss,
            "negative_log_compliance": self.loss,
            "log_compliance_probability": self.log_compliance_probability,
            "compliance_probability": self.compliance_probability,
            "log_route_mass": self.log_route_mass,
            "route_count": self.route_count,
            "frames": self.frames,
            "max_switches": self.max_switches,
            "channels": list(self.channels),
            "stations": list(self.stations),
            "versions": list(self.versions),
            "channel_posteriors": [list(row) for row in self.channel_posteriors],
            "gradient": [[list(row) for row in channel] for channel in self.gradient],
            "active_slots": [list(row) for row in self.active_slots],
            "channel_routings": [
                {"channel": item.channel, "station": item.station, "version": item.version,
                 "posterior": list(item.posterior),
                 "gradient": [list(row) for row in item.gradient],
                 "active": list(item.active)}
                for item in self.channel_routings
            ],
        }


@dataclass(frozen=True, slots=True)
class RoutingBatchItem:
    """One recording's result inside a batch; ``gradient`` is the batch-loss derivative."""

    key: str
    loss: float
    channel_posteriors: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[tuple[float, ...], ...], ...]
    active_slots: tuple[tuple[bool, ...], ...]
    channel_routings: tuple[ChannelRouting, ...]
    channels: tuple[str, ...]
    stations: tuple[str, ...]
    versions: tuple[object, ...]
    route_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "loss": self.loss,
            "channels": list(self.channels),
            "stations": list(self.stations),
            "versions": list(self.versions),
            "route_count": self.route_count,
            "channel_posteriors": [list(row) for row in self.channel_posteriors],
            "gradient": [[list(row) for row in channel] for channel in self.gradient],
            "active_slots": [list(row) for row in self.active_slots],
        }


@dataclass(frozen=True, slots=True)
class StationSlotGradient:
    """A gradient slice handed back to the endpoint owning one channel slot."""

    station: str
    recording: str
    channel: str
    version: object
    gradient: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class StationBatchGradient:
    """All slot gradients attributed to one endpoint in submission order."""

    station: str
    slots: tuple[StationSlotGradient, ...]


@dataclass(frozen=True, slots=True)
class RoutingBatchResult:
    """Equal-weight (or summed) batch result with endpoint attribution."""

    loss: float
    reduction: str
    items: tuple[RoutingBatchItem, ...]
    station_gradients: tuple[StationBatchGradient, ...]

    @property
    def station_slots(self) -> tuple[StationSlotGradient, ...]:
        return tuple(slot for station in self.station_gradients for slot in station.slots)

    def gradients_by_station(self) -> dict[str, dict[str, dict[str, tuple[tuple[float, ...], ...]]]]:
        out: dict[str, dict[str, dict[str, tuple[tuple[float, ...], ...]]]] = {}
        for station in self.station_gradients:
            recordings: dict[str, dict[str, tuple[tuple[float, ...], ...]]] = {}
            for slot in station.slots:
                recordings.setdefault(slot.recording, {})[slot.channel] = slot.gradient
            out[station.station] = recordings
        return out

    def canonical_gradients(self) -> dict[str, dict[str, tuple[tuple[float, ...], ...]]]:
        """Recording key -> canonical channel id -> T x V batch-loss gradient."""
        out: dict[str, dict[str, tuple[tuple[float, ...], ...]]] = {}
        for item in self.items:
            out[item.key] = {
                channel: item.gradient[c] for c, channel in enumerate(item.channels)
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loss": self.loss,
            "reduction": self.reduction,
            "items": [item.to_dict() for item in self.items],
            "station_gradients": [
                {"station": station.station,
                 "slots": [
                     {"recording": slot.recording, "channel": slot.channel,
                      "version": slot.version, "gradient": [list(row) for row in slot.gradient]}
                     for slot in station.slots]}
                for station in self.station_gradients
            ],
        }

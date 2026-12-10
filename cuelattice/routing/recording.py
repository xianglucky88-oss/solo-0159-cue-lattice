"""Assembled multi-channel recording: declarations plus arrived score bundles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..vocabulary import Vocabulary
from ..windows import Window
from .errors import InputError
from .types import ChannelBundle, normalize_windows


@dataclass(frozen=True, slots=True)
class RouteRecording:
    """One complete routing problem with every declared channel's raw scores.

    ``bundles`` follow the canonical channel order.  Each bundle carries the
    owning station and version; station regrouping never changes the problem.
    ``availability`` is one tuple of channel ids per source frame; ``None``
    means every declared channel is available on every frame.
    """

    key: str
    vocabulary: Vocabulary
    bundles: tuple[ChannelBundle, ...]
    max_switches: int = 0
    target: tuple[int, ...] = ()
    windows: tuple[Window, ...] = ()
    availability: tuple[tuple[str, ...], ...] | None = None
    axis: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("recording key must be a nonempty string")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("recording requires a Vocabulary")
        bundles = tuple(self.bundles)
        if not bundles:
            raise InputError(f"{self.key}: at least one channel bundle is required")
        ids = [bundle.channel for bundle in bundles]
        if len(set(ids)) != len(ids):
            raise InputError(f"{self.key}: channel ids must be unique")
        if any(bundle.recording != self.key for bundle in bundles):
            raise InputError(f"{self.key}: every bundle must belong to this recording")
        if type(self.max_switches) is not int or isinstance(self.max_switches, bool) \
                or self.max_switches < 0:
            raise InputError("max_switches must be a nonnegative integer")
        target = tuple(self.target)
        self.vocabulary.validate_target(target)

        frames = len(bundles[0].scores)
        if any(len(bundle.scores) != frames for bundle in bundles):
            raise InputError(f"{self.key}: every channel must provide the same frame axis")
        if any(len(row) != self.vocabulary.size for bundle in bundles for row in bundle.scores):
            raise InputError(f"{self.key}: every score row must match the vocabulary size")
        for bundle in bundles:
            bundle.validate(frames, self.vocabulary.size)

        windows = normalize_windows(self.windows, len(target), frames)
        availability = self._normalize_availability(ids, self.availability, frames)
        axis = None
        if self.axis is not None:
            axis = tuple(float(value) for value in self.axis)
            if len(axis) != frames:
                raise InputError(f"{self.key}: axis length must equal the frame count")
            if any(value != value for value in axis):
                raise InputError(f"{self.key}: time axis must be finite")

        object.__setattr__(self, "bundles", bundles)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "availability", availability)
        object.__setattr__(self, "axis", axis)

    @staticmethod
    def _normalize_availability(ids: tuple[str, ...], availability: object,
                               frames: int) -> tuple[tuple[str, ...], ...] | None:
        if availability is None:
            return None
        rows = tuple(availability)
        if len(rows) != frames:
            raise InputError("availability must have one row per source frame")
        known = set(ids)
        normalized: list[tuple[str, ...]] = []
        for t, row in enumerate(rows):
            items = tuple(row)
            if items and all(isinstance(item, bool) for item in items):
                if len(items) != len(ids):
                    raise InputError("boolean availability mask width must equal channel count")
                items = tuple(ids[i] for i, flag in enumerate(items) if flag)
            else:
                items = tuple(str(item) for item in items)
            if len(set(items)) != len(items):
                raise InputError(f"availability frame {t} repeats a channel")
            unknown = [item for item in items if item not in known]
            if unknown:
                raise InputError(f"availability frame {t} references unknown channels {unknown}")
            normalized.append(items)
        return tuple(normalized)

    @property
    def frames(self) -> int:
        return len(self.bundles[0].scores)

    @property
    def channel_ids(self) -> tuple[str, ...]:
        return tuple(bundle.channel for bundle in self.bundles)

    def declaration_refs(self):
        from .errors import ChannelVersionRef
        return tuple(ChannelVersionRef(self.key, b.channel, b.station, b.version)
                     for b in self.bundles)


def build_recording(
    key: str,
    vocabulary: Vocabulary,
    scores: Mapping[str, object],
    *,
    availability: object = None,
    max_switches: int = 0,
    target: tuple[int, ...] = (),
    windows: tuple[Window, ...] = (),
    stations: Mapping[str, str] | None = None,
    versions: Mapping[str, object] | None = None,
    axis: tuple[float, ...] | None = None,
) -> RouteRecording:
    """Build a :class:`RouteRecording` from plain channel-id keyed data.

    ``scores`` maps channel id -> T x V rows.  ``stations`` and ``versions``
    optionally map channel id to owning endpoint / version; defaults are the
    channel id itself and ``"v1"``.  ``availability`` maps frames to channel-id
    sequences (or a T x C boolean mask); ``None`` means all channels live.
    """
    scores_map = dict(scores)
    if not scores_map:
        raise InputError(f"{key}: scores must contain at least one channel")
    stations_map = dict(stations or {})
    versions_map = dict(versions or {})
    channels = tuple(scores_map.keys())
    bundles = tuple(
        ChannelBundle(
            recording=key,
            channel=channel_id,
            station=str(stations_map.get(channel_id, channel_id)),
            version=versions_map.get(channel_id, "v1"),
            scores=scores_map[channel_id],
        )
        for channel_id in channels
    )
    return RouteRecording(
        key=key, vocabulary=vocabulary, bundles=bundles, max_switches=max_switches,
        target=tuple(target), windows=tuple(windows), availability=availability, axis=axis,
    )

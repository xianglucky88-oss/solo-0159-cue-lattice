"""Half-open keyword time windows and witness tracking primitives.

A keyword occurrence is a maximal contiguous run of raw frames whose emitted
class is the caller-supplied keyword class.  The run ``[start, stop)`` is a
witness exactly when the whole segment lies inside one declared half-open
window ``[window_start, window_stop)``::

    window_start <= run_start and run_stop <= window_stop.

The tracker in :mod:`cuelattice.ruleqc.engine` keeps a bitset of windows that
the currently running keyword segment can still satisfy, so the condition is
evaluated while the frames are streamed without enumerating runs or paths.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..errors import InputError


@dataclass(frozen=True, slots=True)
class KeywordWindow:
    """A zero-based half-open frame interval ``[start, stop)``."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.stop) is not int:
            raise InputError("keyword window bounds must be integers")
        if isinstance(self.start, bool) or isinstance(self.stop, bool):
            raise InputError("keyword window bounds must be integers")
        if self.start < 0 or self.start >= self.stop:
            raise InputError("keyword window needs a non-negative start and a nonempty span")

    def contains_segment(self, start: int, stop: int) -> bool:
        return self.start <= start and stop <= self.stop


# Common aliases used by callers that prefer the domain vocabulary.
TimeWindow = KeywordWindow
KeywordSpan = KeywordWindow
WitnessWindow = KeywordWindow


def coerce_window(value: object, *, frames: int | None = None) -> KeywordWindow:
    """Normalise a window from a :class:`KeywordWindow`, the legacy ``Window``,
    a ``(start, stop)`` pair or a mapping with ``start``/``stop`` keys."""
    if isinstance(value, KeywordWindow):
        window = value
    elif hasattr(value, "start") and hasattr(value, "stop"):
        window = KeywordWindow(value.start, value.stop)  # type: ignore[arg-type]
    elif isinstance(value, Mapping):
        try:
            window = KeywordWindow(value["start"], value["stop"])
        except KeyError as error:
            raise InputError("window mapping must contain start and stop") from error
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        window = KeywordWindow(value[0], value[1])  # type: ignore[arg-type]
    else:
        raise InputError("keyword window must be a KeywordWindow, Window or (start, stop) pair")
    if frames is not None and window.stop > frames:
        raise InputError("keyword window stop must not exceed the effective frame count")
    return window


def coerce_windows(value: object, *, frames: int | None = None) -> tuple[KeywordWindow, ...]:
    """Normalise one window or a non-empty sequence of windows."""
    if value is None:
        raise InputError("a keyword time window is required")
    if isinstance(value, KeywordWindow) or hasattr(value, "start") and hasattr(value, "stop"):
        return (coerce_window(value, frames=frames),)
    if isinstance(value, (tuple, list)):
        if len(value) == 2 and all(type(x) is int for x in value):
            return (coerce_window(value, frames=frames),)
        if not value:
            raise InputError("at least one keyword window is required")
        return tuple(coerce_window(item, frames=frames) for item in value)
    raise InputError("keyword window must be a window or a sequence of windows")


def start_mask(frame: int, windows: Sequence[KeywordWindow]) -> int:
    """Bitset of windows whose interval contains the run's first frame."""
    mask = 0
    for index, window in enumerate(windows):
        if window.start <= frame < window.stop:
            mask |= 1 << index
    return mask


def extend_mask(mask: int, frame: int, windows: Sequence[KeywordWindow]) -> int:
    """Keep only candidate windows that still contain the current frame.

    A keyword frame emitted at ``frame`` belongs to the segment, so a window
    with ``stop <= frame`` can no longer contain the whole segment.
    """
    result = mask
    for index, window in enumerate(windows):
        if result & (1 << index) and window.stop <= frame:
            result ^= 1 << index
    return result


def segment_is_witness(run_start: int, run_stop: int,
                       windows: Sequence[KeywordWindow]) -> bool:
    """Explicit predicate used by the independent oracle and diagnostics."""
    return any(window.contains_segment(run_start, run_stop) for window in windows)


def keyword_index(keyword: int | str, vocabulary: object) -> int:
    """Resolve the caller-supplied keyword to a non-blank class index."""
    blank = getattr(vocabulary, "blank", 0)
    size = getattr(vocabulary, "size", None)
    names = getattr(vocabulary, "names", ())
    if isinstance(keyword, str):
        try:
            index = names.index(keyword)  # type: ignore[attr-defined]
        except (ValueError, AttributeError) as error:
            raise InputError(f"keyword class {keyword!r} is not in the vocabulary") from error
    elif type(keyword) is int and not isinstance(keyword, bool):
        index = keyword
    else:
        raise InputError("keyword must be a non-blank class index or class name")
    if size is None or not 0 <= index < size:
        raise InputError("keyword class index is outside the vocabulary")
    if index == blank:
        raise InputError("keyword must be a non-blank category")
    return index


def iter_keyword_runs(path: Iterable[int], keyword: int):
    """Yield ``(start, stop)`` maximal runs of ``keyword`` on a raw path."""
    start = None
    frame = 0
    for label in path:
        if label == keyword:
            if start is None:
                start = frame
        elif start is not None:
            yield start, frame
            start = None
        frame += 1
    if start is not None:
        yield start, frame

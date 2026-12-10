"""Integer-nanosecond recording clock, half-open segments and time windows.

The cross-end feature aligns teacher and student frames on one recording
clock.  Every frame only carries its *left endpoint* in integer nanoseconds;
constraint windows are half-open ``[start_ns, stop_ns)`` and a frame whose
left endpoint lands exactly on a lower boundary is the first frame of the
right-hand band (it belongs to the window starting there).
"""
from collections.abc import Sequence
from dataclasses import dataclass

from ..errors import InputError

MAX_NS = 10**18


@dataclass(frozen=True, slots=True)
class ClockSegment:
    """Common half-open time segment ``[start_ns, stop_ns)``."""

    start_ns: int
    stop_ns: int

    def __post_init__(self) -> None:
        if type(self.start_ns) is not int or type(self.stop_ns) is not int:
            raise InputError("clock segment bounds must be integer nanoseconds")
        if not self.start_ns < self.stop_ns:
            raise InputError("clock segment must be a nonempty half-open span")

    def contains(self, time_ns: int) -> bool:
        return self.start_ns <= time_ns < self.stop_ns

    def check_covers(self, left_ns: Sequence[int], *, label: str = "frame") -> None:
        for index, time_ns in enumerate(left_ns):
            if type(time_ns) is not int:
                raise InputError(f"{label} left times must be integer nanoseconds")
            if not self.contains(time_ns):
                raise InputError(
                    f"{label} {index} left time {time_ns} ns is outside the common "
                    f"half-open segment [{self.start_ns}, {self.stop_ns})"
                )


def as_clock_segment(value: "ClockSegment | tuple[int, int] | Sequence[int]") -> ClockSegment:
    if isinstance(value, ClockSegment):
        return value
    if isinstance(value, tuple) and len(value) == 2 and all(type(x) is int for x in value):
        return ClockSegment(value[0], value[1])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        return ClockSegment(int(value[0]), int(value[1]))
    raise InputError("segment must be a ClockSegment or a (start_ns, stop_ns) integer pair")


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """Half-open nanosecond constraint for one transcription position."""

    position: int
    start_ns: int
    stop_ns: int

    def __post_init__(self) -> None:
        if type(self.position) is not int or self.position < 0:
            raise InputError("time window needs a nonnegative transcription position")
        if type(self.start_ns) is not int or type(self.stop_ns) is not int:
            raise InputError("time window bounds must be integer nanoseconds")
        if not self.start_ns < self.stop_ns:
            raise InputError("time window needs a nonempty half-open span")

    def contains_left(self, left_ns: int) -> bool:
        # Equality with the lower boundary includes the frame: it is the first
        # frame on the right side of the internal boundary.
        return self.start_ns <= left_ns < self.stop_ns


def index_time_windows(windows: "tuple[TimeWindow, ...] | Sequence[TimeWindow]",
                       positions: int) -> dict[int, TimeWindow]:
    indexed: dict[int, TimeWindow] = {}
    for window in windows:
        if not isinstance(window, TimeWindow):
            raise InputError("constraints must be TimeWindow instances")
        if window.position >= positions:
            raise InputError("time window must refer to an existing target position")
        if window.position in indexed:
            raise InputError("each target position supports at most one time window")
        indexed[window.position] = window
    return indexed


def band_index(left_ns: int, edges: Sequence[int]) -> int:
    """Return the right-hand band index for a time on a half-open edge grid.

    ``edges`` are ascending boundaries ``(b0, b1, ..., bm)`` defining bands
    ``[b0, b1), [b1, b2), ...``.  A time exactly equal to an internal edge
    ``bk`` is assigned to band ``k`` -- the first frame of the right band.
    """
    if not edges or any(type(edge) is not int for edge in edges):
        raise InputError("band edges must be a nonempty sequence of integer nanoseconds")
    if any(left >= right for left, right in zip(edges, edges[1:], strict=True)):
        raise InputError("band edges must be strictly ascending")
    if type(left_ns) is not int or left_ns < edges[0] or left_ns >= edges[-1]:
        raise InputError("time is outside the half-open edge grid")
    index = 0
    while index + 1 < len(edges) and left_ns >= edges[index + 1]:
        index += 1
    return index


def frame_allowed_by_time(state: int, left_ns: int,
                           windows: dict[int, TimeWindow]) -> bool:
    """Frame-level constraint for a graph state.

    Even graph states are blank states and are never windowed.  Odd state
    ``2*position + 1`` is the labelled state of that transcription position.
    """
    if state % 2 == 0:
        return True
    window = windows.get(state // 2)
    return window is None or window.contains_left(left_ns)

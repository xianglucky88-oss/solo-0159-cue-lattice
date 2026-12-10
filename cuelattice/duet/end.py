"""One teacher/student worker end bound to a recording and manuscript version."""
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..errors import InputError
from ..vocabulary import Vocabulary
from .clock import ClockSegment, TimeWindow, as_clock_segment, index_time_windows

MAX_SCORE = 1_000_000.0


@dataclass(frozen=True, slots=True)
class PairKey:
    """Identity of a recording paired with one manuscript version."""

    recording_id: str
    version: str

    def as_tuple(self) -> tuple[str, str]:
        return (self.recording_id, self.version)


def pair_key(value: "PairKey | tuple[str, str]") -> PairKey:
    if isinstance(value, PairKey):
        return value
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(x, str) for x in value):
        if not value[0] or not value[1]:
            raise InputError("pair identity strings must be nonempty")
        return PairKey(value[0], value[1])
    raise InputError("pair key must be PairKey or (recording_id, version)")


@dataclass(frozen=True, slots=True)
class WorkerEnd:
    """Frame scores plus the nanosecond clock grid of one alignment worker.

    ``scores`` are the original raw frame logits and are never mutated.  When
    the tensor carries tail padding rows, ``length`` is the number of valid
    frames; ``left_ns`` has exactly ``length`` entries (the left endpoint of
    each valid frame on the shared recording clock).  Gradients over the full
    ``scores`` shape zero every padding row.
    """

    recording_id: str
    version: str
    vocabulary: Vocabulary
    scores: tuple[tuple[float, ...], ...]
    left_ns: tuple[int, ...]
    target: tuple[int, ...]
    segment: ClockSegment
    windows: tuple[TimeWindow, ...] = ()
    length: int | None = None
    role: str = ""
    window_index: dict[int, TimeWindow] = field(init=False, repr=False, compare=False,
                                                default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise InputError("recording id must be a nonempty string")
        if not isinstance(self.version, str) or not self.version:
            raise InputError("manuscript version must be a nonempty string")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("worker end requires a Vocabulary")
        if not isinstance(self.role, str):
            raise InputError("role must be a string")

        scores = tuple(tuple(row) for row in self.scores)
        if not scores:
            scores = ()
        length = len(scores) if self.length is None else self.length
        if type(length) is not int or not 0 <= length <= len(scores):
            raise InputError("valid frame length must be an integer within the score tensor")
        width = self.vocabulary.size
        for frame in range(length):
            row = scores[frame]
            if len(row) != width:
                raise InputError(f"valid frame {frame} score width does not match vocabulary")
        target = tuple(self.target)
        self.vocabulary.validate_target(target)
        windows = tuple(self.windows)
        window_index = index_time_windows(windows, len(target))

        left_ns = tuple(self.left_ns)
        if len(left_ns) != length:
            raise InputError(
                f"expected {length} integer nanosecond left endpoints for valid frames, "
                f"got {len(left_ns)}"
            )
        if length > 1:
            for previous, current in zip(left_ns, left_ns[1:]):
                if type(previous) is not int or type(current) is not int:
                    raise InputError("frame left times must be integer nanoseconds")
                if previous >= current:
                    raise InputError("frame left endpoints must be strictly increasing")
        for time_ns in left_ns:
            if type(time_ns) is not int:
                raise InputError("frame left times must be integer nanoseconds")

        segment = as_clock_segment(self.segment)
        segment.check_covers(left_ns, label=f"{self.recording_id}/{self.version} frame")

        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "left_ns", left_ns)
        object.__setattr__(self, "segment", segment)
        object.__setattr__(self, "window_index", window_index)

    @property
    def key(self) -> PairKey:
        return PairKey(self.recording_id, self.version)

    @property
    def frames(self) -> int:
        return self.length if self.length is not None else len(self.scores)

    @property
    def valid_scores(self) -> tuple[tuple[float, ...], ...]:
        return self.scores[: self.frames]

    def padded_gradient(self, effective_gradient: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        """Restore the original score tensor shape with zero padding rows."""
        width = self.vocabulary.size
        gradient = tuple(tuple(row) for row in effective_gradient)
        if len(gradient) != self.frames:
            raise InputError("effective gradient must cover every valid frame")
        for row in gradient:
            if len(row) != width:
                raise InputError("gradient width must match the vocabulary")
        zero = (0.0,) * width
        return gradient + (zero,) * (len(self.scores) - self.frames)

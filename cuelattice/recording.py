"""Recording-identity joint CTC loss for overlapping segments.

A single original recording may be cut into several overlapping segments.  Each
segment carries its own frame scores, its own target transcription and a
zero-based half-open source-frame interval ``[start, stop)``.  All segments of
one logical batch share one vocabulary (hence one blank class and one CTC class
numbering) and one frame rate, so local frame ``i`` of a segment placed at
``start`` is source frame ``start + i``.

CTC treats the frame categories as independent softmax samples; a segment's
annotation event is the set of frame sequences whose CTC collapse (with the
target topology and the segment's target windows) equals its transcription.
The recording event is the conjunction of every segment's annotation event and
the multi-way overlap condition: at each source frame covered by two or more
segments, all covering segments must emit the same CTC category (blank included).
For recording ``r`` with segments ``s``, writing the per-frame log-softmax
emissions as ``l_s[i, c]``::

    W_r = sum over compatible joint path tuples exp(sum_s sum_i l_s[i, c_s(i)])

the recording loss specified by the task is the negative log probability of the
joint event, i.e. the constrained joint CTC NLL

    L_r = -log W_r.

This is the direct recording-identity generalization of the per-segment CTC
loss ``loss_s = -log Z_s`` (``Z_s`` is the segment's own legal-path mass): with
no overlap constraint the compatible tuples factorize and ``L_r`` equals
``sum_s loss_s``, so each segment keeps its own transcription training signal.
The overlap coupling is enforced by one product lattice over the synchronized
source axis; three or more segments may share a frame and the equality is then
a single multi-way constraint.

The exact joint posterior category marginal ``m_s[i, c]`` (under the compatible
joint paths weighted by their emission mass) gives the raw-logit gradient of
the recording loss through the same softmax chain as the single-sample library:

    d L_r / d x_s[i, a] = p_s[i, a] - m_s[i, a],

with ``p_s = softmax(x_s)``.  These per-segment gradients are returned on the
segment's own score shape and keyed by segment identity; the internal DP order
is sorted by source interval, so scattering the same logical batch as a nested
recording list, a flat segment list, a mapping or any permutation yields
identical per-recording losses, batch loss and identity-keyed gradients.

A second, conditional convention is published as well: if each segment is first
sampled from its own target-conditioned CTC path posterior, the probability of
the overlap agreement alone is ``P_agree = W_r / prod_s Z_s`` and its negative
log is ``agreement_loss = -log W_r - sum_s loss_s`` with gradient
``q_s - m_s`` where ``q_s`` is the unconstrained CTC category posterior.  It
vanishes when intervals do not overlap; the primary ``loss`` is the full joint
annotation-plus-overlap NLL defined above.

When the equality constraints (together with the per-segment CTC topology and
windows) admit no joint explanation, :class:`NoCommonExplanation` is raised and
names the original recording id.

The module uses only the Python standard library and the existing log-domain
CTC primitives.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, fsum
from collections.abc import Iterable, Mapping

from .analysis import analyze
from .budget import Budget
from .errors import InputError, NoAlignment, NoCommonExplanation
from .graph import Graph, build_graph
from .logarithms import ZERO, logsumexp
from .occupancy import by_class
from .normalization import log_softmax
from .reachability import allowed
from .reduction import reduce_losses, reduction_scale
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window, index_windows

__all__ = [
    "RecordingSegment",
    "OverlapSegment",
    "RecordingClip",
    "Clip",
    "Recording",
    "SegmentGradient",
    "RecordingAnalysis",
    "RecordingResult",
    "RecordingItem",
    "RecordingBatchItem",
    "RecordingBatchResult",
    "RecordingBatch",
    "RecordingBatchOutcome",
    "analyze_recording",
    "evaluate_recordings",
    "evaluate_segments",
    "evaluate_recording_batch",
    "evaluate_recording_segments",
    "evaluate_recording_loss",
    "evaluate_overlapping_recordings",
    "joint_recording_loss",
    "recording_joint_loss",
    "joint_recording",
    "joint_overlap_loss",
    "recording_loss",
    "compute_recording",
    "coerce_recording",
    "coerce_segment",
    "NoCommonExplanation",
]

#: Joint-lattice coordinate markers for a segment outside its source interval.
BEFORE = -1
AFTER = -2

_SEGMENT_ID_KEYS = ("segment_id", "id", "segment", "segment_key", "key", "clip_id")
_RECORDING_ID_KEYS = ("recording_id", "recording", "recording_key", "rid", "group", "recording_id_")
_SCORES_KEYS = ("scores", "logits", "frame_scores", "frames", "score_rows")
_TARGET_KEYS = ("target", "targets", "labels", "transcript", "transcription", "tokens")
_START_KEYS = ("start", "start_frame", "begin", "left", "start_index")
_STOP_KEYS = ("stop", "stop_frame", "end", "right", "finish", "stop_index")
_WINDOWS_KEYS = ("windows", "window", "target_windows")
_RATE_KEYS = ("frame_rate", "fps", "rate", "sample_rate")
_VOCAB_KEYS = ("vocabulary", "vocab", "voc")
_UTTERANCE_KEYS = ("utterance", "sample", "utter")


def _first(mapping: Mapping, keys: tuple[str, ...], default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


@dataclass(frozen=True, slots=True)
class RecordingSegment:
    """One cut piece of an original recording.

    ``scores`` has one row per local frame and ``stop - start`` must equal the
    number of rows: local frame ``i`` maps to zero-based half-open source frame
    ``start + i``.  ``windows`` use segment-local frame coordinates, exactly like
    :class:`cuelattice.Window`.
    """

    segment_id: str
    recording_id: str
    vocabulary: Vocabulary
    scores: tuple[tuple[float, ...], ...]
    target: tuple[int, ...]
    start: int
    stop: int
    windows: tuple[Window, ...] = ()
    frame_rate: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id:
            raise InputError("segment id must be a nonempty string")
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise InputError("recording id must be a nonempty string")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("segment requires a Vocabulary")
        if type(self.frame_rate) is not int or self.frame_rate < 1:
            raise InputError("frame_rate must be a positive integer")
        if type(self.start) is not int or type(self.stop) is not int:
            raise InputError("source interval bounds must be integers")
        if self.start < 0 or self.stop < self.start:
            raise InputError("source interval must be zero-based half-open [start, stop) with 0 <= start <= stop")
        scores = tuple(tuple(row) for row in self.scores)
        width = self.vocabulary.size
        if any(len(row) != width for row in scores):
            raise InputError("every segment score row must match the vocabulary class count")
        target = tuple(self.target)
        self.vocabulary.validate_target(target)
        windows = tuple(self.windows)
        index_windows(windows, len(target), len(scores))
        if self.stop - self.start != len(scores):
            raise InputError(
                f"segment {self.segment_id!r}: source span {self.stop - self.start} "
                f"frames does not match {len(scores)} score rows at the common frame rate"
            )
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)

    @property
    def frames(self) -> int:
        return len(self.scores)

    @classmethod
    def from_utterance(cls, utterance: Utterance, recording_id: str, start: int,
                       stop: int | None = None, *, frame_rate: int = 1) -> "RecordingSegment":
        """Bind an existing :class:`Utterance` to its source placement."""
        if stop is None:
            stop = start + len(utterance.scores)
        return cls(utterance.key, recording_id, utterance.vocabulary, utterance.scores,
                   utterance.target, start, stop, utterance.windows, frame_rate)


@dataclass(frozen=True, slots=True)
class Recording:
    """All segments belonging to one original recording."""

    recording_id: str
    segments: tuple[RecordingSegment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise InputError("recording id must be a nonempty string")
        segments = tuple(self.segments)
        if not segments:
            raise InputError(f"recording {self.recording_id!r} must contain at least one segment")
        seen: set[str] = set()
        for segment in segments:
            if not isinstance(segment, RecordingSegment):
                raise InputError("Recording.segments must contain RecordingSegment instances")
            if segment.recording_id != self.recording_id:
                raise InputError(
                    f"segment {segment.segment_id!r} belongs to recording {segment.recording_id!r}, "
                    f"not {self.recording_id!r}"
                )
            if segment.segment_id in seen:
                raise InputError(f"duplicate segment id {segment.segment_id!r} in recording {self.recording_id!r}")
            seen.add(segment.segment_id)
        object.__setattr__(self, "segments", segments)


@dataclass(frozen=True, slots=True)
class SegmentGradient:
    """Identity-keyed attribution for one segment.

    ``gradient`` is the derivative of the enclosing batch loss (scaled by the
    reduction) with respect to this segment's raw logits, using the primary
    recording loss ``-log W`` (joint annotation-plus-overlap CTC NLL, gradient
    ``p - m``).  ``recording_gradient`` is the same derivative before batch
    scaling.  ``agreement_*`` fields describe the secondary conditional
    overlap-agreement penalty ``-log(W / prod Z_s)`` (gradient ``q - m``);
    ``ctc_gradient`` is the ordinary independent per-segment CTC derivative
    ``p - q``.  ``joint_*`` are kept as aliases of the primary convention.
    """

    segment_id: str
    recording_id: str
    segment_loss: float
    gradient: tuple[tuple[float, ...], ...]
    recording_gradient: tuple[tuple[float, ...], ...]
    agreement_gradient: tuple[tuple[float, ...], ...]
    agreement_recording_gradient: tuple[tuple[float, ...], ...]
    ctc_gradient: tuple[tuple[float, ...], ...]
    joint_gradient: tuple[tuple[float, ...], ...] = ()
    joint_recording_gradient: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class RecordingAnalysis:
    """Result of one recording's joint evaluation (loss-level gradients).

    ``loss`` is the primary recording loss ``-log W`` of the joint
    annotation-plus-overlap event.  ``agreement_loss`` is the optional
    conditional overlap-agreement penalty ``-log(W / prod Z_s)``.
    """

    recording_id: str
    loss: float
    joint_log_mass: float
    agreement_loss: float
    agreement_log_probability: float
    segment_losses: dict[str, float]
    gradients: dict[str, tuple[tuple[float, ...], ...]]
    agreement_gradients: dict[str, tuple[tuple[float, ...], ...]]
    ctc_gradients: dict[str, tuple[tuple[float, ...], ...]]
    segment_ids: tuple[str, ...]

    @property
    def joint_loss(self) -> float:
        return self.loss

    @property
    def event_log_probability(self) -> float:
        return self.agreement_log_probability

    @property
    def joint_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return self.gradients

    def gradient_for(self, segment_id: str) -> tuple[tuple[float, ...], ...]:
        return self.gradients[segment_id]

    def agreement_gradient_for(self, segment_id: str) -> tuple[tuple[float, ...], ...]:
        return self.agreement_gradients[segment_id]

    def joint_gradient_for(self, segment_id: str) -> tuple[tuple[float, ...], ...]:
        return self.gradients[segment_id]


#: Alias for callers that prefer the "result" naming.
RecordingResult = RecordingAnalysis


@dataclass(frozen=True, slots=True)
class RecordingItem:
    """One recording's loss plus identity-keyed, batch-scaled segment gradients."""

    recording_id: str
    loss: float
    agreement_loss: float
    agreement_log_probability: float
    segments: tuple[SegmentGradient, ...]

    @property
    def key(self) -> str:
        return self.recording_id

    @property
    def joint_loss(self) -> float:
        return self.loss

    @property
    def event_log_probability(self) -> float:
        return self.agreement_log_probability

    @property
    def segment_ids(self) -> tuple[str, ...]:
        return tuple(item.segment_id for item in self.segments)

    @property
    def gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {item.segment_id: item.gradient for item in self.segments}

    @property
    def recording_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {item.segment_id: item.recording_gradient for item in self.segments}

    @property
    def agreement_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {item.segment_id: item.agreement_gradient for item in self.segments}

    @property
    def agreement_recording_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {item.segment_id: item.agreement_recording_gradient for item in self.segments}

    @property
    def joint_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return self.gradients

    def segment(self, segment_id: str) -> SegmentGradient:
        for item in self.segments:
            if item.segment_id == segment_id:
                return item
        raise KeyError(segment_id)

    def gradient_for(self, segment_id: str) -> tuple[tuple[float, ...], ...]:
        return self.segment(segment_id).gradient


#: Alias mirroring the batch-module ``BatchItem`` naming.
RecordingBatchItem = RecordingItem


@dataclass(frozen=True, slots=True)
class RecordingBatchResult:
    """Batch result with recordings weighted equally (``mean``) or summed."""

    loss: float
    reduction: str
    recordings: tuple[RecordingItem, ...]
    class_count: int
    scale: float

    @property
    def items(self) -> tuple[RecordingItem, ...]:
        return self.recordings

    @property
    def recording_count(self) -> int:
        return len(self.recordings)

    @property
    def recording_losses(self) -> dict[str, float]:
        return {item.recording_id: item.loss for item in self.recordings}

    @property
    def agreement_losses(self) -> dict[str, float]:
        return {item.recording_id: item.agreement_loss for item in self.recordings}

    @property
    def gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {sid: grad for item in self.recordings for sid, grad in item.gradients.items()}

    @property
    def recording_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {sid: grad for item in self.recordings for sid, grad in item.recording_gradients.items()}

    @property
    def agreement_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return {sid: grad for item in self.recordings for sid, grad in item.agreement_gradients.items()}

    @property
    def joint_gradients(self) -> dict[str, tuple[tuple[float, ...], ...]]:
        return self.gradients

    def recording(self, recording_id: str) -> RecordingItem:
        for item in self.recordings:
            if item.recording_id == recording_id:
                return item
        raise KeyError(recording_id)

    def gradient_for(self, segment_id: str) -> tuple[tuple[float, ...], ...]:
        for item in self.recordings:
            if segment_id in item.gradients:
                return item.gradient_for(segment_id)
        raise KeyError(segment_id)


def _coerce_windows(raw) -> tuple[Window, ...]:
    windows: list[Window] = []
    for window in raw or ():
        if isinstance(window, Window):
            windows.append(window)
        elif isinstance(window, Mapping):
            position = window.get("position", window.get("pos"))
            if position is None or "start" not in window or "stop" not in window:
                raise InputError("window mapping needs position, start and stop")
            windows.append(Window(int(position), int(window["start"]), int(window["stop"])))
        elif isinstance(window, (tuple, list)) and len(window) == 3:
            windows.append(Window(int(window[0]), int(window[1]), int(window[2])))
        else:
            raise InputError("windows must be Window instances or (position, start, stop) triples")
    return tuple(windows)


def coerce_segment(value, *, vocabulary: Vocabulary | None = None) -> RecordingSegment:
    """Normalize a :class:`RecordingSegment`, a mapping or a positional tuple.

    Accepted positional forms are ``(segment_id, recording_id, utterance,
    start, stop)`` and ``(segment_id, recording_id, scores, target, start,
    stop)`` (the latter needs ``vocabulary`` or a ``vocabulary`` mapping key).
    """
    if isinstance(value, RecordingSegment):
        return value
    if isinstance(value, Utterance):
        raise InputError(
            "an Utterance needs its recording identity and source interval; "
            "use RecordingSegment.from_utterance(utterance, recording_id, start, stop)"
        )
    if isinstance(value, Mapping):
        utterance = _first(value, _UTTERANCE_KEYS)
        if utterance is not None:
            if not isinstance(utterance, Utterance):
                raise InputError("mapping 'utterance' must be an Utterance")
            sid = _first(value, _SEGMENT_ID_KEYS, utterance.key)
            rid = _first(value, _RECORDING_ID_KEYS)
            start = _first(value, _START_KEYS)
            stop = _first(value, _STOP_KEYS, None)
            rate = _first(value, _RATE_KEYS, 1)
            if rid is None or start is None:
                raise InputError("segment mapping needs recording id and start")
            return RecordingSegment.from_utterance(
                utterance, str(rid), int(start),
                int(stop) if stop is not None else None, frame_rate=int(rate),
            )
        vocab = _first(value, _VOCAB_KEYS, vocabulary)
        if vocab is None:
            raise InputError("segment mapping requires a Vocabulary")
        sid = _first(value, _SEGMENT_ID_KEYS)
        rid = _first(value, _RECORDING_ID_KEYS)
        scores = _first(value, _SCORES_KEYS)
        target = _first(value, _TARGET_KEYS)
        start = _first(value, _START_KEYS)
        stop = _first(value, _STOP_KEYS)
        if None in (sid, rid, scores, target, start, stop):
            raise InputError("segment mapping requires id, recording id, scores, target, start and stop")
        windows = _coerce_windows(_first(value, _WINDOWS_KEYS, ()) or ())
        rate = _first(value, _RATE_KEYS, 1)
        return RecordingSegment(
            str(sid), str(rid), vocab, tuple(scores), tuple(target),
            int(start), int(stop), windows, int(rate),
        )
    if isinstance(value, (tuple, list)):
        seq = tuple(value)
        if len(seq) == 5 and isinstance(seq[2], Utterance):
            sid, rid, utterance, start, stop = seq
            return RecordingSegment.from_utterance(utterance, str(rid), int(start), int(stop))
        if len(seq) == 6:
            sid, rid, scores, target, start, stop = seq
            if vocabulary is None:
                raise InputError("positional segment specs need a Vocabulary passed as vocabulary=")
            return RecordingSegment(str(sid), str(rid), vocabulary, tuple(scores), tuple(target),
                                    int(start), int(stop))
        raise InputError("unsupported segment positional form")
    attr = lambda keys: next((getattr(value, key) for key in keys if hasattr(value, key)), None)
    sid = attr(_SEGMENT_ID_KEYS)
    rid = attr(_RECORDING_ID_KEYS)
    scores = attr(_SCORES_KEYS)
    target = attr(_TARGET_KEYS)
    start = attr(_START_KEYS)
    stop = attr(_STOP_KEYS)
    vocab = attr(_VOCAB_KEYS) or vocabulary
    if None not in (sid, rid, scores, target, start, stop, vocab):
        windows = _coerce_windows(attr(_WINDOWS_KEYS) or ())
        rate = attr(_RATE_KEYS) or 1
        return RecordingSegment(
            str(sid), str(rid), vocab, tuple(scores), tuple(target),
            int(start), int(stop), windows, int(rate),
        )
    raise InputError(f"cannot coerce {type(value).__name__} into RecordingSegment")
    raise InputError(f"cannot coerce {type(value).__name__} into RecordingSegment")


def coerce_recording(value, *, vocabulary: Vocabulary | None = None) -> Recording:
    """Normalize a :class:`Recording`, a recording mapping or a segment iterable."""
    if isinstance(value, Recording):
        return value
    if isinstance(value, RecordingSegment):
        return Recording(value.recording_id, (value,))
    if isinstance(value, Mapping):
        segments = _first(value, ("segments", "parts", "clips", "pieces"))
        rid = _first(value, _RECORDING_ID_KEYS)
        if segments is not None:
            if rid is None:
                rid = _first(value, ("id", "key"))
            if rid is None:
                raise InputError("recording mapping requires a recording id")
            return Recording(str(rid), tuple(coerce_segment(part, vocabulary=vocabulary) for part in segments))
        # A bare {recording_id: [segment specs]} mapping is a whole batch.
        if len(value) == 1:
            (only_rid, only_segments), = value.items()
            if isinstance(only_segments, (tuple, list)):
                return Recording(str(only_rid),
                                 tuple(coerce_segment(part, vocabulary=vocabulary) for part in only_segments))
        raise InputError("recording mapping requires 'recording_id' and 'segments'")
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        segments = tuple(coerce_segment(part, vocabulary=vocabulary) for part in value)
        if not segments:
            raise InputError("recording must contain at least one segment")
        ids = {segment.recording_id for segment in segments}
        if len(ids) != 1:
            raise InputError("a flat segment iterable given to one recording must share one recording id")
        return Recording(next(iter(ids)), segments)
    raise InputError(f"cannot coerce {type(value).__name__} into Recording")


def _check_segments(segments: tuple[RecordingSegment, ...], *, global_identity: bool) -> None:
    if not segments:
        raise InputError("batch must contain at least one segment")
    vocabulary = segments[0].vocabulary
    rate = segments[0].frame_rate
    seen: set[str] = set()
    for segment in segments:
        if segment.vocabulary != vocabulary:
            raise InputError("all segments of a batch must share one Vocabulary (class numbering and blank)")
        if segment.frame_rate != rate:
            raise InputError("all segments of a batch must use the same frame rate")
        if global_identity:
            if segment.segment_id in seen:
                raise InputError(f"segment ids must be unique across the batch: {segment.segment_id!r}")
            seen.add(segment.segment_id)


@dataclass(slots=True)
class _Prepared:
    segment: RecordingSegment
    graph: Graph
    logrows: tuple[tuple[float, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]
    window_index: dict[int, Window]
    frame_states: tuple[tuple[int, ...], ...]
    posterior_by_class: tuple[tuple[float, ...], ...]
    loss: float


def _prepare(segment: RecordingSegment, budget: Budget) -> _Prepared:
    utterance = Utterance(segment.segment_id, segment.vocabulary, segment.scores,
                          segment.target, segment.windows)
    try:
        analysis = analyze(utterance, budget=budget)
    except NoAlignment as error:
        raise NoAlignment(f"{segment.recording_id}/{segment.segment_id}: {error}") from error
    graph = build_graph(segment.target, segment.vocabulary.blank)
    logrows = tuple(log_softmax(row) for row in segment.scores)
    probabilities = tuple(tuple(exp(value) for value in row) for row in logrows)
    window_index = index_windows(segment.windows, len(segment.target), segment.frames)
    frame_states: list[tuple[int, ...]] = []
    for frame in range(segment.frames):
        states = [state for state in range(len(graph.classes))
                  if allowed(state, frame, window_index)]
        if frame == 0:
            starts = set(graph.starts)
            states = [state for state in states if state in starts]
        if frame == segment.frames - 1:
            ends = set(graph.ends)
            states = [state for state in states if state in ends]
        frame_states.append(tuple(states))
    posterior = tuple(by_class(graph.classes, marginals, segment.vocabulary.size)
                      for marginals in analysis.state_marginals)
    return _Prepared(segment, graph, logrows, probabilities, window_index,
                     tuple(frame_states), posterior, analysis.loss)


def _previous_keys(current: tuple[int, ...], tau: int, lo: int,
                   prepared: tuple[_Prepared, ...]):
    """All previous-frame joint keys that can transition to ``current``."""
    t = lo + tau
    option_lists: list[tuple[int, ...]] = []
    for j, item in enumerate(prepared):
        segment = item.segment
        start, stop, frames = segment.start, segment.stop, segment.frames
        if t < start:
            options: tuple[int, ...] = (BEFORE,)
        elif t >= stop:
            if t == stop:
                options = item.frame_states[frames - 1]
            else:
                options = (AFTER,)
        else:
            local = t - start
            if local == 0:
                options = (BEFORE,)
            else:
                current_state = current[j]
                allowed_previous = set(item.frame_states[local - 1])
                options = tuple(state for state in item.graph.predecessors[current_state]
                                if state in allowed_previous)
        option_lists.append(options)
    return product(*option_lists)


def _next_keys(current: tuple[int, ...], tau: int, lo: int,
               prepared: tuple[_Prepared, ...]):
    """All next-frame joint keys reachable from ``current``."""
    t = lo + tau
    option_lists: list[tuple[int, ...]] = []
    for j, item in enumerate(prepared):
        segment = item.segment
        start, stop, frames = segment.start, segment.stop, segment.frames
        if t < start:
            if t + 1 == start:
                options = item.frame_states[0]
            else:
                options = (BEFORE,)
        elif t >= stop:
            options = (AFTER,)
        else:
            local = t - start
            if local + 1 == frames:
                options = (AFTER,)
            else:
                current_state = current[j]
                allowed_next = set(item.frame_states[local + 1])
                options = tuple(state for state in item.graph.successors[current_state]
                                if state in allowed_next)
        option_lists.append(options)
    return product(*option_lists)


def _joint_partition(recording_id: str, prepared: tuple[_Prepared, ...],
                     vocabulary_size: int) -> tuple[float, dict[str, tuple[tuple[float, ...], ...]]]:
    """Exact log partition and joint category marginals for one recording."""
    ordered = tuple(sorted(prepared,
                           key=lambda item: (item.segment.start, item.segment.stop,
                                             item.segment.segment_id)))
    count = len(ordered)
    lo = min(item.segment.start for item in ordered)
    hi = max(item.segment.stop for item in ordered)
    frame_count = hi - lo

    # One equality-valid candidate table per source frame: joint key -> log emit.
    tables: list[dict[tuple[int, ...], float]] = []
    for tau in range(frame_count):
        t = lo + tau
        active = tuple(j for j, item in enumerate(ordered)
                       if item.segment.start <= t < item.segment.stop)
        table: dict[tuple[int, ...], float] = {}
        for category in range(vocabulary_size):
            choice_lists: list[tuple[int, ...]] = []
            feasible = True
            for item in ordered:
                segment = item.segment
                if t < segment.start:
                    choice_lists.append((BEFORE,))
                elif t >= segment.stop:
                    choice_lists.append((AFTER,))
                else:
                    local = t - segment.start
                    choices = tuple(state for state in item.frame_states[local]
                                    if item.graph.classes[state] == category)
                    if not choices:
                        feasible = False
                        break
                    choice_lists.append(choices)
            if not feasible:
                continue
            for key in product(*choice_lists):
                emit = fsum(
                    ordered[j].logrows[t - ordered[j].segment.start][
                        ordered[j].graph.classes[key[j]]]
                    for j in active
                )
                table[key] = emit
        if not table:
            raise NoCommonExplanation(
                recording_id,
                f"no compatible CTC category tuple on source frame {t} "
                f"(segments {tuple(item.segment.segment_id for item in ordered)})",
            )
        tables.append(table)

    # Forward messages.
    alpha: list[dict[tuple[int, ...], float]] = []
    for tau, table in enumerate(tables):
        if tau == 0:
            row = dict(table)
        else:
            previous = alpha[-1]
            row = {}
            for key, emit in table.items():
                predecessor_mass = logsumexp(
                    previous[previous_key]
                    for previous_key in _previous_keys(key, tau, lo, ordered)
                    if previous_key in previous
                )
                if predecessor_mass == ZERO:
                    continue
                row[key] = emit + predecessor_mass
            if not row:
                raise NoCommonExplanation(
                    recording_id,
                    f"overlap constraints are disconnected at source frame {lo + tau}",
                )
        alpha.append(row)

    joint_log_mass = logsumexp(alpha[-1].values())

    # Backward messages with the same frame-inclusive convention as the forward.
    beta: list[dict[tuple[int, ...], float] | None] = [None] * frame_count
    beta[-1] = {key: 0.0 for key in alpha[-1]}
    for tau in range(frame_count - 2, -1, -1):
        current_row = alpha[tau]
        next_table = tables[tau + 1]
        next_beta = beta[tau + 1]
        backward: dict[tuple[int, ...], float] = {}
        for key in current_row:
            suffix_values = []
            for next_key in _next_keys(key, tau, lo, ordered):
                next_value = next_beta.get(next_key)
                next_emit = next_table.get(next_key)
                if next_value is None or next_emit is None:
                    continue
                suffix_values.append(next_emit + next_value)
            backward[key] = logsumexp(suffix_values)
        beta[tau] = backward

    # Frame-wise joint posterior category marginals, scattered per segment.
    marginals: list[list[list[float]]] = [
        [[0.0] * vocabulary_size for _ in range(item.segment.frames)]
        for item in ordered
    ]
    for tau in range(frame_count):
        t = lo + tau
        forward_row = alpha[tau]
        backward_row = beta[tau]
        joints = [(key, forward_value + backward_row.get(key, ZERO))
                  for key, forward_value in forward_row.items()]
        peak = max(value for _, value in joints)
        weights = [(key, exp(value - peak)) for key, value in joints]
        total = fsum(weight for _, weight in weights)
        for key, weight in weights:
            posterior = weight / total
            for j, item in enumerate(ordered):
                segment = item.segment
                if segment.start <= t < segment.stop:
                    local = t - segment.start
                    category = item.graph.classes[key[j]]
                    marginals[j][local][category] += posterior

    marginal_by_id: dict[str, tuple[tuple[float, ...], ...]] = {}
    for item, rows in zip(ordered, marginals, strict=True):
        normalized = tuple(tuple(value / fsum(row) for value in row) for row in rows)
        marginal_by_id[item.segment.segment_id] = normalized
    return joint_log_mass, marginal_by_id


def analyze_recording(recording: Recording | Iterable[RecordingSegment] | Mapping,
                      *, budget: Budget = Budget()) -> RecordingAnalysis:
    """Evaluate one recording and return its joint loss and identity gradients.

    The primary ``loss`` is the negative log probability of the joint
    annotation-plus-overlap event under independent segment frame sampling,
    i.e. the constrained joint CTC NLL ``-log W``.  ``gradients[segment_id]`` is
    its derivative (``p - m``) with respect to that segment's raw frame logits;
    rows have the segment's own shape.  ``agreement_loss`` /
    ``agreement_gradients`` expose the secondary conditional overlap-agreement
    penalty ``-log(W / prod Z_s)`` (gradient ``q - m``).
    """
    record = coerce_recording(recording)
    segments = record.segments
    _check_segments(segments, global_identity=False)
    prepared = tuple(_prepare(segment, budget) for segment in segments)
    vocabulary_size = segments[0].vocabulary.size

    positive = tuple(item for item in prepared if item.segment.frames > 0)
    if positive:
        joint_log_mass, marginal_by_id = _joint_partition(
            record.recording_id, positive, vocabulary_size)
    else:
        joint_log_mass, marginal_by_id = 0.0, {}

    sum_segment_loss = fsum(item.loss for item in prepared)
    # log P_agree = log(W / prod Z_s) = W + sum_s loss_s  (loss_s = -log Z_s).
    agreement_log_probability = joint_log_mass + sum_segment_loss
    agreement_loss = -agreement_log_probability
    loss = -joint_log_mass

    segment_losses: dict[str, float] = {}
    gradients: dict[str, tuple[tuple[float, ...], ...]] = {}
    agreement_gradients: dict[str, tuple[tuple[float, ...], ...]] = {}
    ctc_gradients: dict[str, tuple[tuple[float, ...], ...]] = {}
    for item in prepared:
        sid = item.segment.segment_id
        segment_losses[sid] = item.loss
        if item.segment.frames == 0:
            empty: tuple[tuple[float, ...], ...] = ()
            gradients[sid] = empty
            agreement_gradients[sid] = empty
            ctc_gradients[sid] = empty
            continue
        joint_marginal = marginal_by_id[sid]
        # Primary recording-loss gradient: d(-log W)/d logits = p - m.
        joint_gradient = tuple(
            tuple(item.probabilities[frame][category] - joint_marginal[frame][category]
                  for category in range(vocabulary_size))
            for frame in range(item.segment.frames)
        )
        # Conditional agreement-penalty gradient: q - m.
        agreement_gradient = tuple(
            tuple(item.posterior_by_class[frame][category] - joint_marginal[frame][category]
                  for category in range(vocabulary_size))
            for frame in range(item.segment.frames)
        )
        ctc_gradient = tuple(
            tuple(item.probabilities[frame][category] - item.posterior_by_class[frame][category]
                  for category in range(vocabulary_size))
            for frame in range(item.segment.frames)
        )
        gradients[sid] = joint_gradient
        agreement_gradients[sid] = agreement_gradient
        ctc_gradients[sid] = ctc_gradient

    return RecordingAnalysis(
        record.recording_id, loss, joint_log_mass, agreement_loss,
        agreement_log_probability, segment_losses, gradients,
        agreement_gradients, ctc_gradients,
        tuple(segment.segment_id for segment in segments),
    )


def _build_batch_result(recordings: tuple[Recording, ...], reduction: str,
                        budget: Budget) -> RecordingBatchResult:
    scale = reduction_scale(reduction, len(recordings))
    items: list[RecordingItem] = []
    class_count = recordings[0].segments[0].vocabulary.size
    for record in recordings:
        analysis = analyze_recording(record, budget=budget)
        segment_gradients: list[SegmentGradient] = []
        for segment in record.segments:
            sid = segment.segment_id
            primary_gradient = analysis.gradients[sid]
            agreement_gradient = analysis.agreement_gradients[sid]
            ctc_gradient = analysis.ctc_gradients[sid]

            def scaled(gradient):
                return tuple(tuple(value * scale for value in row) for row in gradient)

            segment_gradients.append(SegmentGradient(
                segment_id=sid,
                recording_id=record.recording_id,
                segment_loss=analysis.segment_losses[sid],
                gradient=scaled(primary_gradient),
                recording_gradient=primary_gradient,
                agreement_gradient=scaled(agreement_gradient),
                agreement_recording_gradient=agreement_gradient,
                ctc_gradient=scaled(ctc_gradient),
                joint_gradient=scaled(primary_gradient),
                joint_recording_gradient=primary_gradient,
            ))
        items.append(RecordingItem(
            recording_id=record.recording_id,
            loss=analysis.loss,
            agreement_loss=analysis.agreement_loss,
            agreement_log_probability=analysis.agreement_log_probability,
            segments=tuple(segment_gradients),
        ))
    batch_loss = reduce_losses(tuple(item.loss for item in items), scale)
    return RecordingBatchResult(batch_loss, reduction, tuple(items), class_count, scale)


def _looks_like_segment(value) -> bool:
    if isinstance(value, RecordingSegment):
        return True
    if isinstance(value, Mapping):
        return _first(value, _SCORES_KEYS) is not None or _first(value, _UTTERANCE_KEYS) is not None
    if isinstance(value, (tuple, list)):
        return len(value) == 6 or (len(value) == 5 and isinstance(value[2], Utterance))
    return False


def evaluate_recordings(recordings: Iterable[Recording | Mapping | RecordingSegment],
                        *, reduction: str = "mean", budget: Budget = Budget(),
                        vocabulary: Vocabulary | None = None) -> RecordingBatchResult:
    """Evaluate a batch of recordings, weighting each original recording equally.

    The input may be :class:`Recording` instances, recording mappings
    (``{"recording_id": ..., "segments": [...]}``), a mapping of
    ``{recording_id: [segments...]}``, or a flat iterable of segment specs
    (which is grouped by ``recording_id`` in first appearance order).  Bare
    mapping/tuple segment specs that do not carry a :class:`Vocabulary` use the
    optional ``vocabulary`` argument.
    ``reduction="mean"`` scales the batch loss and every returned gradient by
    ``1 / recording_count``; ``"sum"`` uses scale one.
    """
    if isinstance(recordings, Recording):
        records = (recordings,)
    elif isinstance(recordings, RecordingSegment):
        return evaluate_segments((recordings,), reduction=reduction, budget=budget,
                                  vocabulary=vocabulary)
    elif isinstance(recordings, Mapping) and _first(
            recordings, ("segments", "parts", "clips", "pieces")) is not None:
        records = (coerce_recording(recordings, vocabulary=vocabulary),)
    elif isinstance(recordings, Mapping):
        records = []
        for map_id, value in recordings.items():
            if isinstance(value, Recording):
                records.append(value)
            elif isinstance(value, Mapping) and _first(value, ("segments", "parts", "clips", "pieces")) is not None:
                records.append(coerce_recording(value, vocabulary=vocabulary))
            else:
                records.append(coerce_recording({str(map_id): value}, vocabulary=vocabulary))
        records = tuple(records)
    else:
        raw = tuple(recordings)
        if not raw:
            raise InputError("batch must contain at least one recording")
        if all(_looks_like_segment(value) for value in raw):
            return evaluate_segments(raw, reduction=reduction, budget=budget,
                                     vocabulary=vocabulary)
        records = tuple(coerce_recording(value, vocabulary=vocabulary) for value in raw)
    if not records:
        raise InputError("batch must contain at least one recording")
    recording_ids = [record.recording_id for record in records]
    if len(set(recording_ids)) != len(recording_ids):
        raise InputError("recording ids must be unique in a batch")
    all_segments = tuple(segment for record in records for segment in record.segments)
    _check_segments(all_segments, global_identity=True)
    return _build_batch_result(records, reduction, budget)


def evaluate_segments(segments: Iterable[RecordingSegment | Mapping | tuple],
                      *, reduction: str = "mean", budget: Budget = Budget(),
                      vocabulary: Vocabulary | None = None) -> RecordingBatchResult:
    """Group a scattered/reordered segment list by original recording identity.

    Segment order and physical layout do not affect the result: recordings are
    formed in first-appearance order and the internal lattice is sorted by
    source interval; gradients are returned keyed by segment id.
    """
    if isinstance(segments, (RecordingSegment, Mapping)):
        segments = (segments,)
    normalized = tuple(coerce_segment(segment, vocabulary=vocabulary) for segment in segments)
    _check_segments(normalized, global_identity=True)
    groups: dict[str, list[RecordingSegment]] = {}
    order: list[str] = []
    for segment in normalized:
        if segment.recording_id not in groups:
            groups[segment.recording_id] = []
            order.append(segment.recording_id)
        groups[segment.recording_id].append(segment)
    records = tuple(Recording(rid, tuple(groups[rid])) for rid in order)
    return _build_batch_result(records, reduction, budget)


# Descriptive aliases for callers and alternate import styles.
evaluate_recording_batch = evaluate_recordings
evaluate_recording_segments = evaluate_segments
evaluate_recording_loss = analyze_recording
recording_joint_loss = analyze_recording
joint_overlap_loss = analyze_recording
joint_recording = analyze_recording
joint_recording_loss = analyze_recording
recording_loss = analyze_recording
compute_recording = analyze_recording
evaluate_overlapping_recordings = evaluate_recordings

# Type aliases for alternative naming conventions.
OverlapSegment = RecordingSegment
RecordingClip = RecordingSegment
Clip = RecordingSegment
RecordingBatch = RecordingBatchResult
RecordingBatchOutcome = RecordingBatchResult


def _main() -> None:
    """Bounded smoke demonstration for ``python -m cuelattice.recording``."""
    import json

    from .showcase import recording_overlap

    print(json.dumps({"workflow": "recording_overlap", "result": recording_overlap()},
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    _main()

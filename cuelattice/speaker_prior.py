"""Leave-one-speaker-out reference-prior correction for batch CTC.

The logical batch may be physically stored at several stations.  For speaker
``u`` the reference prior is the mean original frame probability over all
valid frames belonging to *other* speakers::

    pi_u[c] = mean(p[r, t, c]) for recordings r with speaker(r) != u.

The original softmax prediction ``p`` is interpreted as a posterior obtained
under that reference prior.  Inverting the prior and applying a uniform class
prior gives the corrected frame posterior::

    q[u, t, c] = (p[t, c] / pi_u[c]) / sum_k(p[t, k] / pi_u[k]).

CTC losses still use the original transcripts and time windows.  Batch loss is
the equal-weight mean (or an explicit sum) over recordings.  In addition to
the ordinary derivative of a recording's own CTC loss, the implementation
returns the derivative of all other-speaker losses through the shared
leave-one-speaker-out prior statistics.  Padding rows are never read and both
gradient contributions are explicitly zero there.

The module is standard-library only and keeps all station partitioning as an
attribution layout: speaker identity, not station or recording partition,
determines which frames are excluded from a reference.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import exp, fsum, log
from typing import Any

from .backward import backward_rows
from .budget import Budget
from .emissions import Emissions
from .errors import InputError, NoAlignment
from .forward import forward_rows, terminal_mass
from .gradient import logits_gradient
from .logarithms import logsumexp
from .plan import plan_batch
from .posterior import state_mass
from .problem import Problem, prepare
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window, index_windows

__all__ = [
    "BatchRecordingDeclaration",
    "IncompleteSpeakerBatch",
    "SpeakerBatchDeclaration",
    "SpeakerPriorBatch",
    "SpeakerPriorBatchBuilder",
    "SpeakerPriorBatchItem",
    "SpeakerPriorBatchResult",
    "SpeakerPriorCorrection",
    "SpeakerPriorCalculator",
    "SpeakerPriorError",
    "SpeakerPriorEvaluator",
    "SpeakerPriorNotEstimable",
    "SpeakerPriorStationReport",
    "SpeakerReferenceStatistics",
    "SpeakerRecording",
    "StationScoreBundle",
    "coerce_speaker_recording",
    "compute_speaker_prior_batch",
    "correct_speaker_prior_batch",
    "evaluate_declared_speaker_batch",
    "evaluate_speaker_corrected_batch",
    "evaluate_speaker_prior_batch",
    "reference_statistics",
    "run_speaker_prior_batch",
    "speaker_prior_batch",
]

ScoreVersion = Hashable
_ZERO_ROW_CACHE: dict[int, tuple[float, ...]] = {}


class SpeakerPriorError(ValueError):
    """Base class for speaker-prior batch construction and estimation errors."""


class SpeakerPriorNotEstimable(SpeakerPriorError):
    """A speaker's leave-one-speaker-out reference contains no valid frames."""


class IncompleteSpeakerBatch(SpeakerPriorError):
    """One or more declared recordings, versions, or station reports are absent."""


@dataclass(frozen=True, slots=True)
class SpeakerRecording:
    """One declared recording and the finite original frame scores held for it.

    ``valid_frames`` is the effective prefix.  When omitted, every supplied
    row is effective.  Rows after that prefix are padding and are only used to
    size explicitly zero padded gradient output.
    """

    recording_id: str
    speaker_id: str
    station_id: str
    vocabulary: Vocabulary
    scores: Sequence[Sequence[float]]
    target: Sequence[int]
    windows: Sequence[Window] = ()
    score_version: ScoreVersion = "default"
    valid_frames: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise InputError("recording_id must be a nonempty string")
        if not isinstance(self.speaker_id, str) or not self.speaker_id:
            raise InputError("speaker_id must be a nonempty string")
        if not isinstance(self.station_id, str) or not self.station_id:
            raise InputError("station_id must be a nonempty string")
        if self.score_version is None:
            raise InputError("score_version must not be None")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("recording requires a Vocabulary")

        rows = tuple(tuple(row) for row in self.scores)
        width = self.vocabulary.size
        for row in rows:
            if len(row) != width:
                raise InputError("every score row must match the vocabulary size")

        target = tuple(self.target)
        self.vocabulary.validate_target(target)
        windows = tuple(self.windows)

        if self.valid_frames is None:
            effective_frames = len(rows)
        else:
            length = self.valid_frames
            if type(length) is not int or isinstance(length, bool) or not 0 <= length <= len(rows):
                raise InputError("valid_frames must be an integer in [0, len(scores)]")
            effective_frames = length

        # Validates window positions and bounds against the effective axis.
        index_windows(windows, len(target), effective_frames)

        object.__setattr__(self, "scores", rows)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "valid_frames", effective_frames)

    @property
    def effective_frames(self) -> int:
        return int(self.valid_frames)  # type: ignore[arg-type]

    @property
    def padded_frames(self) -> int:
        return len(self.scores)

    def as_utterance(self) -> Utterance:
        return Utterance(
            self.recording_id,
            self.vocabulary,
            self.scores[: self.effective_frames],
            self.target,
            self.windows,
        )


@dataclass(frozen=True, slots=True)
class BatchRecordingDeclaration:
    """Caller-declared participation identity and selected score version."""

    recording_id: str
    speaker_id: str
    station_id: str
    score_version: ScoreVersion = "default"
    valid_frames: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("recording_id", self.recording_id),
            ("speaker_id", self.speaker_id),
            ("station_id", self.station_id),
        ):
            if not isinstance(value, str) or not value:
                raise InputError(f"{name} must be a nonempty string")
        if self.score_version is None:
            raise InputError("score_version must not be None")
        if self.valid_frames is not None and (
            type(self.valid_frames) is not int
            or isinstance(self.valid_frames, bool)
            or self.valid_frames < 0
        ):
            raise InputError("valid_frames must be a nonnegative integer or None")

    @classmethod
    def from_recording(cls, recording: SpeakerRecording) -> "BatchRecordingDeclaration":
        return cls(
            recording.recording_id,
            recording.speaker_id,
            recording.station_id,
            recording.score_version,
            recording.effective_frames,
        )


@dataclass(frozen=True, slots=True)
class SpeakerBatchDeclaration:
    """The complete logical batch declaration in caller order."""

    entries: tuple[BatchRecordingDeclaration, ...]
    batch_id: str | None = None

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not entries:
            raise InputError("speaker-prior batch must declare at least one recording")
        ids = [entry.recording_id for entry in entries]
        if len(set(ids)) != len(ids):
            raise InputError("declared recording_id values must be unique")
        if self.batch_id is not None and (not isinstance(self.batch_id, str) or not self.batch_id):
            raise InputError("batch_id must be a nonempty string or None")
        object.__setattr__(self, "entries", entries)

    def by_id(self) -> Mapping[str, BatchRecordingDeclaration]:
        return {entry.recording_id: entry for entry in self.entries}


@dataclass(frozen=True, slots=True)
class StationScoreBundle:
    """All declared score payloads physically supplied by one station."""

    station_id: str
    recordings: Sequence[SpeakerRecording]
    score_version: ScoreVersion | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.station_id, str) or not self.station_id:
            raise InputError("station_id must be a nonempty string")
        recordings = tuple(coerce_speaker_recording(item) for item in self.recordings)
        for recording in recordings:
            if recording.station_id != self.station_id:
                raise InputError(
                    f"recording {recording.recording_id} belongs to station "
                    f"{recording.station_id!r}, not bundle {self.station_id!r}"
                )
            if self.score_version is not None and recording.score_version != self.score_version:
                raise InputError(
                    f"station bundle version {self.score_version!r} does not match "
                    f"recording {recording.recording_id} version {recording.score_version!r}"
                )
        object.__setattr__(self, "recordings", recordings)


@dataclass(frozen=True, slots=True)
class SpeakerReferenceStatistics:
    """Frame counts and leave-one-speaker-out reference priors."""

    class_count: int
    total_valid_frames: int
    speaker_frame_counts: Mapping[str, int]
    reference_frame_counts: Mapping[str, int]
    reference_priors: Mapping[str, tuple[float, ...]]
    reference_log_priors: Mapping[str, tuple[float, ...]]

    def reference_frame_count(self, speaker_id: str) -> int:
        try:
            return self.reference_frame_counts[speaker_id]
        except KeyError as exc:
            raise InputError(f"unknown speaker_id: {speaker_id!r}") from exc

    def reference_prior(self, speaker_id: str) -> tuple[float, ...]:
        try:
            return self.reference_priors[speaker_id]
        except KeyError as exc:
            raise InputError(f"unknown speaker_id: {speaker_id!r}") from exc


@dataclass(frozen=True, slots=True)
class SpeakerPriorBatchItem:
    """Per-recording loss and the two requested original-score gradient terms."""

    recording_id: str
    speaker_id: str
    station_id: str
    score_version: ScoreVersion
    loss: float
    corrected_predictions: tuple[tuple[float, ...], ...]
    valid_frames: int
    padded_frames: int
    own_loss_gradient: tuple[tuple[float, ...], ...]
    other_speaker_loss_gradient: tuple[tuple[float, ...], ...]
    own_batch_gradient: tuple[tuple[float, ...], ...]
    other_speaker_batch_gradient: tuple[tuple[float, ...], ...]
    batch_gradient: tuple[tuple[float, ...], ...]
    padded_own_loss_gradient: tuple[tuple[float, ...], ...]
    padded_other_speaker_loss_gradient: tuple[tuple[float, ...], ...]
    padded_own_batch_gradient: tuple[tuple[float, ...], ...]
    padded_other_speaker_batch_gradient: tuple[tuple[float, ...], ...]
    padded_batch_gradient: tuple[tuple[float, ...], ...]

    @property
    def own_gradient(self) -> tuple[tuple[float, ...], ...]:
        """Alias for the gradient of this recording's own CTC loss."""
        return self.own_loss_gradient

    @property
    def cross_gradient(self) -> tuple[tuple[float, ...], ...]:
        """Alias for the gradient of all other-speaker recording losses."""
        return self.other_speaker_loss_gradient

    @property
    def self_gradient(self) -> tuple[tuple[float, ...], ...]:
        """Alias for this recording's own CTC-loss gradient."""
        return self.own_loss_gradient

    @property
    def other_gradient(self) -> tuple[tuple[float, ...], ...]:
        """Alias for the other-speaker loss gradient contribution."""
        return self.other_speaker_loss_gradient

    @property
    def own_contribution(self) -> tuple[tuple[float, ...], ...]:
        return self.own_loss_gradient

    @property
    def cross_contribution(self) -> tuple[tuple[float, ...], ...]:
        return self.other_speaker_loss_gradient

    @property
    def padded_own_gradient(self) -> tuple[tuple[float, ...], ...]:
        return self.padded_own_loss_gradient

    @property
    def padded_cross_gradient(self) -> tuple[tuple[float, ...], ...]:
        return self.padded_other_speaker_loss_gradient

    @property
    def padded_self_gradient(self) -> tuple[tuple[float, ...], ...]:
        return self.padded_own_loss_gradient

    @property
    def padded_other_gradient(self) -> tuple[tuple[float, ...], ...]:
        return self.padded_other_speaker_loss_gradient


@dataclass(frozen=True, slots=True)
class SpeakerPriorStationReport:
    """Attribution bundle for one physical station."""

    station_id: str
    score_versions: tuple[ScoreVersion, ...]
    recording_ids: tuple[str, ...]
    items: tuple[SpeakerPriorBatchItem, ...]


@dataclass(frozen=True, slots=True)
class SpeakerPriorBatchResult:
    """Complete logical-batch result; a partial batch cannot construct this."""

    batch_loss: float
    reduction: str
    class_count: int
    items: tuple[SpeakerPriorBatchItem, ...]
    reference_statistics: SpeakerReferenceStatistics
    station_reports: Mapping[str, SpeakerPriorStationReport]
    complete: bool = True

    @property
    def loss(self) -> float:
        """Compatibility alias for ``batch_loss``."""
        return self.batch_loss

    @property
    def reference_counts(self) -> Mapping[str, int]:
        return self.reference_statistics.reference_frame_counts

    @property
    def reference_priors(self) -> Mapping[str, tuple[float, ...]]:
        return self.reference_statistics.reference_priors

    @property
    def speaker_frame_counts(self) -> Mapping[str, int]:
        return self.reference_statistics.speaker_frame_counts

    @property
    def recording_losses(self) -> Mapping[str, float]:
        return {item.recording_id: item.loss for item in self.items}

    @property
    def losses(self) -> Mapping[str, float]:
        return self.recording_losses

    @property
    def corrected_predictions(
        self,
    ) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Corrected uniform-prior Bayesian frame posteriors by recording."""
        return {item.recording_id: item.corrected_predictions for item in self.items}

    @property
    def own_gradients(self) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Raw ``d L_rec / d original_scores_rec`` by recording id."""
        return {item.recording_id: item.own_loss_gradient for item in self.items}

    @property
    def cross_gradients(self) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Raw derivative of other-speaker losses by source recording id."""
        return {item.recording_id: item.other_speaker_loss_gradient for item in self.items}

    @property
    def self_gradients(self) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Alias for :attr:`own_gradients`."""
        return self.own_gradients

    @property
    def other_gradients(self) -> Mapping[str, tuple[tuple[float, ...], ...]]:
        """Alias for :attr:`cross_gradients`."""
        return self.cross_gradients

    @property
    def contribution_pair_map(
        self,
    ) -> Mapping[str, tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]]:
        return {
            item.recording_id: (item.own_loss_gradient, item.other_speaker_loss_gradient)
            for item in self.items
        }

    @property
    def batch_gradients(self) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Submitted effective gradients in logical declaration order."""
        return tuple(item.batch_gradient for item in self.items)

    @property
    def padded_batch_gradients(self) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Submitted gradients with explicit zero padding in logical order."""
        return tuple(item.padded_batch_gradient for item in self.items)

    def reference_frame_count(self, speaker_id: str) -> int:
        return self.reference_statistics.reference_frame_count(speaker_id)

    def reference_prior(self, speaker_id: str) -> tuple[float, ...]:
        return self.reference_statistics.reference_prior(speaker_id)

    def item(self, recording_id: str) -> SpeakerPriorBatchItem:
        for item in self.items:
            if item.recording_id == recording_id:
                return item
        raise InputError(f"unknown recording_id: {recording_id!r}")

    def station_report(self, station_id: str) -> SpeakerPriorStationReport:
        try:
            return self.station_reports[station_id]
        except KeyError as exc:
            raise InputError(f"unknown station_id: {station_id!r}") from exc

    def padded_gradients(self, component: str = "batch") -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Return padded gradients in logical declaration order.

        Components: ``own_loss``, ``other_loss``, ``own_batch``,
        ``other_batch``, or ``batch`` (the submitted sum).
        """
        mapping = {
            "own_loss": "padded_own_loss_gradient",
            "own": "padded_own_loss_gradient",
            "other_loss": "padded_other_speaker_loss_gradient",
            "cross": "padded_other_speaker_loss_gradient",
            "other": "padded_other_speaker_loss_gradient",
            "own_batch": "padded_own_batch_gradient",
            "other_batch": "padded_other_speaker_batch_gradient",
            "cross_batch": "padded_other_speaker_batch_gradient",
            "batch": "padded_batch_gradient",
            "total": "padded_batch_gradient",
        }
        try:
            attribute = mapping[component]
        except KeyError as exc:
            raise InputError(
                "component must be one of own_loss, other_loss, own_batch, "
                "other_batch, or batch"
            ) from exc
        return tuple(getattr(item, attribute) for item in self.items)

    def effective_gradients(self, component: str = "batch") -> tuple[tuple[tuple[float, ...], ...], ...]:
        mapping = {
            "own_loss": "own_loss_gradient",
            "own": "own_loss_gradient",
            "other_loss": "other_speaker_loss_gradient",
            "cross": "other_speaker_loss_gradient",
            "other": "other_speaker_loss_gradient",
            "own_batch": "own_batch_gradient",
            "other_batch": "other_speaker_batch_gradient",
            "cross_batch": "other_speaker_batch_gradient",
            "batch": "batch_gradient",
            "total": "batch_gradient",
        }
        try:
            attribute = mapping[component]
        except KeyError as exc:
            raise InputError("unknown gradient component: {component!r}".format(component=component)) from exc
        return tuple(getattr(item, attribute) for item in self.items)

    def station_gradients(
        self, station_id: str, component: str = "batch", *, padded: bool = True
    ) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Return one gradient array per recording held by a station."""
        report = self.station_report(station_id)
        if padded:
            all_gradients = self.padded_gradients(component)
            by_id = {item.recording_id: gradient for item, gradient in zip(self.items, all_gradients, strict=True)}
        else:
            all_gradients = self.effective_gradients(component)
            by_id = {item.recording_id: gradient for item, gradient in zip(self.items, all_gradients, strict=True)}
        return tuple(by_id[recording_id] for recording_id in report.recording_ids)

    def contribution_pair(
        self, recording_id: str, *, scaled: bool = False, padded: bool = False
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
        """Return ``(own-recording gradient, other-speaker gradient)``."""
        item = self.item(recording_id)
        if padded:
            own = item.padded_own_batch_gradient if scaled else item.padded_own_loss_gradient
            cross = item.padded_other_speaker_batch_gradient if scaled else item.padded_other_speaker_loss_gradient
        else:
            own = item.own_batch_gradient if scaled else item.own_loss_gradient
            cross = item.other_speaker_batch_gradient if scaled else item.other_speaker_loss_gradient
        return own, cross


@dataclass(slots=True)
class _PreparedRecording:
    recording: SpeakerRecording
    utterance: Utterance
    log_probabilities: tuple[tuple[float, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]


def coerce_speaker_recording(value: Any) -> SpeakerRecording:
    """Accept a :class:`SpeakerRecording` or a small plain mapping."""
    if isinstance(value, SpeakerRecording):
        return value
    if isinstance(value, Mapping):
        def first(*names: str) -> Any:
            for name in names:
                if name in value:
                    return value[name]
            raise InputError(f"recording mapping missing one of {names!r}")

        vocabulary = first("vocabulary", "vocab")
        return SpeakerRecording(
            recording_id=first("recording_id", "recording", "id", "key"),
            speaker_id=first("speaker_id", "speaker"),
            station_id=first("station_id", "station"),
            vocabulary=vocabulary,
            scores=first("scores", "frame_scores", "logits"),
            target=first("target", "labels", "transcript"),
            windows=tuple(first("windows", "time_windows") or ()),
            score_version=first("score_version", "version"),
            valid_frames=value.get("valid_frames", value.get("length", value.get("valid_length"))),
        )
    raise InputError(
        "speaker recordings must be SpeakerRecording instances or mappings with "
        "recording_id, speaker_id, station_id, vocabulary, scores, and target"
    )


def _zero_rows(class_count: int, count: int) -> tuple[tuple[float, ...], ...]:
    if count <= 0:
        return ()
    zero = _ZERO_ROW_CACHE.get(class_count)
    if zero is None:
        zero = (0.0,) * class_count
        _ZERO_ROW_CACHE[class_count] = zero
    return (zero,) * count


def _prepare_recordings(recordings: Sequence[SpeakerRecording]) -> tuple[_PreparedRecording, ...]:
    prepared: list[_PreparedRecording] = []
    for recording in recordings:
        utterance = recording.as_utterance()
        # Emissions.from_sample also enforces the finite [-1e6, 1e6] contract.
        log_probabilities = Emissions.from_sample(utterance).rows
        probabilities = tuple(tuple(exp(value) for value in row) for row in log_probabilities)
        prepared.append(_PreparedRecording(recording, utterance, log_probabilities, probabilities))
    return tuple(prepared)


def _statistics_from_prepared(
    prepared: Sequence[_PreparedRecording],
) -> SpeakerReferenceStatistics:
    class_count = prepared[0].recording.vocabulary.size
    for item in prepared[1:]:
        if item.recording.vocabulary != prepared[0].recording.vocabulary:
            raise InputError("all recordings in a speaker-prior batch must share one vocabulary")

    speaker_order: list[str] = []
    speaker_frame_counts: dict[str, int] = {}
    for item in prepared:
        speaker = item.recording.speaker_id
        if speaker not in speaker_frame_counts:
            speaker_order.append(speaker)
            speaker_frame_counts[speaker] = 0
        speaker_frame_counts[speaker] += item.recording.effective_frames

    total_frames = sum(speaker_frame_counts.values())
    reference_counts: dict[str, int] = {}
    for speaker in speaker_order:
        count = total_frames - speaker_frame_counts[speaker]
        if count <= 0:
            raise SpeakerPriorNotEstimable(
                f"speaker {speaker!r} has no valid frames from other speakers; "
                "a leave-one-speaker-out reference prior cannot be estimated"
            )
        reference_counts[speaker] = count

    reference_priors: dict[str, tuple[float, ...]] = {}
    reference_log_priors: dict[str, tuple[float, ...]] = {}
    for speaker in speaker_order:
        reference_log_by_class: list[list[float]] = [[] for _ in range(class_count)]
        for item in prepared:
            if item.recording.speaker_id == speaker:
                continue
            for row in item.log_probabilities:
                for class_index, value in enumerate(row):
                    reference_log_by_class[class_index].append(value)

        log_prior_row: list[float] = []
        prior_row: list[float] = []
        frame_count = reference_counts[speaker]
        for class_index in range(class_count):
            # Log-domain mean preserves a support which may be far below the
            # range of a direct sum/division in ordinary probability space.
            log_prior = logsumexp(reference_log_by_class[class_index]) - log(frame_count)
            log_prior_row.append(log_prior)
            prior_row.append(exp(log_prior))
        reference_log_priors[speaker] = tuple(log_prior_row)
        reference_priors[speaker] = tuple(prior_row)

    return SpeakerReferenceStatistics(
        class_count=class_count,
        total_valid_frames=total_frames,
        speaker_frame_counts=dict(speaker_frame_counts),
        reference_frame_counts=dict(reference_counts),
        reference_priors=reference_priors,
        reference_log_priors=reference_log_priors,
    )


def reference_statistics(recordings: Sequence[Any]) -> SpeakerReferenceStatistics:
    """Compute counts and leave-one-speaker-out priors without CTC gradients."""
    normalized = tuple(coerce_speaker_recording(item) for item in recordings)
    if not normalized:
        raise InputError("speaker-prior batch must contain at least one recording")
    prepared = _prepare_recordings(normalized)
    return _statistics_from_prepared(prepared)


def _ctc_analysis_with_log_emissions(
    utterance: Utterance,
    log_weights: Sequence[Sequence[float]],
    budget: Budget,
) -> tuple[float, tuple[tuple[float, ...], ...]]:
    """Run the dense CTC DP with already-normalized corrected log emissions."""
    problem = prepare(utterance, budget)
    corrected_emissions = Emissions(rows=tuple(tuple(row) for row in log_weights))
    problem = Problem(problem.graph, corrected_emissions, problem.windows)

    prefix = tuple(forward_rows(problem))
    suffix = backward_rows(problem)
    marginals = tuple(state_mass(prefix_row, suffix_row)
                      for prefix_row, suffix_row in zip(prefix, suffix, strict=True))
    loss = -terminal_mass(problem, prefix[-1] if prefix else ())
    gradient = logits_gradient(problem, marginals)
    return loss, gradient


def _scale_rows(rows: Sequence[Sequence[float]], scale: float) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(value * scale for value in row) for row in rows)


def evaluate_speaker_prior_batch(
    recordings: Sequence[Any],
    *,
    reduction: str = "mean",
    budget: Budget = Budget(),
) -> SpeakerPriorBatchResult:
    """Evaluate a complete logical batch with speaker-excluded reference priors.

    The returned per-recording ``own_loss_gradient`` is
    ``d L_rec / d original_scores_rec``.  ``other_speaker_loss_gradient`` is
    ``d sum(L_j for speakers j != speaker(rec)) / d original_scores_rec``,
    including all prior-statistic coupling.  ``batch_gradient`` is the
    equal-recording-weight reduction of their sum (or the unreduced sum for
    ``reduction="sum"``).
    """
    if reduction not in ("mean", "sum"):
        raise InputError("reduction must be 'mean' or 'sum'")
    normalized = tuple(coerce_speaker_recording(item) for item in recordings)
    if not normalized:
        raise InputError("speaker-prior batch must contain at least one recording")

    recording_ids = [item.recording_id for item in normalized]
    if len(set(recording_ids)) != len(recording_ids):
        raise InputError("recording_id values must be unique in a logical batch")

    # Reuse the library's batch identity and logical-cell budget checks.
    plan_batch(tuple(item.as_utterance() for item in normalized), budget=budget)

    prepared = _prepare_recordings(normalized)
    statistics = _statistics_from_prepared(prepared)
    class_count = statistics.class_count
    speaker_order = tuple(statistics.speaker_frame_counts.keys())

    losses: list[float] = []
    corrected_predictions: list[tuple[tuple[float, ...], ...]] = []
    own_gradients: list[tuple[tuple[float, ...], ...]] = []
    class_adjoint_sums: list[tuple[float, ...]] = []

    for item in prepared:
        speaker = item.recording.speaker_id
        log_prior = statistics.reference_log_priors[speaker]
        corrected_log_weights: list[tuple[float, ...]] = []
        for log_probability_row in item.log_probabilities:
            unnormalized = tuple(
                value - log_prior[class_index]
                for class_index, value in enumerate(log_probability_row)
            )
            normalizer = logsumexp(unnormalized)
            corrected_log_weights.append(tuple(value - normalizer for value in unnormalized))
        corrected_predictions.append(tuple(
            tuple(exp(value) for value in row) for row in corrected_log_weights
        ))

        try:
            loss, gradient = _ctc_analysis_with_log_emissions(
                item.utterance, corrected_log_weights, budget
            )
        except NoAlignment as error:
            raise NoAlignment(f"{item.recording.recording_id}: {error}") from error

        losses.append(loss)
        own_gradients.append(gradient)
        adjoint_sum = tuple(
            fsum(gradient[frame][class_index] for frame in range(item.recording.effective_frames))
            for class_index in range(class_count)
        )
        class_adjoint_sums.append(adjoint_sum)

    # K[s,c] aggregates the adjoint of all losses for target speaker s after
    # differentiation through pi_s[c] = reference_sum / N_ref_s.
    speaker_coefficients: dict[str, tuple[float, ...]] = {}
    for speaker in speaker_order:
        target_indices = [
            index for index, item in enumerate(prepared)
            if item.recording.speaker_id == speaker
        ]
        aggregated_adjoint = tuple(
            fsum(class_adjoint_sums[index][class_index] for index in target_indices)
            for class_index in range(class_count)
        )
        frame_count = statistics.reference_frame_counts[speaker]
        log_prior = statistics.reference_log_priors[speaker]
        coefficient: list[float] = []
        for class_index in range(class_count):
            adjoint = aggregated_adjoint[class_index]
            if adjoint == 0.0:
                coefficient.append(0.0)
                continue
            inverse_prior = exp(-log_prior[class_index])  # prior is <= 1 in log space
            coefficient.append(-adjoint * inverse_prior / frame_count)
        speaker_coefficients[speaker] = tuple(coefficient)

    cross_gradients: list[tuple[tuple[float, ...], ...]] = []
    for source_index, source in enumerate(prepared):
        source_speaker = source.recording.speaker_id
        cross_rows: list[tuple[float, ...]] = []
        for frame in range(source.recording.effective_frames):
            probability_row = source.probabilities[frame]
            speaker_terms: list[tuple[float, ...]] = []
            for target_speaker in speaker_order:
                if target_speaker == source_speaker:
                    continue
                coefficient = speaker_coefficients[target_speaker]
                expected_coefficient = fsum(
                    coefficient[class_index] * probability_row[class_index]
                    for class_index in range(class_count)
                )
                speaker_terms.append(tuple(
                    coefficient[class_index] * probability_row[class_index]
                    - probability_row[class_index] * expected_coefficient
                    for class_index in range(class_count)
                ))
            cross_rows.append(tuple(
                fsum(term[class_index] for term in speaker_terms)
                for class_index in range(class_count)
            ))
        cross_gradients.append(tuple(cross_rows))

    recording_count = len(normalized)
    scale = 1.0 / recording_count if reduction == "mean" else 1.0
    batch_loss = fsum(losses) * scale

    items: list[SpeakerPriorBatchItem] = []
    station_item_map: dict[str, list[SpeakerPriorBatchItem]] = {}
    station_versions: dict[str, list[ScoreVersion]] = {}
    station_ids_in_order: list[str] = []

    for index, recording in enumerate(normalized):
        own = own_gradients[index]
        cross = cross_gradients[index]
        own_batch = _scale_rows(own, scale)
        cross_batch = _scale_rows(cross, scale)
        submitted = tuple(
            tuple(own[frame][class_index] * scale + cross[frame][class_index] * scale
                  for class_index in range(class_count))
            for frame in range(recording.effective_frames)
        )

        padded_frames = recording.padded_frames
        padding_count = padded_frames - recording.effective_frames
        zero_rows = _zero_rows(class_count, padding_count)
        padded_own = own + zero_rows
        padded_cross = cross + zero_rows
        padded_own_batch = own_batch + zero_rows
        padded_cross_batch = cross_batch + zero_rows
        padded_submitted = submitted + zero_rows

        item = SpeakerPriorBatchItem(
            recording_id=recording.recording_id,
            speaker_id=recording.speaker_id,
            station_id=recording.station_id,
            score_version=recording.score_version,
            loss=losses[index],
            corrected_predictions=corrected_predictions[index],
            valid_frames=recording.effective_frames,
            padded_frames=padded_frames,
            own_loss_gradient=own,
            other_speaker_loss_gradient=cross,
            own_batch_gradient=own_batch,
            other_speaker_batch_gradient=cross_batch,
            batch_gradient=submitted,
            padded_own_loss_gradient=padded_own,
            padded_other_speaker_loss_gradient=padded_cross,
            padded_own_batch_gradient=padded_own_batch,
            padded_other_speaker_batch_gradient=padded_cross_batch,
            padded_batch_gradient=padded_submitted,
        )
        items.append(item)
        station_item_map.setdefault(recording.station_id, []).append(item)
        if recording.station_id not in station_versions:
            station_ids_in_order.append(recording.station_id)
            station_versions[recording.station_id] = []
        versions = station_versions[recording.station_id]
        if recording.score_version not in versions:
            versions.append(recording.score_version)

    station_reports = {
        station_id: SpeakerPriorStationReport(
            station_id=station_id,
            score_versions=tuple(station_versions[station_id]),
            recording_ids=tuple(item.recording_id for item in station_item_map[station_id]),
            items=tuple(station_item_map[station_id]),
        )
        for station_id in station_ids_in_order
    }

    return SpeakerPriorBatchResult(
        batch_loss=batch_loss,
        reduction=reduction,
        class_count=class_count,
        items=tuple(items),
        reference_statistics=statistics,
        station_reports=station_reports,
        complete=True,
    )


def evaluate_declared_speaker_batch(
    declaration: SpeakerBatchDeclaration | Sequence[BatchRecordingDeclaration],
    stations: Sequence[StationScoreBundle],
    *,
    reduction: str = "mean",
    budget: Budget = Budget(),
) -> SpeakerPriorBatchResult:
    """Check a caller declaration against station bundles and evaluate it."""
    builder = SpeakerPriorBatchBuilder(
        declaration, reduction=reduction, budget=budget
    )
    for station in stations:
        builder.add_station(station)
    return builder.publish()


class SpeakerPriorBatchBuilder:
    """Accumulate declared station payloads and publish only when complete."""

    def __init__(
        self,
        declaration: SpeakerBatchDeclaration | Sequence[BatchRecordingDeclaration],
        *,
        reduction: str = "mean",
        budget: Budget = Budget(),
    ) -> None:
        if isinstance(declaration, SpeakerBatchDeclaration):
            self._declaration_object = declaration
            entries = declaration.entries
        else:
            entries = tuple(declaration)
            self._declaration_object = SpeakerBatchDeclaration(entries)
        if reduction not in ("mean", "sum"):
            raise InputError("reduction must be 'mean' or 'sum'")
        self._entries = entries
        self._declared = {entry.recording_id: entry for entry in entries}
        self._received: dict[str, SpeakerRecording] = {}
        self._station_ids: list[str] = []
        self.reduction = reduction
        self.budget = budget

    @property
    def declaration(self) -> SpeakerBatchDeclaration:
        return self._declaration_object

    @property
    def missing_recording_ids(self) -> tuple[str, ...]:
        return tuple(
            entry.recording_id for entry in self._entries
            if entry.recording_id not in self._received
        )

    @property
    def complete(self) -> bool:
        return not self.missing_recording_ids

    def add(self, recording: SpeakerRecording | Mapping[str, Any]) -> "SpeakerPriorBatchBuilder":
        normalized = coerce_speaker_recording(recording)
        declared = self._declared.get(normalized.recording_id)
        if declared is None:
            raise InputError(f"recording {normalized.recording_id!r} is not in the batch declaration")
        if normalized.speaker_id != declared.speaker_id:
            raise InputError(
                f"recording {normalized.recording_id!r} speaker "
                f"{normalized.speaker_id!r} != declared {declared.speaker_id!r}"
            )
        if normalized.station_id != declared.station_id:
            raise InputError(
                f"recording {normalized.recording_id!r} station "
                f"{normalized.station_id!r} != declared {declared.station_id!r}"
            )
        if normalized.score_version != declared.score_version:
            raise InputError(
                f"recording {normalized.recording_id!r} score version "
                f"{normalized.score_version!r} != declared {declared.score_version!r}"
            )
        if declared.valid_frames is not None and normalized.effective_frames != declared.valid_frames:
            raise InputError(
                f"recording {normalized.recording_id!r} valid frame count "
                f"{normalized.effective_frames} != declared {declared.valid_frames}"
            )
        if normalized.recording_id in self._received:
            raise InputError(f"duplicate receipt for recording {normalized.recording_id!r}")
        self._received[normalized.recording_id] = normalized
        return self

    def add_station(self, station: StationScoreBundle) -> "SpeakerPriorBatchBuilder":
        if station.station_id not in self._station_ids:
            self._station_ids.append(station.station_id)
        for recording in station.recordings:
            self.add(recording)
        return self

    def publish(self) -> SpeakerPriorBatchResult:
        missing = self.missing_recording_ids
        if missing:
            raise IncompleteSpeakerBatch(
                "speaker-prior batch is missing declared recordings: " + ", ".join(missing)
            )
        ordered = tuple(self._received[entry.recording_id] for entry in self._entries)
        result = evaluate_speaker_prior_batch(
            ordered, reduction=self.reduction, budget=self.budget
        )
        station_reports = dict(result.station_reports)
        for station_id in (*self._station_ids, *(entry.station_id for entry in self._entries)):
            if station_id not in station_reports:
                station_reports[station_id] = SpeakerPriorStationReport(
                    station_id=station_id,
                    score_versions=(),
                    recording_ids=(),
                    items=(),
                )
        return replace(result, station_reports=station_reports)


class SpeakerPriorBatch:
    """Small facade for callers that prefer an object-oriented batch entry point.

    Pass either ``recordings`` directly or a ``declaration`` plus station
    bundles.  ``evaluate``/``publish`` return the same complete
    :class:`SpeakerPriorBatchResult` as :func:`evaluate_speaker_prior_batch`.
    """

    def __init__(
        self,
        recordings: Sequence[Any] | None = None,
        *,
        declaration: SpeakerBatchDeclaration | Sequence[BatchRecordingDeclaration] | None = None,
        stations: Sequence[StationScoreBundle] | None = None,
        reduction: str = "mean",
        budget: Budget = Budget(),
    ) -> None:
        if stations is not None:
            if declaration is None:
                entries = tuple(
                    BatchRecordingDeclaration.from_recording(recording)
                    for station in stations
                    for recording in station.recordings
                )
                declaration = SpeakerBatchDeclaration(entries)
            builder = SpeakerPriorBatchBuilder(
                declaration, reduction=reduction, budget=budget
            )
            for station in stations:
                builder.add_station(station)
            self._result = builder.publish()
        else:
            if recordings is None:
                raise InputError("SpeakerPriorBatch requires recordings or stations")
            self._result = evaluate_speaker_prior_batch(
                recordings, reduction=reduction, budget=budget
            )

    def evaluate(self) -> SpeakerPriorBatchResult:
        return self._result

    def publish(self) -> SpeakerPriorBatchResult:
        return self._result

    def __call__(self) -> SpeakerPriorBatchResult:
        return self._result

    @property
    def result(self) -> SpeakerPriorBatchResult:
        return self._result

    def reference_frame_count(self, speaker_id: str) -> int:
        return self._result.reference_frame_count(speaker_id)


# Descriptive compatibility aliases for the same production entry point.
speaker_prior_batch = evaluate_speaker_prior_batch
evaluate_speaker_corrected_batch = evaluate_speaker_prior_batch
correct_speaker_prior_batch = evaluate_speaker_prior_batch
compute_speaker_prior_batch = evaluate_speaker_prior_batch
run_speaker_prior_batch = evaluate_speaker_prior_batch
SpeakerPriorEvaluator = SpeakerPriorBatch
SpeakerPriorCorrection = SpeakerPriorBatch
SpeakerPriorCalculator = SpeakerPriorBatch

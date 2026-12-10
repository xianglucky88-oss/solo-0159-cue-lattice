"""One-to-one recording/manuscript pairing under one shared biased clock.

The logical batch has ``N`` recordings and ``N`` manuscripts.  A complete
interpretation is a pair ``(pi, delta)`` where ``pi`` is a bijection from
recording ordinals to manuscript ordinals and ``delta`` is one integer from
the caller's non-empty offset set.  Every one of the ``N! * |D|`` complete
interpretations carries the same prior probability.

For a cell ``(i, j, delta)`` the evidence is the cuelattice constrained-CTC
marginal of recording ``i``'s raw frame scores against manuscript ``j``'s
target sequence, with every clock window shifted by ``delta``.  A positive
offset moves a window to later frames; if any shifted half-open window leaves
the recording's valid frame axis ``[0, T_i)`` the cell interpretation is
invalid.  A CTC problem that admits no legal path is invalid as well.

The batch marginal likelihood is

.. math::

    P(X) = \frac{1}{N!|D|}
           \sum_{\pi,\delta} \exp\!\left(\sum_i \ell_{i,\pi(i),\delta}\right)

so the delivered whole-batch negative log-likelihood is ``-log P(X)``.  The
recording-wise manuscript posterior is the marginal of ``pi(i)``.  The gradient
of the batch NLL with respect to recording ``i``'s raw frame scores is the
posterior-weighted average of the per-cell CTC NLL gradients.  Raw score
tensors are read only through their owning recording (endpoint); the combined
gradient is routed back to that endpoint.

The aggregation uses a single log-space peak and :func:`math.fsum` so that the
results do not depend on enumeration, arrival or manuscript order beyond
floating-point rounding.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from math import exp, factorial, fsum, log

from .analysis import analyze
from .budget import Budget
from .errors import InputError, NoAlignment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

ZERO = float("-inf")


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Recording:
    """One recording: its raw frame scores and the endpoint that owns them.

    ``scores`` holds the effective (valid) frame rows, each of width the shared
    vocabulary size.  ``length`` may be set when ``scores`` carries padded tail
    rows; only the prefix is used and gradients cover that prefix.
    """

    key: str
    scores: tuple[tuple[float, ...], ...]
    endpoint: str = "default"
    length: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("recording key must be a nonempty string")
        if not isinstance(self.endpoint, str) or not self.endpoint:
            raise InputError("recording endpoint must be a nonempty string")
        rows = tuple(tuple(row) for row in self.scores)
        width = None
        for row in rows:
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InputError("every recording score row must have the same width")
        if self.length is not None:
            if type(self.length) is not int or self.length < 0 or self.length > len(rows):
                raise InputError("recording length must be a non-negative int within the score rows")
        object.__setattr__(self, "scores", rows)

    @property
    def frames(self) -> int:
        return len(self.scores) if self.length is None else self.length

    @property
    def effective_scores(self) -> tuple[tuple[float, ...], ...]:
        return self.scores if self.length is None else self.scores[: self.length]


@dataclass(frozen=True, slots=True)
class Manuscript:
    """One manuscript identity with its target labels and clock windows.

    Windows use the library's zero-based half-open coordinates on the shared
    biased clock; they are shifted by the common offset during evaluation.
    Manuscripts are distinguished by ``key`` even when ``target`` and
    ``windows`` are identical.
    """

    key: str
    target: tuple[int, ...]
    windows: tuple[Window, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("manuscript key must be a nonempty string")
        target = tuple(self.target)
        for label in target:
            if type(label) is not int:
                raise InputError("manuscript target labels must be integers")
        windows = tuple(self.windows)
        positions: list[int] = []
        for window in windows:
            if not isinstance(window, Window):
                raise InputError("manuscript windows must be Window instances")
            if window.position >= len(target):
                raise InputError("a window position must refer to an existing target position")
            positions.append(window.position)
        if len(set(positions)) != len(positions):
            raise InputError("each target position supports at most one window")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)

    @classmethod
    def single_window(cls, key: str, target: Sequence[int], start: int, stop: int) -> "Manuscript":
        """Build a manuscript whose whole target shares one clock interval."""
        windows = tuple(Window(position, start, stop) for position in range(len(target)))
        return cls(key, tuple(target), windows)

    @property
    def signature(self) -> tuple:
        """Identity-independent content signature used for symmetry checks."""
        return (self.target, tuple((w.position, w.start, w.stop) for w in self.windows))


@dataclass(frozen=True, slots=True)
class PairingBatch:
    """A complete logical pairing request."""

    recordings: tuple[Recording, ...]
    manuscripts: tuple[Manuscript, ...]
    offsets: tuple[int, ...]
    vocabulary: Vocabulary | None = None
    batch_key: str | None = None


@dataclass(frozen=True, slots=True)
class RecordingGradient:
    """Gradient of the batch NLL for one recording's raw frame scores."""

    key: str
    endpoint: str
    gradient: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class EndpointReport:
    """Gradients routed to one owning endpoint, canonical key order."""

    endpoint: str
    recordings: tuple[RecordingGradient, ...]


@dataclass(frozen=True, slots=True)
class PairingResult:
    """All deliverables of one logical pairing batch."""

    nll: float
    log_partition: float
    prior_log_probability: float
    offsets: tuple[int, ...]
    recording_keys: tuple[str, ...]
    manuscript_keys: tuple[str, ...]
    posteriors: tuple[tuple[float, ...], ...]
    offset_posteriors: tuple[float, ...]
    gradients: tuple[tuple[tuple[float, ...], ...], ...]
    endpoint_reports: tuple[EndpointReport, ...]
    feasible_combo_count: int
    combo_count: int
    feasible_per_offset: tuple[int, ...]
    cell_log_likelihoods: tuple[tuple[tuple[float, ...], ...], ...]
    cell_joint_posteriors: tuple[tuple[tuple[float, ...], ...], ...]
    batch_key: str | None = None

    def posterior_for_recording(self, recording_key: str) -> tuple[float, ...]:
        """Posterior row over ``manuscript_keys`` for one recording key."""
        index = self.recording_keys.index(recording_key)
        return self.posteriors[index]

    def posterior(self, recording_key: str, manuscript_key: str) -> float:
        return self.posteriors[self.recording_keys.index(recording_key)][
            self.manuscript_keys.index(manuscript_key)
        ]

    def gradient_for_recording(self, recording_key: str) -> tuple[tuple[float, ...], ...]:
        return self.gradients[self.recording_keys.index(recording_key)]

    def report_for_endpoint(self, endpoint: str) -> EndpointReport:
        for report in self.endpoint_reports:
            if report.endpoint == endpoint:
                return report
        raise InputError(f"unknown endpoint {endpoint!r}")

    def to_jsonable(self) -> dict:
        """Plain JSON-ready view (``-inf`` cell evidence becomes ``None``)."""

        def cell_vector(values):
            return [None if value == ZERO else value for value in values]

        return {
            "batch_key": self.batch_key,
            "nll": self.nll,
            "log_partition": self.log_partition,
            "prior_log_probability": self.prior_log_probability,
            "offsets": list(self.offsets),
            "recording_keys": list(self.recording_keys),
            "manuscript_keys": list(self.manuscript_keys),
            "posteriors": [list(row) for row in self.posteriors],
            "offset_posteriors": list(self.offset_posteriors),
            "gradients": [[list(row) for row in gradient] for gradient in self.gradients],
            "endpoint_reports": [
                {
                    "endpoint": report.endpoint,
                    "recordings": [
                        {"key": item.key, "gradient": [list(row) for row in item.gradient]}
                        for item in report.recordings
                    ],
                }
                for report in self.endpoint_reports
            ],
            "feasible_combo_count": self.feasible_combo_count,
            "combo_count": self.combo_count,
            "feasible_per_offset": list(self.feasible_per_offset),
            "cell_log_likelihoods": [
                [cell_vector(per_manuscript) for per_manuscript in per_recording]
                for per_recording in self.cell_log_likelihoods
            ],
        }


class PairingInfeasible(NoAlignment):
    """No complete (recording, manuscript, common-offset) interpretation exists."""

    def __init__(
        self,
        message: str,
        *,
        recording_count: int = 0,
        manuscript_count: int = 0,
        offsets: Sequence[int] = (),
        feasible_per_offset: Sequence[int] = (),
    ) -> None:
        super().__init__(message)
        self.recording_count = recording_count
        self.manuscript_count = manuscript_count
        self.offsets = tuple(offsets)
        self.feasible_per_offset = tuple(feasible_per_offset)


@dataclass(frozen=True, slots=True)
class PairingReport:
    """Non-raising batch report: either the result or the explicit failure."""

    solvable: bool
    result: PairingResult | None
    error: PairingInfeasible | None


# ---------------------------------------------------------------------------
# Coercion and validation
# ---------------------------------------------------------------------------


def normalize_offsets(offsets: Iterable[int]) -> tuple[int, ...]:
    """Validate a non-empty integer offset set and return its canonical order."""
    if isinstance(offsets, (str, bytes)) or not isinstance(offsets, Iterable):
        raise InputError("offsets must be a non-empty collection of integers")
    values: list[int] = []
    for offset in offsets:
        if type(offset) is not int:
            raise InputError("every offset must be a strict integer")
        values.append(offset)
    if not values:
        raise InputError("offset set must be non-empty")
    return tuple(sorted(set(values)))


def _coerce_recording(obj: object, vocabulary: Vocabulary | None) -> tuple[Recording, Vocabulary | None]:
    if isinstance(obj, Recording):
        return obj, vocabulary
    if isinstance(obj, Utterance):
        return Recording(obj.key, obj.scores, "default"), vocabulary or obj.vocabulary
    if isinstance(obj, Mapping):
        try:
            key = obj["key"]
            scores = obj["scores"]
        except KeyError as error:
            raise InputError("recording mapping needs 'key' and 'scores'") from error
        endpoint = obj.get("endpoint", "default")
        length = obj.get("length")
        return Recording(key, scores, endpoint, length), vocabulary
    if isinstance(obj, (tuple, list)):
        if len(obj) == 2:
            key, scores = obj
            endpoint, length = "default", None
        elif len(obj) == 3:
            key, scores, endpoint = obj
            length = None
        elif len(obj) == 4:
            key, scores, endpoint, length = obj
        else:
            raise InputError("recording tuple must be (key, scores[, endpoint[, length]])")
        return Recording(key, scores, endpoint, length), vocabulary
    raise InputError("recordings must be Recording, Utterance, mapping or tuple instances")


def _coerce_manuscript(obj: object) -> Manuscript:
    if isinstance(obj, Manuscript):
        return obj
    if isinstance(obj, Utterance):
        return Manuscript(obj.key, obj.target, obj.windows)
    if isinstance(obj, Mapping):
        try:
            key = obj["key"]
            target = obj["target"]
        except KeyError as error:
            raise InputError("manuscript mapping needs 'key' and 'target'") from error
        return Manuscript(key, target, obj.get("windows", ()))
    if isinstance(obj, (tuple, list)):
        if len(obj) == 2:
            key, target = obj
            windows: tuple[Window, ...] = ()
        elif len(obj) == 3:
            key, target, windows = obj
        else:
            raise InputError("manuscript tuple must be (key, target[, windows])")
        return Manuscript(key, target, windows)
    raise InputError("manuscripts must be Manuscript, Utterance, mapping or tuple instances")


def _coerce_inputs(
    recordings: object,
    manuscripts: object,
    offsets: object,
    vocabulary: Vocabulary | None,
) -> tuple[tuple[Recording, ...], tuple[Manuscript, ...], tuple[int, ...], Vocabulary]:
    if isinstance(recordings, PairingBatch):
        batch = recordings
        recordings, manuscripts, offsets = batch.recordings, batch.manuscripts, batch.offsets
        vocabulary = vocabulary or batch.vocabulary
    if manuscripts is None or offsets is None:
        raise InputError("evaluate_pairing needs recordings, manuscripts and offsets")
    coerced: list[Recording] = []
    for obj in recordings:  # type: ignore[union-attr]
        recording, vocabulary = _coerce_recording(obj, vocabulary)
        coerced.append(recording)
    recs = tuple(coerced)
    mans = tuple(_coerce_manuscript(obj) for obj in manuscripts)  # type: ignore[union-attr]
    deltas = normalize_offsets(offsets)  # type: ignore[arg-type]
    if not recs:
        raise InputError("pairing batch must contain at least one recording")
    if not mans:
        raise InputError("pairing batch must contain at least one manuscript")
    if len(recs) != len(mans):
        raise InputError(
            f"one-to-one pairing requires equal counts: {len(recs)} recordings vs {len(mans)} manuscripts"
        )
    if vocabulary is None:
        raise InputError("a shared Vocabulary is required (or pass Utterance recordings)")
    if not isinstance(vocabulary, Vocabulary):
        raise InputError("vocabulary must be a Vocabulary instance")
    for recording in recs:
        if any(len(row) != vocabulary.size for row in recording.effective_scores):
            raise InputError("every recording score row must match the vocabulary class count")
    for manuscript in mans:
        vocabulary.validate_target(manuscript.target)
    keys = [rec.key for rec in recs]
    if len(set(keys)) != len(keys):
        raise InputError("recording keys must be unique within a logical batch")
    mkeys = [man.key for man in mans]
    if len(set(mkeys)) != len(mkeys):
        raise InputError("manuscript keys must be unique within a logical batch")
    return recs, mans, deltas, vocabulary


# ---------------------------------------------------------------------------
# Endpoint-local cell evidence
# ---------------------------------------------------------------------------


def cell_evidence(
    recording: Recording,
    manuscript: Manuscript,
    delta: int,
    vocabulary: Vocabulary,
    budget: Budget,
) -> CellEvidence | None:
    """Compute one (recording, manuscript, offset) cell at its owning endpoint.

    Returns ``None`` when the shifted window leaves the valid frame axis or the
    constrained CTC has no legal path.  Input errors and budget exhaustion
    propagate: a batch never returns partial results for invalid input.
    """
    frames = recording.frames
    shifted: list[Window] = []
    for window in manuscript.windows:
        start = window.start + delta
        stop = window.stop + delta
        if start < 0 or stop > frames:
            return None
        shifted.append(Window(window.position, start, stop))
    sample = Utterance(
        f"{recording.key}\x00{manuscript.key}\x00{delta}",
        vocabulary,
        recording.effective_scores,
        manuscript.target,
        tuple(shifted),
    )
    try:
        analysis = analyze(sample, budget=budget)
    except NoAlignment:
        return None
    return CellEvidence(-analysis.loss, analysis.gradient)


@dataclass(frozen=True, slots=True)
class CellEvidence:
    """Log-likelihood and raw-score gradient of one feasible cell."""

    log_likelihood: float
    gradient: tuple[tuple[float, ...], ...]


# ---------------------------------------------------------------------------
# Batch marginalization
# ---------------------------------------------------------------------------


def evaluate_pairing(
    recordings: object,
    manuscripts: object | None = None,
    offsets: object | None = None,
    vocabulary: Vocabulary | None = None,
    *,
    budget: Budget = Budget(),
    batch_key: str | None = None,
) -> PairingResult:
    """Solve one logical pairing batch and return all training deliverables.

    Raises :class:`PairingInfeasible` when no complete
    (permutation, common-offset) interpretation exists.
    """
    recs, mans, deltas, vocab = _coerce_inputs(recordings, manuscripts, offsets, vocabulary)
    n = len(recs)
    m = len(mans)
    d_count = len(deltas)

    # cell_loglik[i][j][d]; cells[i][j][d] holds the gradient evidence.
    cells: list[list[list[CellEvidence | None]]] = [
        [[None for _ in range(d_count)] for _ in range(m)] for _ in range(n)
    ]
    log_lik: list[list[list[float]]] = [
        [[ZERO for _ in range(d_count)] for _ in range(m)] for _ in range(n)
    ]
    for i, recording in enumerate(recs):
        for j, manuscript in enumerate(mans):
            for d, delta in enumerate(deltas):
                evidence = cell_evidence(recording, manuscript, delta, vocab, budget)
                if evidence is not None:
                    cells[i][j][d] = evidence
                    log_lik[i][j][d] = evidence.log_likelihood

    # Exact enumeration of every complete combination, canonical order.
    combos: list[tuple[float, int, tuple[int, ...]]] = []
    feasible_per_offset = [0] * d_count
    for d in range(d_count):
        for perm in permutations(range(n)):
            total = 0.0
            feasible = True
            for i, j in enumerate(perm):
                value = log_lik[i][j][d]
                if value == ZERO:
                    feasible = False
                    break
                total += value
            if feasible:
                combos.append((total, d, perm))
                feasible_per_offset[d] += 1

    combo_count = factorial(n) * d_count
    if not combos:
        detail = ", ".join(
            f"offset {delta}: {count} feasible permutation(s)"
            for delta, count in zip(deltas, feasible_per_offset, strict=True)
        )
        raise PairingInfeasible(
            "whole pairing batch has no feasible complete "
            f"(recording, manuscript, offset) interpretation for {n} recordings, "
            f"{m} manuscripts and offsets {tuple(deltas)} ({detail})",
            recording_count=n,
            manuscript_count=m,
            offsets=deltas,
            feasible_per_offset=feasible_per_offset,
        )

    # One global log-space peak plus fsum weights: order-independent reduction.
    peak = max(weight for weight, _, _ in combos)
    weights = tuple(exp(weight - peak) for weight, _, _ in combos)
    partition_norm = fsum(weights)
    log_partition = peak + log(partition_norm)
    prior_log_probability = -log(combo_count)
    nll = log(combo_count) - log_partition

    # Joint peak-shifted masses q_bucket[i][j][d] = sum of combo weights with
    # recording i assigned manuscript j under offset d.
    bucket_terms: list[list[list[list[float]]]] = [
        [[[] for _ in range(d_count)] for _ in range(m)] for _ in range(n)
    ]
    offset_terms: list[list[float]] = [[] for _ in range(d_count)]
    for (_, d, perm), weight in zip(combos, weights, strict=True):
        offset_terms[d].append(weight)
        for i, j in enumerate(perm):
            bucket_terms[i][j][d].append(weight)

    joint = [
        [[fsum(bucket_terms[i][j][d]) for d in range(d_count)] for j in range(m)]
        for i in range(n)
    ]
    joint_posterior = [
        [[joint[i][j][d] / partition_norm for d in range(d_count)] for j in range(m)]
        for i in range(n)
    ]
    offset_posteriors = tuple(fsum(offset_terms[d]) / partition_norm for d in range(d_count))

    # Identity-independent manuscripts must share posterior columns exactly in
    # value: symmetrize each content signature group and renormalize rows.
    signature_groups: dict[tuple, list[int]] = {}
    for j, manuscript in enumerate(mans):
        signature_groups.setdefault(manuscript.signature, []).append(j)
    for group in signature_groups.values():
        if len(group) < 2:
            continue
        for i in range(n):
            for d in range(d_count):
                average = fsum(joint_posterior[i][j][d] for j in group) / len(group)
                for j in group:
                    joint_posterior[i][j][d] = average

    posteriors: list[tuple[float, ...]] = []
    for i in range(n):
        row = tuple(fsum(joint_posterior[i][j]) for j in range(m))
        row_sum = fsum(row)
        posteriors.append(tuple(value / row_sum for value in row))

    # Gradient of the delivered NLL: convex mixture of cell NLL gradients with
    # the joint posterior P(pi(i)=j, delta | X).
    gradients: list[tuple[tuple[float, ...], ...]] = []
    for i, recording in enumerate(recs):
        frames = recording.frames
        width = vocab.size
        coordinate_terms: list[list[list[float]]] = [
            [[] for _ in range(width)] for _ in range(frames)
        ]
        for j in range(m):
            for d in range(d_count):
                weight = joint_posterior[i][j][d]
                if weight == 0.0:
                    continue
                evidence = cells[i][j][d]
                assert evidence is not None  # a positive joint mass implies a cell
                cell_gradient = evidence.gradient
                for frame in range(frames):
                    row_gradient = cell_gradient[frame]
                    terms_row = coordinate_terms[frame]
                    for label in range(width):
                        terms_row[label].append(weight * row_gradient[label])
        gradients.append(
            tuple(tuple(fsum(terms) for terms in frame_terms) for frame_terms in coordinate_terms)
        )

    # Route gradients to owning endpoints, canonicalized for order invariance.
    routed: dict[str, list[RecordingGradient]] = {}
    for i, recording in enumerate(recs):
        routed.setdefault(recording.endpoint, []).append(
            RecordingGradient(recording.key, recording.endpoint, gradients[i])
        )
    endpoint_reports = tuple(
        EndpointReport(
            endpoint=name,
            recordings=tuple(sorted(items, key=lambda item: item.key)),
        )
        for name, items in sorted(routed.items())
    )

    cell_log_likelihoods = tuple(
        tuple(tuple(log_lik[i][j][d] for d in range(d_count)) for j in range(m))
        for i in range(n)
    )
    cell_joint_posteriors = tuple(
        tuple(tuple(joint_posterior[i][j][d] for d in range(d_count)) for j in range(m))
        for i in range(n)
    )

    return PairingResult(
        nll=nll,
        log_partition=log_partition,
        prior_log_probability=prior_log_probability,
        offsets=deltas,
        recording_keys=tuple(rec.key for rec in recs),
        manuscript_keys=tuple(man.key for man in mans),
        posteriors=posteriors,
        offset_posteriors=offset_posteriors,
        gradients=tuple(gradients),
        endpoint_reports=endpoint_reports,
        feasible_combo_count=len(combos),
        combo_count=combo_count,
        feasible_per_offset=tuple(feasible_per_offset),
        cell_log_likelihoods=cell_log_likelihoods,
        cell_joint_posteriors=cell_joint_posteriors,
        batch_key=batch_key,
    )


def pairing_report(
    recordings: object,
    manuscripts: object | None = None,
    offsets: object | None = None,
    vocabulary: Vocabulary | None = None,
    *,
    budget: Budget = Budget(),
    batch_key: str | None = None,
) -> PairingReport:
    """Return a :class:`PairingReport` instead of raising on no solution."""
    try:
        result = evaluate_pairing(
            recordings, manuscripts, offsets, vocabulary,
            budget=budget, batch_key=batch_key,
        )
    except PairingInfeasible as error:
        return PairingReport(False, None, error)
    return PairingReport(True, result, None)


# Descriptive aliases for callers that prefer the assignment vocabulary.
solve_pairing = evaluate_pairing
pair_batch = evaluate_pairing
evaluate_pairing_batch = evaluate_pairing
analyze_pairing = evaluate_pairing
pair_recordings = evaluate_pairing
match_recordings = evaluate_pairing
solve_pairing_batch = evaluate_pairing
run_pairing_batch = evaluate_pairing
PairingBatchResult = PairingResult

__all__ = [
    "CellEvidence",
    "EndpointReport",
    "Manuscript",
    "PairingBatch",
    "PairingBatchResult",
    "PairingInfeasible",
    "PairingReport",
    "PairingResult",
    "Recording",
    "RecordingGradient",
    "cell_evidence",
    "evaluate_pairing",
    "evaluate_pairing_batch",
    "normalize_offsets",
    "pair_batch",
    "pair_recordings",
    "pairing_report",
    "analyze_pairing",
    "match_recordings",
    "solve_pairing",
    "solve_pairing_batch",
    "run_pairing_batch",
]

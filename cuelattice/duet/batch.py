"""Pair teacher and student worker ends by recording and manuscript version."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import fsum

from ..errors import InputError
from .end import PairKey, WorkerEnd, pair_key
from .joint import coerce_positions
from .pair import (
    STATUS_MISSING_BOTH,
    STATUS_MISSING_STUDENT,
    STATUS_MISSING_TEACHER,
    DuetPairResult,
    evaluate_duet_pair,
)
from .kl import UnsupportedCell


@dataclass(frozen=True, slots=True)
class BatchProgress:
    total: int
    paired: int
    missing_teacher: tuple[PairKey, ...]
    missing_student: tuple[PairKey, ...]

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.paired == self.total

    @property
    def publishable(self) -> bool:
        # Pair completeness alone; numerical trainability is checked later.
        return self.complete


@dataclass(frozen=True, slots=True)
class DuetPlan:
    positions: tuple[int, int]
    order: tuple[PairKey, ...]
    teacher_order: tuple[PairKey, ...]
    student_order: tuple[PairKey, ...]
    teachers: dict[PairKey, WorkerEnd]
    students: dict[PairKey, WorkerEnd]
    progress: BatchProgress


@dataclass(frozen=True, slots=True)
class MissingPairBlocker:
    key: PairKey
    missing_teacher: bool
    missing_student: bool


@dataclass(frozen=True, slots=True)
class AlignmentBlocker:
    key: PairKey
    end: str  # "teacher" or "student"
    message: str


@dataclass(frozen=True, slots=True)
class SupportBlocker:
    key: PairKey
    cells: tuple[UnsupportedCell, ...]


Blocker = MissingPairBlocker | AlignmentBlocker | SupportBlocker


@dataclass(frozen=True, slots=True)
class DuetBatchItem:
    key: PairKey
    loss: float
    gradient: tuple[tuple[float, ...], ...]
    padded_gradient: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class DuetBatchResult:
    positions: tuple[int, int]
    reduction: str
    progress: BatchProgress
    order: tuple[PairKey, ...]
    pairs: tuple[DuetPairResult, ...]
    blockers: tuple[Blocker, ...]
    trainable: bool
    loss: float | None
    items: tuple[DuetBatchItem, ...] | None
    gradient: tuple[tuple[tuple[float, ...], ...], ...] | None
    padded_gradients: tuple[tuple[tuple[float, ...], ...], ...] | None
    by_key: dict[PairKey, DuetPairResult] = field(default_factory=dict)

    def pair_for(self, key: PairKey | tuple[str, str]) -> DuetPairResult:
        return self.by_key[pair_key(key)]


def _index_ends(ends: Iterable[WorkerEnd], side: str
                ) -> tuple[tuple[PairKey, ...], dict[PairKey, WorkerEnd]]:
    order: list[PairKey] = []
    indexed: dict[PairKey, WorkerEnd] = {}
    for end in ends:
        if not isinstance(end, WorkerEnd):
            raise InputError(f"{side} batch entries must be WorkerEnd instances")
        key = end.key
        if key in indexed:
            raise InputError(f"duplicate {side} pair identity: {key.recording_id}/{key.version}")
        indexed[key] = end
        order.append(key)
    return tuple(order), indexed


def _normalize_expected(expected: Sequence[PairKey | tuple[str, str]] | None,
                        teacher_map: dict[PairKey, WorkerEnd],
                        student_map: dict[PairKey, WorkerEnd]) -> tuple[PairKey, ...]:
    if expected is None:
        keys = set(teacher_map) | set(student_map)
        return tuple(sorted(keys, key=lambda key: (key.recording_id, key.version)))
    order: list[PairKey] = []
    seen: set[PairKey] = set()
    for raw in expected:
        key = pair_key(raw)
        if key in seen:
            raise InputError(f"duplicate expected pair identity: {key.recording_id}/{key.version}")
        seen.add(key)
        order.append(key)
    return tuple(order)


def plan_duet_batch(teachers: Iterable[WorkerEnd], students: Iterable[WorkerEnd],
                    positions: Sequence[int], *,
                    expected: Sequence[PairKey | tuple[str, str]] | None = None) -> DuetPlan:
    """Bind two independently ordered end lists to pair keys and report progress."""
    positions = coerce_positions(positions)
    teacher_order, teacher_map = _index_ends(tuple(teachers), "teacher")
    student_order, student_map = _index_ends(tuple(students), "student")
    order = _normalize_expected(expected, teacher_map, student_map)
    missing_teacher = tuple(key for key in order if key not in teacher_map)
    missing_student = tuple(key for key in order if key not in student_map)
    paired = len(order) - len(set(missing_teacher) | set(missing_student))
    progress = BatchProgress(len(order), paired, missing_teacher, missing_student)
    return DuetPlan(tuple(positions), order, teacher_order, student_order,
                    teacher_map, student_map, progress)


def _scale_gradient(gradient: Sequence[Sequence[float]], scale: float
                    ) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(value * scale for value in row) for row in gradient)


def _missing_pair_result(key: PairKey, positions: tuple[int, int],
                         missing_teacher: bool, missing_student: bool) -> DuetPairResult:
    if missing_teacher and missing_student:
        status = STATUS_MISSING_BOTH
        teacher_error = student_error = "missing worker end for the pair"
    elif missing_teacher:
        status = STATUS_MISSING_TEACHER
        teacher_error = "teacher end is missing for the pair"
        student_error = None
    else:
        status = STATUS_MISSING_STUDENT
        teacher_error = None
        student_error = "student end is missing for the pair"
    return DuetPairResult(key, positions, status,
                          teacher_error=teacher_error, student_error=student_error)


def evaluate_duet_batch(teachers: Iterable[WorkerEnd] | None = None,
                       students: Iterable[WorkerEnd] | None = None,
                       positions: tuple[int, int] | None = None, *,
                       expected: Sequence[PairKey | tuple[str, str]] | None = None,
                       reduction: str = "mean",
                       plan: DuetPlan | None = None) -> DuetBatchResult:
    """Evaluate a paired batch.

    The batch is publishable (finite equal-weight loss and submittable batch
    gradients) only when the manifest is complete and every pair has a legal
    alignment on both ends with the teacher support contained in the student
    cells.  Otherwise the result carries the precise blockers and ``loss`` and
    ``gradient`` are ``None``.
    """
    if reduction not in ("mean", "sum"):
        raise InputError("reduction mode must be mean or sum")
    if isinstance(teachers, DuetPlan):
        plan = teachers
        teachers = students = positions = None
    if plan is None:
        if teachers is None or students is None or positions is None:
            raise InputError("provide teachers, students and positions or a bound DuetPlan")
        plan = plan_duet_batch(teachers, students, positions, expected=expected)
    positions = plan.positions

    pair_results: list[DuetPairResult] = []
    blockers: list[Blocker] = []
    by_key: dict[PairKey, DuetPairResult] = {}

    for key in plan.order:
        teacher_end = plan.teachers.get(key)
        student_end = plan.students.get(key)
        if teacher_end is None or student_end is None:
            result = _missing_pair_result(
                key, positions, teacher_end is None, student_end is None)
            pair_results.append(result)
            by_key[key] = result
            blockers.append(MissingPairBlocker(key, teacher_end is None, student_end is None))
            continue

        result = evaluate_duet_pair(teacher_end, student_end, positions)
        pair_results.append(result)
        by_key[key] = result
        if result.status == "teacher_unaligned":
            blockers.append(AlignmentBlocker(key, "teacher", result.teacher_error or "NoAlignment"))
        elif result.status == "student_unaligned":
            blockers.append(AlignmentBlocker(key, "student", result.student_error or "NoAlignment"))
        elif result.status == "unsupported_cells":
            blockers.append(SupportBlocker(key, result.unsupported))

    trainable = not blockers
    loss: float | None = None
    items: tuple[DuetBatchItem, ...] | None = None
    batch_gradient: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    padded_gradients: tuple[tuple[tuple[float, ...], ...], ...] | None = None

    if trainable:
        count = len(plan.order)
        scale = 1.0 / count if reduction == "mean" else 1.0
        loss = fsum(result.kl for result in pair_results) * scale
        item_list: list[DuetBatchItem] = []
        gradient_list: list[tuple[tuple[float, ...], ...]] = []
        padded_list: list[tuple[tuple[float, ...], ...]] = []
        for result in pair_results:
            assert result.kl is not None and result.gradient is not None
            assert result.padded_gradient is not None
            gradient = _scale_gradient(result.gradient, scale)
            padded = _scale_gradient(result.padded_gradient, scale)
            item_list.append(DuetBatchItem(result.key, result.kl, gradient, padded))
            gradient_list.append(gradient)
            padded_list.append(padded)
        items = tuple(item_list)
        batch_gradient = tuple(gradient_list)
        padded_gradients = tuple(padded_list)

    return DuetBatchResult(
        positions=positions, reduction=reduction, progress=plan.progress,
        order=plan.order, pairs=tuple(pair_results), blockers=tuple(blockers),
        trainable=trainable, loss=loss, items=items,
        gradient=batch_gradient, padded_gradients=padded_gradients, by_key=by_key,
    )


class DuetBatchBuilder:
    """Incremental two-side registry whose progress is observable before publish."""

    def __init__(self, positions: Sequence[int], *,
                 expected: Sequence[PairKey | tuple[str, str]] | None = None) -> None:
        self.positions = coerce_positions(positions)
        self.expected = expected
        self._teachers: list[WorkerEnd] = []
        self._students: list[WorkerEnd] = []

    def add_teacher(self, end: WorkerEnd) -> None:
        self._teachers.append(end)

    def add_student(self, end: WorkerEnd) -> None:
        self._students.append(end)

    def plan(self) -> DuetPlan:
        return plan_duet_batch(self._teachers, self._students, self.positions,
                               expected=self.expected)

    @property
    def progress(self) -> BatchProgress:
        return self.plan().progress

    def evaluate(self, *, reduction: str = "mean") -> DuetBatchResult:
        return evaluate_duet_batch(plan=self.plan(), reduction=reduction)


# Convenience aliases mirroring the task vocabulary.
plan_duet = plan_duet_batch
evaluate_duet = evaluate_duet_batch
run_duet_batch = evaluate_duet_batch

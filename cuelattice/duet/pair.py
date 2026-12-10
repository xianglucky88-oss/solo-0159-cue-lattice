"""Evaluate one teacher/student pair under its own legal alignment."""
from dataclasses import dataclass

from ..errors import NoAlignment
from .end import PairKey, WorkerEnd, pair_key
from .gradient import student_pair_gradient
from .joint import (
    JointStartDistribution,
    coerce_positions,
    distribution_from_dp,
    run_joint_dp,
    validate_positions,
)
from .kl import UnsupportedCell, assess_time_cells


STATUS_READY = "ready"
STATUS_TEACHER_UNALIGNED = "teacher_unaligned"
STATUS_STUDENT_UNALIGNED = "student_unaligned"
STATUS_UNSUPPORTED = "unsupported_cells"
STATUS_MISSING_TEACHER = "missing_teacher"
STATUS_MISSING_STUDENT = "missing_student"
STATUS_MISSING_BOTH = "missing_both"


@dataclass(frozen=True, slots=True)
class DuetPairResult:
    """All requested artifacts for one paired recording/version."""

    key: PairKey
    positions: tuple[int, int]
    status: str
    teacher: JointStartDistribution | None = None
    student: JointStartDistribution | None = None
    teacher_error: str | None = None
    student_error: str | None = None
    kl: float | None = None
    unsupported: tuple[UnsupportedCell, ...] = ()
    # Unscaled derivative of the per-recording KL wrt student valid logits.
    gradient: tuple[tuple[float, ...], ...] | None = None
    # Same derivative restored to the student's original score tensor shape.
    padded_gradient: tuple[tuple[float, ...], ...] | None = None

    @property
    def trainable(self) -> bool:
        return self.status == STATUS_READY


def _alignment_error(end: WorkerEnd, positions: tuple[int, int]
                     ) -> tuple[JointStartDistribution | None, str | None, object]:
    try:
        dp = run_joint_dp(end, positions)
    except NoAlignment as error:
        return None, f"{type(error).__name__}: {error}", None
    distribution = distribution_from_dp(dp, role=end.role)
    return distribution, None, dp


def evaluate_duet_pair(teacher: WorkerEnd, student: WorkerEnd,
                       positions: tuple[int, int], *,
                       compute_gradient: bool = True) -> DuetPairResult:
    """Compute joint start distributions, teacher->student KL and gradient.

    Domain failures (no legal alignment on an end, teacher mass on cells the
    student cannot support) are reported on the result instead of raised.  Input
    shape/value violations still raise :class:`InputError`.
    """
    if not isinstance(teacher, WorkerEnd) or not isinstance(student, WorkerEnd):
        raise TypeError("evaluate_duet_pair expects WorkerEnd instances")
    positions = coerce_positions(positions)
    validate_positions(len(teacher.target), positions)
    if teacher.target != student.target:
        from ..errors import InputError

        raise InputError(
            "paired teacher and student must describe the same manuscript target"
        )
    validate_positions(len(student.target), positions)
    key = teacher.key if teacher.key == student.key else pair_key(
        (teacher.recording_id, teacher.version))

    teacher_dist, teacher_error, teacher_dp = _alignment_error(teacher, positions)
    if teacher_error is not None:
        return DuetPairResult(key, positions, STATUS_TEACHER_UNALIGNED,
                              teacher_error=teacher_error)

    student_dist, student_error, student_dp = _alignment_error(student, positions)
    if student_error is not None:
        return DuetPairResult(key, positions, STATUS_STUDENT_UNALIGNED,
                              teacher=teacher_dist, student_error=student_error)

    assert teacher_dist is not None and student_dist is not None
    kl_value, unsupported = assess_time_cells(teacher_dist, student_dist)
    if unsupported:
        return DuetPairResult(key, positions, STATUS_UNSUPPORTED,
                              teacher=teacher_dist, student=student_dist,
                              unsupported=unsupported)

    gradient = None
    padded_gradient = None
    if compute_gradient:
        gradient = student_pair_gradient(student_dp, teacher_dist)
        padded_gradient = student.padded_gradient(gradient)

    return DuetPairResult(key, positions, STATUS_READY,
                          teacher=teacher_dist, student=student_dist,
                          kl=kl_value, unsupported=(),
                          gradient=gradient, padded_gradient=padded_gradient)


# Descriptive aliases for callers that prefer the task vocabulary.
assess_duet_pair = evaluate_duet_pair
pair_joint_start_distributions = evaluate_duet_pair
teacher_student_pair = evaluate_duet_pair

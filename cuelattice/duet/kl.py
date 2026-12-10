"""Merge each end's frame-pair cells onto the shared nanosecond clock and KL."""
from dataclasses import dataclass
from math import exp, fsum

from ..logarithms import ZERO
from .joint import JointStartDistribution


@dataclass(frozen=True, slots=True)
class UnsupportedCell:
    """A teacher time-pair cell carrying mass that the student lacks."""

    recording_id: str
    version: str
    time_cell: tuple[int, int]
    teacher_probability: float
    teacher_log_probability: float


def assess_time_cells(teacher: JointStartDistribution,
                      student: JointStartDistribution
                      ) -> tuple[float | None, tuple[UnsupportedCell, ...]]:
    """Return ``(KL(teacher||student), unsupported teacher cells)``.

    Cells are pairs of integer-nanosecond start times on the shared recording
    clock.  A teacher key absent from the student's merged time distribution is
    an unsupported cell; in that case the KL is not published (``None``).
    """
    unsupported: list[UnsupportedCell] = []
    for time_key, teacher_log_probability in teacher.time_log.items():
        if student.time_log.get(time_key, ZERO) == ZERO:
            unsupported.append(UnsupportedCell(
                teacher.recording_id, teacher.version, time_key,
                exp(teacher_log_probability), teacher_log_probability,
            ))
    if unsupported:
        return None, tuple(unsupported)

    terms = []
    for time_key, teacher_log in teacher.time_log.items():
        student_log = student.time_log[time_key]
        teacher_probability = exp(teacher_log)
        terms.append(teacher_probability * (teacher_log - student_log))
    kl_value = fsum(terms)
    # Roundoff can make the mathematically non-negative KL a tiny negative.
    if kl_value < 0.0:
        if kl_value > -1e-10:
            kl_value = 0.0
    return kl_value, tuple(unsupported)

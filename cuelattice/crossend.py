"""Alias module for the teacher/student cross-end joint-start API.

The canonical implementation lives in :mod:`cuelattice.duet`; this module
offers the short ``cuelattice.crossend`` import path used by callers that
think of the feature as cross-end pairing.
"""
from .duet import *  # noqa: F401,F403
from .duet import (
    BatchProgress,
    ClockSegment,
    DuetBatchBuilder,
    DuetBatchItem,
    DuetBatchResult,
    DuetPairResult,
    DuetPlan,
    JointCell,
    JointStartDistribution,
    PairKey,
    TimeWindow,
    UnsupportedCell,
    WorkerEnd,
    assess_time_cells,
    evaluate_duet_batch,
    evaluate_duet_pair,
    joint_start_distribution,
    plan_duet_batch,
    student_pair_gradient,
)

__all__ = [
    "BatchProgress", "ClockSegment", "DuetBatchBuilder", "DuetBatchItem",
    "DuetBatchResult", "DuetPairResult", "DuetPlan", "JointCell",
    "JointStartDistribution", "PairKey", "TimeWindow", "UnsupportedCell", "WorkerEnd",
    "assess_time_cells", "evaluate_duet_batch", "evaluate_duet_pair",
    "joint_start_distribution", "plan_duet_batch", "student_pair_gradient",
]

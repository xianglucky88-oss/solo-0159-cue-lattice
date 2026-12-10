"""Teacher/student paired joint-start training on a shared nanosecond clock.

The package pairs two alignment worker ends by ``(recording_id, manuscript
version)``, computes each end's joint start distribution of two transcription
positions under its own frame scores and constraint windows, measures
``KL(teacher || student)`` over shared integer-nanosecond time cells, and
returns the exact batch-loss gradient with respect to the student's original
valid frame logits.
"""
from .batch import (
    Blocker,
    BatchProgress,
    DuetBatchBuilder,
    DuetBatchItem,
    DuetBatchResult,
    DuetPlan,
    AlignmentBlocker,
    MissingPairBlocker,
    SupportBlocker,
    evaluate_duet_batch,
    evaluate_duet,
    plan_duet_batch,
    plan_duet,
    run_duet_batch,
)
from .clock import ClockSegment, TimeWindow, band_index
from .end import PairKey, WorkerEnd, pair_key
from .gradient import student_pair_gradient
from .joint import (
    JointCell,
    JointStartDistribution,
    joint_start_distribution,
)
from .kl import UnsupportedCell, assess_time_cells
from .pair import (
    DuetPairResult,
    evaluate_duet_pair,
    assess_duet_pair,
    pair_joint_start_distributions,
    teacher_student_pair,
)
from .reference import brute_joint_cells, brute_time_distribution

# --- naming aliases -------------------------------------------------------
CrossEnd = WorkerEnd
ClockEnd = WorkerEnd
EndFrameGrid = WorkerEnd
DuetEnd = WorkerEnd
EndInput = WorkerEnd
Worker = WorkerEnd
AlignmentWorker = WorkerEnd
PairProgress = BatchProgress
PairBatchResult = DuetBatchResult
PairOutcome = DuetPairResult
CrossPairResult = DuetPairResult

cross_joint_start_distribution = joint_start_distribution
pair_joint_start = joint_start_distribution
joint_starts = joint_start_distribution
joint_onset_distribution = joint_start_distribution
kl_teacher_student = assess_time_cells
relative_entropy_teacher_student = assess_time_cells
evaluate_cross_pair = evaluate_duet_pair
cross_align_pair = evaluate_duet_pair
evaluate_cross_batch = evaluate_duet_batch
cross_batch = evaluate_duet_batch
pair_batch = evaluate_duet_batch
pair_ends = plan_duet_batch
pair_recordings = plan_duet_batch
plan_cross_batch = plan_duet_batch
cross_batch_plan = plan_duet_batch

__all__ = [
    "AlignmentBlocker", "BatchProgress", "Blocker", "ClockSegment", "ClockEnd",
    "CrossEnd", "CrossPairResult", "DuetBatchBuilder", "DuetBatchItem",
    "DuetBatchResult", "DuetPairResult", "DuetPlan", "DuetEnd", "EndFrameGrid", "EndInput",
    "JointCell", "JointStartDistribution", "MissingPairBlocker", "PairKey",
    "PairOutcome", "PairProgress", "PairBatchResult", "SupportBlocker",
    "TimeWindow", "UnsupportedCell", "Worker", "WorkerEnd", "AlignmentWorker",
    "assess_duet_pair", "assess_time_cells", "band_index", "brute_joint_cells",
    "brute_time_distribution", "cross_align_pair", "cross_joint_start_distribution",
    "cross_batch", "cross_batch_plan", "evaluate_duet", "evaluate_duet_batch",
    "evaluate_duet_pair", "evaluate_cross_batch", "evaluate_cross_pair",
    "joint_start_distribution", "joint_starts", "joint_onset_distribution",
    "kl_teacher_student", "relative_entropy_teacher_student",
    "pair_joint_start", "pair_joint_start_distributions", "pair_batch",
    "pair_ends", "pair_recordings", "pair_key", "plan_duet", "plan_duet_batch",
    "plan_cross_batch", "run_duet_batch", "student_pair_gradient",
    "teacher_student_pair",
]

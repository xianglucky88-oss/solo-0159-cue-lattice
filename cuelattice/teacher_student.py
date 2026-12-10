"""Teacher/student alias module for the paired joint-start training API."""
from .duet import *  # noqa: F401,F403
from .duet import (  # noqa: F401
    BatchProgress, ClockSegment, DuetBatchBuilder, DuetBatchItem, DuetBatchResult,
    DuetPairResult, DuetPlan, JointCell, JointStartDistribution, PairKey,
    TimeWindow, UnsupportedCell, WorkerEnd, assess_time_cells, evaluate_duet_batch,
    evaluate_duet_pair, joint_start_distribution, plan_duet_batch,
    student_pair_gradient,
)

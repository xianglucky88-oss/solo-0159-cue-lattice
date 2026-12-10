"""Two-position joint-start extension of :mod:`cuelattice.timing`.

This is an alias module for the canonical implementation in
:mod:`cuelattice.duet`.
"""
from ..duet import *  # noqa: F401,F403
from ..duet import (  # noqa: F401
    ClockSegment, TimeWindow, WorkerEnd, JointStartDistribution, DuetPairResult,
    DuetBatchResult, PairKey, evaluate_duet_pair, evaluate_duet_batch,
    joint_start_distribution, plan_duet_batch,
)

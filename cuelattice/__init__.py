"""Bounded, dependency-free CTC alignment and training diagnostics."""
from .alignment import Alignment, align
from .analysis import Analysis, analyze
from .audit import OccurrenceEvidence, occurrence_evidence
from .batch import evaluate_batch, evaluate_padded
from .batch_result import BatchItem, BatchResult
from .budget import Budget
from .collapse import collapse
from .comparison import WindowComparison, compare_windows
from .differential import finite_difference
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
    evaluate_duet_batch,
    evaluate_duet_pair,
    joint_start_distribution,
    plan_duet_batch,
)
from .errors import BudgetExceeded, InputError, NoAlignment
from .input_batch import PaddedSample
from .loss import score
from .oracle import OracleResult, enumerate_paths
from .plan import BatchPlan, plan_batch
from .segments import Segment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "BatchProgress",
    "Budget", "BudgetExceeded", "ClockSegment", "DuetBatchBuilder", "DuetBatchItem",
    "DuetBatchResult", "DuetPairResult", "DuetPlan", "InputError", "JointCell",
    "JointStartDistribution", "NoAlignment", "OccurrenceEvidence", "OracleResult",
    "PaddedSample", "PairKey", "Segment", "TimeWindow", "UnsupportedCell", "Utterance",
    "Vocabulary", "Window", "WindowComparison", "WorkerEnd", "align", "analyze",
    "collapse", "compare_windows", "enumerate_paths", "evaluate_batch",
    "evaluate_duet_batch", "evaluate_duet_pair", "evaluate_padded", "finite_difference",
    "joint_start_distribution", "occurrence_evidence", "plan_batch", "plan_duet_batch",
    "score",
]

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
from .errors import BudgetExceeded, InputError, NoAlignment, NoCommonExplanation
from .input_batch import PaddedSample
from .loss import score
from .oracle import OracleResult, enumerate_paths
from .plan import BatchPlan, plan_batch
from .recording import (
    Clip,
    OverlapSegment,
    Recording,
    RecordingAnalysis,
    RecordingBatch,
    RecordingBatchItem,
    RecordingBatchResult,
    RecordingClip,
    RecordingItem,
    RecordingResult,
    RecordingSegment,
    SegmentGradient,
    analyze_recording,
    coerce_recording,
    coerce_segment,
    evaluate_recordings,
    evaluate_recording_batch,
    evaluate_recording_loss,
    evaluate_recording_segments,
    evaluate_segments,
    joint_overlap_loss,
    joint_recording,
    joint_recording_loss,
    recording_loss,
)
from .segments import Segment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "Budget",
    "BudgetExceeded", "Clip", "InputError", "NoAlignment", "NoCommonExplanation",
    "OccurrenceEvidence", "OracleResult", "OverlapSegment", "PaddedSample",
    "Recording", "RecordingAnalysis", "RecordingBatch", "RecordingBatchItem",
    "RecordingBatchResult", "RecordingClip", "RecordingItem", "RecordingResult",
    "RecordingSegment", "Segment", "SegmentGradient", "Utterance", "Vocabulary",
    "Window", "WindowComparison", "align", "analyze", "analyze_recording",
    "coerce_recording", "coerce_segment", "collapse", "compare_windows",
    "enumerate_paths", "evaluate_batch", "evaluate_padded", "evaluate_recordings",
    "evaluate_recording_batch", "evaluate_recording_loss",
    "evaluate_recording_segments", "evaluate_segments", "finite_difference",
    "joint_overlap_loss", "joint_recording", "joint_recording_loss",
    "occurrence_evidence", "plan_batch", "recording_loss", "score",
]

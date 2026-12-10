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
from .errors import BudgetExceeded, InputError, NoAlignment
from .input_batch import PaddedSample
from .loss import score
from .oracle import OracleResult, enumerate_paths
from .plan import BatchPlan, plan_batch
from .segments import Segment
from .speaker_prior import (
    BatchRecordingDeclaration,
    IncompleteSpeakerBatch,
    SpeakerBatchDeclaration,
    SpeakerPriorBatch,
    SpeakerPriorBatchBuilder,
    SpeakerPriorBatchItem,
    SpeakerPriorBatchResult,
    SpeakerPriorCorrection,
    SpeakerPriorCalculator,
    SpeakerPriorError,
    SpeakerPriorEvaluator,
    SpeakerPriorNotEstimable,
    SpeakerPriorStationReport,
    SpeakerReferenceStatistics,
    SpeakerRecording,
    StationScoreBundle,
    coerce_speaker_recording,
    compute_speaker_prior_batch,
    correct_speaker_prior_batch,
    evaluate_declared_speaker_batch,
    evaluate_speaker_corrected_batch,
    evaluate_speaker_prior_batch,
    reference_statistics,
    run_speaker_prior_batch,
    speaker_prior_batch,
)
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "Budget",
    "BatchRecordingDeclaration", "BudgetExceeded", "InputError", "IncompleteSpeakerBatch",
    "NoAlignment", "OccurrenceEvidence", "OracleResult",
    "PaddedSample", "Segment", "SpeakerBatchDeclaration", "SpeakerPriorBatch",
    "SpeakerPriorBatchBuilder", "SpeakerPriorBatchItem", "SpeakerPriorBatchResult",
    "SpeakerPriorCorrection", "SpeakerPriorCalculator", "SpeakerPriorError",
    "SpeakerPriorEvaluator", "SpeakerPriorNotEstimable", "SpeakerPriorStationReport",
    "SpeakerReferenceStatistics", "SpeakerRecording", "StationScoreBundle", "Utterance",
    "Vocabulary", "Window", "WindowComparison", "align", "analyze",
    "coerce_speaker_recording", "collapse", "compare_windows", "compute_speaker_prior_batch",
    "correct_speaker_prior_batch", "enumerate_paths", "evaluate_batch",
    "evaluate_declared_speaker_batch", "evaluate_padded", "evaluate_speaker_corrected_batch",
    "evaluate_speaker_prior_batch", "finite_difference", "occurrence_evidence", "plan_batch",
    "reference_statistics", "run_speaker_prior_batch", "score", "speaker_prior_batch",
]

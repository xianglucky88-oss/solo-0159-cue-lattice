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
from .pairing import (
    EndpointReport,
    Manuscript,
    PairingBatch,
    PairingBatchResult,
    PairingInfeasible,
    PairingReport,
    PairingResult,
    Recording,
    RecordingGradient,
    analyze_pairing,
    evaluate_pairing,
    evaluate_pairing_batch,
    pair_batch,
    pair_recordings,
    pairing_report,
    solve_pairing,
)
from .plan import BatchPlan, plan_batch
from .segments import Segment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "Budget",
    "BudgetExceeded", "InputError", "NoAlignment", "OccurrenceEvidence", "OracleResult",
    "PaddedSample", "Segment", "Utterance", "Vocabulary", "Window", "WindowComparison",
    "EndpointReport", "Manuscript", "PairingBatch", "PairingBatchResult",
    "PairingInfeasible", "PairingReport", "PairingResult", "Recording",
    "RecordingGradient",
    "align", "analyze", "analyze_pairing", "collapse", "compare_windows", "enumerate_paths",
    "evaluate_batch", "evaluate_pairing", "evaluate_pairing_batch", "evaluate_padded",
    "finite_difference", "occurrence_evidence", "pair_batch", "pair_recordings", "pairing_report",
    "plan_batch", "score", "solve_pairing",
]

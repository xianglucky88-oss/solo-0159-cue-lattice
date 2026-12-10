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
from .routing import (
    ChannelBundle, ChannelDeclaration, ChannelRouting, ChannelsNotReady,
    NoCompleteRoute, RouteRecording, RoutingAnalysis, RoutingBatchError,
    RoutingBatchItem, RoutingBatchResult, RoutingError, RoutingRequest,
    RoutingFailure, StationBatchGradient, StationReport, StationSlotGradient,
    TranscriptNoSolution, analyze_routing, build_recording, enumerate_routing_routes,
    evaluate_routing_batch, routing_oracle, score_routing, solve_routing_request,
)
from .segments import Segment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "Budget",
    "BudgetExceeded", "InputError", "NoAlignment", "OccurrenceEvidence", "OracleResult",
    "PaddedSample", "Segment", "Utterance", "Vocabulary", "Window", "WindowComparison",
    "align", "analyze", "collapse", "compare_windows", "enumerate_paths", "evaluate_batch",
    "evaluate_padded", "finite_difference", "occurrence_evidence", "plan_batch", "score",
    # Multi-channel route compliance
    "ChannelBundle", "ChannelDeclaration", "ChannelRouting", "ChannelsNotReady",
    "NoCompleteRoute", "RouteRecording", "RoutingAnalysis", "RoutingBatchError",
    "RoutingBatchItem", "RoutingBatchResult", "RoutingError", "RoutingRequest",
    "RoutingFailure", "StationBatchGradient", "StationReport", "StationSlotGradient",
    "TranscriptNoSolution", "analyze_routing", "build_recording",
    "enumerate_routing_routes", "evaluate_routing_batch", "routing_oracle",
    "score_routing", "solve_routing_request",
]

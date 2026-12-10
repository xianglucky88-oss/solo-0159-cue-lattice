"""Multi-channel route-compliant CTC alignment and batch training gradients.

A recording provides the complete source-frame axis, the channels available at
every frame, a whole-segment switch cap, the transcript with optional per
occurrence windows and each channel's raw frame scores at its owning endpoint.
Every frame selects exactly one available channel; switching channels between
adjacent frames consumes one unit of the cap.  All routing-feasible complete
selections share the uniform route prior; the CTC lattice (including repeated
labels and the shared folding across channel switches) weights each route by
its transcript likelihood under the route's selected frame scores.

The main entry points are :func:`analyze_routing` and
:func:`evaluate_routing_batch`; the request/arrival layer is
:class:`RoutingBatchIngest` / :func:`solve_routing_request`; the independent
brute-force reference is :func:`routing_oracle`.
"""
from .batch import analyze_routing, evaluate_routing_batch, score_routing
from .cli import main as routing_cli_main
from .dp import DpOutcome, run_dp
from .errors import (
    ChannelVersionRef, ChannelsNotReady, NoCompleteRoute, RoutingBatchError,
    RoutingError, RoutingFailure, TranscriptNoSolution,
)
from .ingest import RoutingBatchIngest, ingest_reports, solve_routing_request
from .jsonio import parse_payload, run_payload
from .oracle import RoutingOracleResult, enumerate_routing_routes, iter_route_indices, routing_oracle
from .prepare import Prepared, count_routes, prepare_routing
from .recording import RouteRecording, build_recording
from .types import (
    ChannelBundle, ChannelDeclaration, ChannelRouting, RecordingRequest,
    RoutingAnalysis, RoutingBatchItem, RoutingBatchResult, RoutingRequest,
    StationBatchGradient, StationReport, StationSlotGradient,
)

# Descriptive aliases for callers that prefer the task vocabulary.
analyze_multi_channel = analyze_routing
route_recording = analyze_routing
solve_routing = analyze_routing
analyze_recording = analyze_routing
compute_routing = analyze_routing
routing_analysis = analyze_routing
evaluate_routes = evaluate_routing_batch
route_batch = evaluate_routing_batch
analyze_routing_batch = evaluate_routing_batch
run_routing_batch = evaluate_routing_batch
solve_batch = evaluate_routing_batch
evaluate_routing_request = solve_routing_request
run_routing_request = solve_routing_request


def solve_payload(payload) -> dict:
    """Parse a JSON-like request (str/bytes/dict), solve and return a plain dict."""
    return run_payload(payload).to_dict()


NoRoute = NoCompleteRoute
RouteInfeasible = NoCompleteRoute
NoTranscriptSolution = TranscriptNoSolution
TranscriptUnsolved = TranscriptNoSolution
IncompleteChannelArrival = ChannelsNotReady
RequestIncomplete = ChannelsNotReady
RoutingBatchFailure = RoutingBatchError
MultiChannelRecording = RouteRecording
ChannelScoreBundle = ChannelBundle
RoutingRequestBatch = RoutingRequest
RoutingResult = RoutingAnalysis
RouteResult = RoutingAnalysis
BatchRoutingResult = RoutingBatchResult

__all__ = [
    # core entries
    "analyze_routing", "analyze_multi_channel", "route_recording", "solve_routing",
    "analyze_recording", "compute_routing", "routing_analysis",
    "score_routing", "evaluate_routing_batch", "evaluate_routes", "route_batch",
    "analyze_routing_batch", "run_routing_batch", "solve_batch",
    "solve_routing_request", "evaluate_routing_request", "run_routing_request",
    "ingest_reports", "solve_payload",
    "routing_cli_main", "run_payload", "parse_payload",
    # types
    "RouteRecording", "MultiChannelRecording", "build_recording",
    "ChannelBundle", "ChannelScoreBundle", "ChannelDeclaration", "ChannelRouting",
    "RecordingRequest", "RoutingRequest", "RoutingRequestBatch", "StationReport",
    "RoutingAnalysis", "RoutingResult", "RouteResult",
    "RoutingBatchItem", "RoutingBatchResult", "BatchRoutingResult",
    "StationSlotGradient", "StationBatchGradient",
    "RoutingBatchIngest", "ChannelVersionRef", "RoutingFailure",
    # errors
    "RoutingError", "NoCompleteRoute", "NoRoute", "RouteInfeasible",
    "TranscriptNoSolution", "NoTranscriptSolution", "TranscriptUnsolved",
    "ChannelsNotReady", "IncompleteChannelArrival", "RequestIncomplete",
    "RoutingBatchError", "RoutingBatchFailure",
    # internals / reference
    "Prepared", "prepare_routing", "count_routes", "DpOutcome", "run_dp",
    "RoutingOracleResult", "routing_oracle", "enumerate_routing_routes",
    "iter_route_indices",
]

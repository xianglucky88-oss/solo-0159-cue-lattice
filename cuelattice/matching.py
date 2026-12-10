"""Compatibility alias module for :mod:`cuelattice.pairing`.

The pairing batch layer is implemented in :mod:`cuelattice.pairing`; this
module re-exports its public surface under the assignment/matching naming.
"""

from .pairing import (
    CellEvidence,
    EndpointReport,
    Manuscript,
    PairingBatch,
    PairingInfeasible,
    PairingReport,
    PairingResult,
    Recording,
    RecordingGradient,
    analyze_pairing,
    cell_evidence,
    evaluate_pairing,
    normalize_offsets,
    pair_batch,
    pair_recordings,
    pairing_report,
    run_pairing_batch,
    solve_pairing,
    solve_pairing_batch,
)

__all__ = [
    "CellEvidence", "EndpointReport", "Manuscript", "PairingBatch",
    "PairingInfeasible", "PairingReport", "PairingResult", "Recording",
    "RecordingGradient", "analyze_pairing", "cell_evidence", "evaluate_pairing",
    "normalize_offsets", "pair_batch", "pair_recordings", "pairing_report",
    "run_pairing_batch", "solve_pairing", "solve_pairing_batch",
]

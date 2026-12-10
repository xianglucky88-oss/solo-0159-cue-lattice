"""Batch-constrained CTC training with one global blank-frame total.

Each recording keeps its own frame scores, target labels and per-position time
windows.  Quality control only fixes the total number of CTC blank frames over
the *whole* batch, so a worker summarizes one utterance as a polynomial in the
blank count whose coefficient at ``b`` is the total path weight using exactly
``b`` blank frames.  Coordinators combine those polynomials; gradients are
always derived on the worker that owns the raw frame rows.
"""
from .coordinator import (
    BlankTotalBatchResult,
    BlankTotalItem,
    combine_messages,
    evaluate_blank_total,
    evaluate_blank_total_partition,
    merge_partitions,
)
from .local import BlankTotalWorker, LocalBlankTotal, blank_total_worker
from .messages import BlankCountError, BlankTotalMessage
from .polynomial import convolve, convolve_many, merge_messages

__all__ = [
    "BlankCountError",
    "BlankTotalBatchResult",
    "BlankTotalItem",
    "BlankTotalMessage",
    "BlankTotalWorker",
    "LocalBlankTotal",
    "blank_total_worker",
    "combine_messages",
    "convolve",
    "convolve_many",
    "evaluate_blank_total",
    "evaluate_blank_total_partition",
    "merge_messages",
    "merge_partitions",
]

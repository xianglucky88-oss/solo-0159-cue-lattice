"""Sparse training APIs with explicit work and reachability budgets."""
from .analysis import PackedAnalysis, PackedRow, analyze_packed
from .batch import PackedBatchPlan, plan_packed_batch, run_packed_batch

__all__ = ["PackedAnalysis", "PackedBatchPlan", "PackedRow", "analyze_packed", "plan_packed_batch", "run_packed_batch"]

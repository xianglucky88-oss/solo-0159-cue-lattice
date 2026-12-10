"""Compatibility module: sentence-rule quality-inspection public API.

The canonical implementation lives in :mod:`cuelattice.ruleqc`; this module
re-exports the full public surface under the short ``cuelattice.rules`` name
for callers and tests that import it directly.
"""
from .ruleqc import *  # noqa: F401,F403
from .ruleqc import (  # noqa: F401
    ComplianceAnalysis,
    RuleAcceptance,
    RuleBatchResult,
    RuleGraph,
    RuleRef,
    RuleRegistry,
    RuleReport,
    VersionedRule,
    evaluate_rule_batch,
    evaluate_rule_recording,
    query_missing,
)
from .ruleqc.batch import evaluate_rule_batch as evaluate_rules_batch
from .ruleqc.graph import RuleGraph as RuleGraphDFA

__all__ = [name for name in dir() if not name.startswith("_")]

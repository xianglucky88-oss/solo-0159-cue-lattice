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
from .errors import (
    BudgetExceeded,
    InputError,
    NoAlignment,
    NoCompliantPath,
    RuleBatchInfeasible,
    RuleConflictError,
    RuleQCError,
    RulesIncomplete,
)
from .input_batch import PaddedSample
from .loss import score
from .oracle import OracleResult, enumerate_paths
from .plan import BatchPlan, plan_batch
from .ruleqc import (
    ComplianceAnalysis,
    KeywordWindow,
    MissingRule,
    OracleRuleQC,
    OutdatedRule,
    PaddedRuleRecording,
    RegistryReport,
    Rule,
    RuleAcceptance,
    RuleBatchResult,
    RuleGraph,
    RuleRegistry,
    RuleRef,
    RuleRecording,
    RuleReport,
    SubmissionOutcome,
    VersionedRule,
    analyze_compliance,
    check_rule_completeness,
    evaluate_rule_batch,
    evaluate_rule_padded,
    evaluate_rule_recording,
    oracle_rule_qc,
    query_missing,
)
from .ruleqc import *  # noqa: F401,F403  (naming aliases: RuleDFA, RuleStore, ...)
from .segments import Segment
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window

__all__ = [
    "Alignment", "Analysis", "BatchItem", "BatchPlan", "BatchResult", "Budget",
    "BudgetExceeded", "InputError", "NoAlignment", "NoCompliantPath",
    "OccurrenceEvidence", "OracleResult", "PaddedSample", "Segment", "Utterance",
    "Vocabulary", "Window", "WindowComparison",
    "align", "analyze", "collapse", "compare_windows", "enumerate_paths",
    "evaluate_batch", "evaluate_padded", "finite_difference", "occurrence_evidence",
    "plan_batch", "score",
    # Rule-graph QC subsystem
    "ComplianceAnalysis", "KeywordWindow", "MissingRule", "OracleRuleQC",
    "OutdatedRule", "PaddedRuleRecording", "RegistryReport", "Rule",
    "RuleAcceptance", "RuleBatchResult", "RuleConflictError", "RuleGraph",
    "RuleQCError", "RuleBatchInfeasible", "RulesIncomplete", "RuleRegistry",
    "RuleRef", "RuleRecording", "RuleReport", "SubmissionOutcome", "VersionedRule",
    "analyze_compliance", "check_rule_completeness", "evaluate_rule_batch",
    "evaluate_rule_padded", "evaluate_rule_recording", "oracle_rule_qc",
    "query_missing",
]

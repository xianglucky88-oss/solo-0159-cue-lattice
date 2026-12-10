"""Sentence-pattern rule graphs and keyword-window quality inspection.

This subpackage adds rule-only recordings to the CTC lattice library:

* :class:`RuleGraph` is a deterministic finite-state graph over the CTC
  collapsed non-blank label sequence; unknown transitions reject the rule.
* :class:`KeywordWindow` defines the half-open frame interval in which a
  maximal keyword run must lie to form a witness.
* :class:`RuleRegistry` maintains station-scoped, versioned rule identities
  with duplicate de-duplication and conflict/old-version reporting.
* :func:`evaluate_rule_batch` reports per-recording compliance probability and
  conditional per-rule acceptance probabilities, the equal-weight batch NLL and
  exact per-frame logits gradients.

The compliance event is the union of the applicable rule languages
intersected with the keyword witness event, so splitting or replacing rules
while keeping the language union fixed changes only the per-rule reports.
"""
from __future__ import annotations

from ..errors import (
    NoAlignment,
    NoCompliantPath,
    RuleBatchInfeasible,
    RuleConflictError,
    RuleQCError,
    RulesIncomplete,
)
from .batch import (
    RuleAcceptance,
    RuleBatchResult,
    RuleReport,
    assess_recording,
    analyze_rule_recording,
    check_rule_completeness,
    compliance_analysis_report,
    compliance_batch,
    evaluate_rule_batch,
    evaluate_rule_padded,
    evaluate_rule_recording,
    evaluate_rule_quality,
    evaluate_rule_quality_batch,
    evaluate_rules,
    missing_rules,
    query_missing,
    resolve_recording_rules,
    rule_batch,
    rule_batch_loss,
    rule_compliance,
    rule_qc_batch,
    run_rule_batch,
    run_rule_qc,
    train_rule_batch,
    assess_rule_batch,
)
from .engine import ComplianceAnalysis, analyze_compliance
from .graph import (
    CompiledGraph,
    RuleGraph,
    build_rule_graph,
    compile_rule_graph,
)
from .oracle import OracleRuleQC, oracle_rule_qc
from .recording import (
    ComplianceRecording,
    KeywordRecording,
    PaddedRuleRecording,
    PaddedQualityRecording,
    PassphraseRecording,
    QualityRecording,
    RuleRecording,
    RuleUtterance,
)
from .registry import (
    DEFAULT_STATION,
    MissingRule,
    OutdatedRule,
    RegistryReport,
    Rule,
    RuleDefinition,
    RuleRef,
    RuleRegistry,
    RuleSubmission,
    SubmissionOutcome,
    VersionedRule,
    canon_version,
    check_complete,
)
from .service import (
    RuleQCService,
    RuleQcService,
    RuleQualityService,
    RuleSession,
    RuleTrainer,
    StationRuleService,
)
from .witness import (
    KeywordSpan,
    KeywordWindow,
    TimeWindow,
    WitnessWindow,
    coerce_window,
    coerce_windows,
    iter_keyword_runs,
    keyword_index,
    segment_is_witness,
)

# Extra naming aliases for the central graph/engine/batch entry points.
RuleDFA = RuleGraph
RuleAutomaton = RuleGraph
RuleMachine = RuleGraph
RuleStore = RuleRegistry
RuleCatalog = RuleRegistry
RuleBook = RuleRegistry
RuleManager = RuleRegistry
StationRuleRegistry = RuleRegistry
RuleQualityRegistry = RuleRegistry
ComplianceResult = ComplianceAnalysis
RuleCompliance = ComplianceAnalysis
RuleQcResult = RuleBatchResult
RuleQCResult = RuleBatchResult
RuleEvaluation = RuleReport
RuleQualityReport = RuleReport
ComplianceReport = RuleReport
RuleBatch = RuleBatchResult
RuleQCBatch = RuleBatchResult
RuleQC = evaluate_rule_batch
rule_qc = evaluate_rule_batch
evaluate_rule_qc = evaluate_rule_batch
qc_batch = evaluate_rule_batch
evaluate_compliance = evaluate_rule_batch
evaluate = evaluate_rule_batch
run = evaluate_rule_batch
run_rule_quality = evaluate_rule_batch
compliance_analysis = analyze_compliance
rule_graph_score = analyze_compliance

__all__ = [
    # errors
    "NoAlignment", "NoCompliantPath", "RuleBatchInfeasible", "RuleConflictError",
    "RuleQCError", "RulesIncomplete",
    # graph
    "RuleGraph", "RuleDFA", "RuleAutomaton", "RuleMachine", "CompiledGraph",
    "build_rule_graph", "compile_rule_graph",
    # witness
    "KeywordWindow", "TimeWindow", "KeywordSpan", "WitnessWindow",
    "coerce_window", "coerce_windows", "iter_keyword_runs", "keyword_index",
    "segment_is_witness",
    # registry / lineage
    "RuleRef", "VersionedRule", "Rule", "RuleDefinition", "RuleSubmission",
    "RuleRegistry", "RuleStore", "RuleCatalog", "RuleBook", "RuleManager",
    "StationRuleRegistry", "RuleQualityRegistry", "SubmissionOutcome",
    "RegistryReport", "MissingRule", "OutdatedRule", "DEFAULT_STATION",
    "canon_version", "check_complete",
    # service facade
    "RuleQualityService", "RuleQCService", "RuleQcService", "RuleSession",
    "RuleTrainer", "StationRuleService",
    # recordings
    "RuleRecording", "QualityRecording", "RuleUtterance", "ComplianceRecording",
    "PassphraseRecording", "KeywordRecording", "PaddedRuleRecording",
    "PaddedQualityRecording",
    # engine / results
    "ComplianceAnalysis", "ComplianceResult", "RuleCompliance", "analyze_compliance",
    "OracleRuleQC", "oracle_rule_qc",
    "RuleAcceptance", "RuleReport", "RuleEvaluation", "RuleQualityReport",
    "ComplianceReport", "RuleBatchResult", "RuleQcResult", "RuleQCResult",
    "RuleBatch", "RuleQCBatch",
    # entry points
    "evaluate_rule_recording", "analyze_rule_recording", "rule_compliance",
    "compliance_analysis_report", "assess_recording", "evaluate_rule_quality",
    "evaluate_rule_batch", "evaluate_rule_padded", "evaluate_rules", "run_rule_qc",
    "run_rule_batch", "rule_batch", "train_rule_batch", "assess_rule_batch",
    "evaluate_rule_quality_batch", "rule_qc_batch", "compliance_batch",
    "query_missing", "missing_rules", "check_rule_completeness",
    "resolve_recording_rules", "rule_batch_loss",
    "RuleQC", "rule_qc", "evaluate_rule_qc", "qc_batch", "evaluate_compliance",
    "evaluate", "run", "run_rule_quality",
    "compliance_analysis", "rule_graph_score",
]

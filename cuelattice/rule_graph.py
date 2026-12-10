"""Rule graph construction and the rule-QC engine re-exported here."""
from .ruleqc.graph import (  # noqa: F401
    CompiledGraph,
    RuleGraph,
    build_rule_graph,
    compile_rule_graph,
)
from .ruleqc.engine import ComplianceAnalysis, analyze_compliance  # noqa: F401
from .ruleqc.witness import KeywordWindow, coerce_windows  # noqa: F401

# Also expose the batch surface for ``from cuelattice.rule_graph import ...``.
from .ruleqc.batch import (  # noqa: F401
    RuleBatchResult,
    RuleReport,
    evaluate_rule_batch,
    evaluate_rule_recording,
)

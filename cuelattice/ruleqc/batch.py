"""Per-recording reports and equal-weight batch training entry points."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum
from typing import Any, Iterable, Mapping, Sequence

from ..errors import InputError, NoCompliantPath, RuleBatchInfeasible, RulesIncomplete
from ..reduction import reduction_scale
from ..vocabulary import Vocabulary
from .engine import ComplianceAnalysis, analyze_compliance
from .graph import CompiledGraph, RuleGraph, compile_rule_graph
from .recording import PaddedRuleRecording, RuleRecording
from .registry import (
    MissingRule,
    OutdatedRule,
    RuleRef,
    RuleRegistry,
    VersionedRule,
)


@dataclass(frozen=True, slots=True)
class RuleAcceptance:
    """One applicable rule's conditional acceptance probability."""

    ref: RuleRef | None
    rule_id: str | None
    version: Any
    probability: float
    log_mass: float = float("-inf")

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "version": self.version,
            "ref": self.ref.display if self.ref is not None else None,
            "acceptance_probability": self.probability,
        }


@dataclass(frozen=True, slots=True)
class RuleReport:
    """Compliance quality and per-rule conditional acceptance for one recording."""

    key: str
    compliance_probability: float
    loss: float
    gradient: tuple[tuple[float, ...], ...]
    rule_probabilities: tuple[float, ...]
    rule_acceptance: tuple[RuleAcceptance, ...]
    refs: tuple[RuleRef | None, ...]
    keyword: int
    windows: tuple[Any, ...]
    sample_gradient: tuple[tuple[float, ...], ...]
    feasible: bool = True
    outdated: tuple[OutdatedRule, ...] = ()
    analysis: ComplianceAnalysis | None = field(default=None, compare=False, repr=False)

    @property
    def compliance_loss(self) -> float:
        return self.loss

    @property
    def compliance(self) -> float:
        return self.compliance_probability

    @property
    def probability(self) -> float:
        return self.compliance_probability

    @property
    def quality_score(self) -> float:
        return self.compliance_probability

    @property
    def nll(self) -> float:
        return self.loss

    @property
    def negative_log_likelihood(self) -> float:
        return self.loss

    @property
    def acceptance_probabilities(self) -> tuple[float, ...]:
        return self.rule_probabilities

    @property
    def rule_acceptance_probabilities(self) -> tuple[float, ...]:
        return self.rule_probabilities

    @property
    def gradients(self) -> tuple[tuple[float, ...], ...]:
        return self.gradient

    @property
    def quality(self) -> float:
        return self.compliance_probability

    @property
    def acceptance_map(self) -> dict[str, float]:
        return {item.ref.display if item.ref is not None else str(item.rule_id):
                item.probability for item in self.rule_acceptance}

    def probability_for(self, rule: RuleRef | str | int) -> float:
        if isinstance(rule, RuleRef):
            for item in self.rule_acceptance:
                if item.ref is not None and item.ref == rule:
                    return item.probability
        for item in self.rule_acceptance:
            if item.rule_id == rule or (isinstance(rule, str) and item.ref is not None
                                        and item.ref.rule_id == rule):
                return item.probability
        raise KeyError(f"rule {rule!r} is not applicable to recording {self.key!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "compliance_probability": self.compliance_probability,
            "compliance_loss": self.loss,
            "keyword": self.keyword,
            "windows": [{"start": w.start, "stop": w.stop} for w in self.windows],
            "rule_probabilities": list(self.rule_probabilities),
            "rule_acceptance": [item.as_dict() for item in self.rule_acceptance],
            "outdated": [item.display for item in self.outdated],
            "gradient": [list(row) for row in self.gradient],
        }


@dataclass(frozen=True, slots=True)
class RuleBatchResult:
    """Batch loss (recordings equally weighted), ordered reports and gradients."""

    loss: float
    reports: tuple[RuleReport, ...]
    class_count: int
    reduction: str
    keys: tuple[str, ...]
    outdated: tuple[OutdatedRule, ...] = ()
    missing: tuple[MissingRule, ...] = ()

    # -- compatibility conveniences ----------------------------------------

    @property
    def items(self) -> tuple[RuleReport, ...]:
        return self.reports

    @property
    def results(self) -> tuple[RuleReport, ...]:
        return self.reports

    @property
    def batch_loss(self) -> float:
        return self.loss

    @property
    def mean_loss(self) -> float:
        return self.loss

    @property
    def nll(self) -> float:
        return self.loss

    @property
    def mean_nll(self) -> float:
        return self.loss

    @property
    def gradients(self) -> tuple[tuple[tuple[float, ...], ...], ...]:
        return tuple(report.gradient for report in self.reports)

    @property
    def compliance_probabilities(self) -> tuple[float, ...]:
        return tuple(report.compliance_probability for report in self.reports)

    @property
    def compliance_losses(self) -> tuple[float, ...]:
        return tuple(report.loss for report in self.reports)

    @property
    def rule_probabilities(self) -> tuple[tuple[float, ...], ...]:
        return tuple(report.rule_probabilities for report in self.reports)

    def padded_gradients(self, lengths: Sequence[int]) -> tuple[tuple[tuple[float, ...], ...], ...]:
        if len(lengths) != len(self.reports):
            raise InputError("provide a padded length for each recording in logical order")
        width = self.class_count
        zero = (0.0,) * width
        padded = []
        for report, length in zip(self.reports, lengths, strict=True):
            if type(length) is not int or isinstance(length, bool) or length < len(report.gradient):
                raise InputError("padded length cannot truncate effective gradients")
            padded.append(report.gradient + (zero,) * (length - len(report.gradient)))
        return tuple(padded)

    def as_dict(self) -> dict[str, Any]:
        return {
            "loss": self.loss,
            "reduction": self.reduction,
            "keys": list(self.keys),
            "reports": [report.as_dict() for report in self.reports],
            "outdated": [item.display for item in self.outdated],
        }


# ---------------------------------------------------------------------------
# Rule resolution
# ---------------------------------------------------------------------------

def _coerce_graph_item(item: Any, vocabulary: Vocabulary,
                       registry: RuleRegistry | None, recording: RuleRecording,
                       ) -> tuple[CompiledGraph, RuleRef | None, VersionedRule | None]:
    if isinstance(item, CompiledGraph):
        return item, item.rule_ref if isinstance(item.rule_ref, RuleRef) else None, None
    if isinstance(item, RuleGraph):
        return compile_rule_graph(item, vocabulary), None, None
    if isinstance(item, VersionedRule):
        return compile_rule_graph(item.graph, vocabulary, item.ref), item.ref, item
    if isinstance(item, RuleRef):
        if registry is None:
            raise InputError(f"rule reference {item.display} requires a RuleRegistry")
        entry = registry.get(item, recording.station)
        return compile_rule_graph(entry.graph, vocabulary, entry.ref), entry.ref, entry
    if isinstance(item, Mapping):
        # Allow inline {"graph": RuleGraph, ...} or a reference mapping.
        graph = item.get("graph")
        if isinstance(graph, RuleGraph):
            ref_data = item.get("ref")
            ref = ref_data if isinstance(ref_data, RuleRef) else (
                RuleRef(ref_data) if ref_data is not None else None)
            return compile_rule_graph(graph, vocabulary, ref), ref, None
        ref = RuleRef(item)
        if registry is None:
            raise InputError(f"rule reference {ref.display} requires a RuleRegistry")
        entry = registry.get(ref, recording.station)
        return compile_rule_graph(entry.graph, vocabulary, entry.ref), entry.ref, entry
    raise InputError("each applicable rule must be a RuleGraph, VersionedRule or RuleRef")


def resolve_recording_rules(recording: RuleRecording, *,
                            registry: RuleRegistry | None = None,
                            rules: Sequence[Any] | None = None,
                            ) -> tuple[tuple[CompiledGraph, ...], tuple[RuleRef | None, ...],
                                       tuple[VersionedRule | None, ...]]:
    items = tuple(rules) if rules is not None else tuple(recording.rules)
    if not items:
        # Zero applicable rules can never be compliant; the engine reports
        # infeasibility and the batch layer names the recording.
        return (), (), ()
    compiled: list[CompiledGraph] = []
    refs: list[RuleRef | None] = []
    entries: list[VersionedRule | None] = []
    for item in items:
        graph, ref, entry = _coerce_graph_item(item, recording.vocabulary, registry, recording)
        compiled.append(graph)
        refs.append(ref)
        entries.append(entry)
    return tuple(compiled), tuple(refs), tuple(entries)


# ---------------------------------------------------------------------------
# Single recording
# ---------------------------------------------------------------------------

def evaluate_rule_recording(recording: RuleRecording | PaddedRuleRecording,
                           rules: Sequence[Any] | None = None, *,
                           registry: RuleRegistry | None = None,
                           scale: float = 1.0,
                           collect_outdated: bool = True) -> RuleReport:
    """Compute the compliance report and gradient for one recording.

    The returned ``gradient`` is scaled by ``scale`` (the batch reduction
    weight); ``sample_gradient`` always carries the unscaled derivative of
    the recording's own negative log-likelihood.
    """
    if isinstance(recording, PaddedRuleRecording):
        raise InputError("unpack a PaddedRuleRecording with its vocabulary first")
    if not isinstance(recording, RuleRecording):
        # Duck-typed input support.
        recording = RuleRecording(
            getattr(recording, "key"), getattr(recording, "vocabulary"),
            getattr(recording, "scores"), getattr(recording, "keyword"),
            getattr(recording, "window"), tuple(getattr(recording, "rules", ())),
            getattr(recording, "station", None))

    graphs, refs, _entries = resolve_recording_rules(
        recording, registry=registry, rules=rules)
    analysis = analyze_compliance(
        key=recording.key, vocabulary=recording.vocabulary, scores=recording.scores,
        keyword=recording.keyword, windows=recording.windows, graphs=graphs)

    if not analysis.feasible:
        from ..errors import NoCompliantPath
        raise NoCompliantPath(recording.key)

    sample_gradient = analysis.gradient
    gradient = tuple(tuple(value * scale for value in row) for row in sample_gradient)
    acceptance = tuple(
        RuleAcceptance(
            ref=refs[index],
            rule_id=refs[index].rule_id if refs[index] is not None else (
                graphs[index].graph.name or f"rule-{index}"),
            version=refs[index].version if refs[index] is not None else None,
            probability=analysis.rule_probabilities[index],
            log_mass=analysis.rule_log_masses[index],
        )
        for index in range(len(graphs))
    )
    outdated: tuple[OutdatedRule, ...] = ()
    if collect_outdated and registry is not None:
        outdated = registry.outdated_for((recording,))
    return RuleReport(
        key=recording.key,
        compliance_probability=analysis.compliance_probability,
        loss=analysis.loss,
        gradient=gradient,
        rule_probabilities=analysis.rule_probabilities,
        rule_acceptance=acceptance,
        refs=refs,
        keyword=recording.keyword,
        windows=recording.windows,
        sample_gradient=sample_gradient,
        feasible=True,
        outdated=outdated,
        analysis=analysis,
    )


# Convenience aliases for the single-recording entry.
analyze_rule_recording = evaluate_rule_recording
rule_compliance = evaluate_rule_recording
compliance_analysis_report = evaluate_rule_recording
assess_recording = evaluate_rule_recording
evaluate_rule_quality = evaluate_rule_recording


# ---------------------------------------------------------------------------
# Missing-item query and batch
# ---------------------------------------------------------------------------

def query_missing(recordings: Iterable[RuleRecording], registry: RuleRegistry) -> tuple[MissingRule, ...]:
    """Return every declared rule that the registry cannot resolve."""
    items = tuple(recordings)
    return registry.missing_for(items)


missing_rules = query_missing


def check_rule_completeness(recordings: Iterable[RuleRecording],
                            registry: RuleRegistry) -> tuple[MissingRule, ...]:
    missing = query_missing(recordings, registry)
    if missing:
        raise RulesIncomplete(missing)
    return missing


def evaluate_rule_batch(recordings: Iterable[RuleRecording | PaddedRuleRecording],
                        registry: RuleRegistry | None = None, *,
                        rules: Sequence[Any] | None = None,
                        reduction: str = "mean",
                        check_missing: bool = True,
                        vocabulary: Vocabulary | None = None) -> RuleBatchResult:
    """Evaluate a batch with equal recording weight under ``mean`` reduction.

    Rules are resolved per recording from the registry when supplied;
    otherwise each recording's inline rules (or the shared ``rules`` argument)
    are used.  Missing declarations raise :class:`RulesIncomplete`; any
    recording that remains without a compliant solution raises
    :class:`RuleBatchInfeasible` naming all such recordings and no partial
    result is returned.  ``vocabulary`` is required when the batch contains
    :class:`PaddedRuleRecording` items.
    """
    raw_items = tuple(recordings)
    if not raw_items:
        raise InputError("batch must contain at least one recording")

    unpacked: list[RuleRecording] = []
    batch_vocabulary = vocabulary
    for item in raw_items:
        if isinstance(item, PaddedRuleRecording):
            if batch_vocabulary is None:
                raise InputError("PaddedRuleRecording requires the vocabulary= argument")
            item = item.unpack(batch_vocabulary)
        if not isinstance(item, RuleRecording):
            item = RuleRecording(
                getattr(item, "key"), getattr(item, "vocabulary"),
                getattr(item, "scores"), getattr(item, "keyword"),
                getattr(item, "window"), tuple(getattr(item, "rules", ())),
                getattr(item, "station", None))
        if batch_vocabulary is None:
            batch_vocabulary = item.vocabulary
        elif item.vocabulary != batch_vocabulary:
            raise InputError("all batch recordings must share the same vocabulary")
        unpacked.append(item)

    keys = tuple(item.key for item in unpacked)
    if len(set(keys)) != len(keys):
        raise InputError("recording keys must be unique in a batch")
    assert batch_vocabulary is not None

    missing: tuple[MissingRule, ...] = ()
    if registry is not None and check_missing:
        missing = registry.missing_for(unpacked)
        if missing:
            raise RulesIncomplete(missing)

    scale = reduction_scale(reduction, len(unpacked))
    reports: list[RuleReport] = []
    infeasible_keys: list[str] = []
    for recording in unpacked:
        try:
            report = evaluate_rule_recording(
                recording, rules=rules, registry=registry, scale=scale)
        except NoCompliantPath as error:
            infeasible_keys.append(error.key)
            continue
        reports.append(report)

    if infeasible_keys:
        raise RuleBatchInfeasible(tuple(infeasible_keys))

    losses = tuple(report.loss for report in reports)
    batch_loss = fsum(losses) * scale
    outdated: tuple[OutdatedRule, ...] = ()
    if registry is not None:
        outdated = registry.outdated_for(unpacked)
    return RuleBatchResult(
        loss=batch_loss,
        reports=tuple(reports),
        class_count=batch_vocabulary.size,
        reduction=reduction,
        keys=keys,
        outdated=outdated,
        missing=missing,
    )


def evaluate_rule_padded(samples: Iterable[PaddedRuleRecording], vocabulary: Vocabulary,
                         registry: RuleRegistry | None = None, *,
                         rules: Sequence[Any] | None = None,
                         reduction: str = "mean") -> RuleBatchResult:
    """Batch entry for padded recordings with explicit effective lengths."""
    return evaluate_rule_batch(tuple(samples), registry, rules=rules,
                               reduction=reduction, vocabulary=vocabulary)


# Common alternative entry names.
evaluate_rules = evaluate_rule_batch
run_rule_qc = evaluate_rule_batch
run_rule_batch = evaluate_rule_batch
rule_batch = evaluate_rule_batch
train_rule_batch = evaluate_rule_batch
assess_rule_batch = evaluate_rule_batch
evaluate_rule_quality_batch = evaluate_rule_batch
rule_qc_batch = evaluate_rule_batch
compliance_batch = evaluate_rule_batch


def rule_batch_loss(recordings: Iterable[RuleRecording], registry: RuleRegistry | None = None,
                    *, reduction: str = "mean") -> float:
    """Convenience wrapper returning only the scalar batch negative log-likelihood."""
    return evaluate_rule_batch(recordings, registry, reduction=reduction).loss

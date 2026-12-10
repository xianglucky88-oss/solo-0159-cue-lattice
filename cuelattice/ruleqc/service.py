"""Bundled station rule-QC service facade.

Many callers naturally keep one registry per station together with the
recordings declared against it.  :class:`RuleQualityService` wraps the
functional entry points so the whole workflow is a single object::

    service = RuleQualityService(registry=RuleRegistry(default_station="s1"))
    service.submit_rule(Rule("greet", "v1", graph, station="s1"))
    service.add_recording(RuleRecording(...))
    missing = service.missing()          # only queryable while incomplete
    result = service.evaluate()          # raises RulesIncomplete / ...
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from ..errors import RulesIncomplete
from .batch import RuleBatchResult, evaluate_rule_batch
from .recording import RuleRecording
from .registry import MissingRule, RuleRegistry, VersionedRule


class RuleQualityService:
    """Stateful convenience wrapper around :class:`RuleRegistry` + batch."""

    def __init__(self, registry: RuleRegistry | None = None, *,
                 station: str | None = None, reduction: str = "mean") -> None:
        self.registry = registry or RuleRegistry(default_station=station or "default")
        self.reduction = reduction
        self._recordings: list[RuleRecording] = []

    # -- rule lineage --------------------------------------------------------

    def submit_rule(self, rule: VersionedRule | Any, **kwargs: Any):
        return self.registry.submit(rule, **kwargs)

    register_rule = submit_rule
    add_rule = submit_rule
    def ingest_rules(self, rules: Iterable[VersionedRule]) -> Any:
        return self.registry.ingest(rules)

    # -- recordings ----------------------------------------------------------

    def add_recording(self, recording: RuleRecording) -> RuleRecording:
        self._recordings.append(recording)
        return recording

    def add_recordings(self, recordings: Iterable[RuleRecording]) -> None:
        self._recordings.extend(tuple(recordings))

    @property
    def recordings(self) -> tuple[RuleRecording, ...]:
        return tuple(self._recordings)

    # -- completeness query --------------------------------------------------

    def missing(self, recordings: Sequence[RuleRecording] | None = None) -> tuple[MissingRule, ...]:
        items = self._recordings if recordings is None else tuple(recordings)
        return self.registry.missing_for(items)

    def check_complete(self, recordings: Sequence[RuleRecording] | None = None) -> None:
        missing = self.missing(recordings)
        if missing:
            raise RulesIncomplete(missing)

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, recordings: Sequence[RuleRecording] | None = None,
                 *, reduction: str | None = None) -> RuleBatchResult:
        items = self._recordings if recordings is None else tuple(recordings)
        return evaluate_rule_batch(items, self.registry,
                                    reduction=reduction or self.reduction)

    run = evaluate
    train = evaluate


RuleQCService = RuleQualityService
RuleQcService = RuleQualityService
RuleSession = RuleQualityService
RuleTrainer = RuleQualityService
StationRuleService = RuleQualityService

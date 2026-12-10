"""Recording inputs that carry only sentence-pattern rules (no transcript)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..errors import InputError
from ..vocabulary import Vocabulary
from .witness import coerce_windows, keyword_index


@dataclass(frozen=True, slots=True)
class RuleRecording:
    """One recording with frame logits, a keyword/window witness and rule refs.

    ``rules`` may contain :class:`~cuelattice.ruleqc.registry.RuleRef`
    declarations (resolved through a :class:`RuleRegistry` at batch time),
    :class:`~cuelattice.ruleqc.registry.VersionedRule` submissions or bare
    :class:`~cuelattice.ruleqc.graph.RuleGraph` objects (self-contained
    evaluation without a registry).
    """

    key: str
    vocabulary: Vocabulary
    scores: tuple[tuple[float, ...], ...]
    keyword: int | str
    window: Any
    rules: tuple[Any, ...] = ()
    station: str | None = None
    windows: tuple[Any, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("recording key must be a nonempty string")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("recording requires a Vocabulary")
        scores = tuple(tuple(row) for row in self.scores)
        width = self.vocabulary.size
        for row in scores:
            if len(row) != width:
                raise InputError("every effective score row must match the class count")
        windows = coerce_windows(self.window, frames=len(scores))
        keyword = keyword_index(self.keyword, self.vocabulary)
        rules = tuple(self.rules)
        if self.station is not None and (not isinstance(self.station, str) or not self.station):
            raise InputError("station must be a nonempty string or None")
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "keyword", keyword)
        object.__setattr__(self, "rules", rules)

    @property
    def frames(self) -> int:
        return len(self.scores)


QualityRecording = RuleRecording
RuleUtterance = RuleRecording
ComplianceRecording = RuleRecording
PassphraseRecording = RuleRecording
KeywordRecording = RuleRecording


@dataclass(frozen=True, slots=True)
class PaddedRuleRecording:
    """A padded recording with an explicit effective prefix length."""

    key: str
    scores: Sequence[Sequence[float]]
    length: int
    keyword: int | str
    window: Any
    rules: tuple[Any, ...] = ()
    station: str | None = None

    def unpack(self, vocabulary: Vocabulary) -> RuleRecording:
        if type(self.length) is not int or isinstance(self.length, bool):
            raise InputError("effective length must be an integer")
        if not 0 <= self.length <= len(self.scores):
            raise InputError("effective length is outside the padded score tensor")
        effective = tuple(tuple(self.scores[index]) for index in range(self.length))
        return RuleRecording(self.key, vocabulary, effective, self.keyword, self.window,
                             tuple(self.rules), self.station)


PaddedQualityRecording = PaddedRuleRecording

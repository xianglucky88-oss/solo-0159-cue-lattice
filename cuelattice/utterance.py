"""Bind frame rows, target identity, and constraints for one full sample."""
from dataclasses import dataclass

from .errors import InputError
from .vocabulary import Vocabulary
from .windows import Window, index_windows


@dataclass(frozen=True, slots=True)
class Utterance:
    key: str
    vocabulary: Vocabulary
    scores: tuple[tuple[float, ...], ...]
    target: tuple[int, ...]
    windows: tuple[Window, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("sample key must be a nonempty string")
        if not isinstance(self.vocabulary, Vocabulary):
            raise InputError("sample requires a vocabulary")
        scores = tuple(tuple(row) for row in self.scores)
        target = tuple(self.target)
        windows = tuple(self.windows)
        if any(len(row) != self.vocabulary.size for row in scores):
            raise InputError("every effective row must match the class count")
        self.vocabulary.validate_target(target)
        index_windows(windows, len(target), len(scores))
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "windows", windows)

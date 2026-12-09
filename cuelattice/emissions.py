"""Frame emission weights shared by lattice traversal and gradient output."""
from dataclasses import dataclass
from math import exp

from .normalization import log_softmax
from .utterance import Utterance


@dataclass(frozen=True, slots=True)
class Emissions:
    rows: tuple[tuple[float, ...], ...]

    @classmethod
    def from_sample(cls, sample: Utterance) -> "Emissions":
        return cls(tuple(log_softmax(row) for row in sample.scores))

    def probabilities(self, frame: int) -> tuple[float, ...]:
        return tuple(exp(weight) for weight in self.rows[frame])

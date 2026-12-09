"""Accept padded model output with explicit effective prefix lengths."""
from collections.abc import Sequence
from dataclasses import dataclass

from .errors import InputError
from .utterance import Utterance
from .vocabulary import Vocabulary
from .windows import Window


@dataclass(frozen=True, slots=True)
class PaddedSample:
    key: str
    scores: Sequence[Sequence[float]]
    length: int
    target: tuple[int, ...]
    windows: tuple[Window, ...] = ()

    def unpack(self, vocabulary: Vocabulary) -> Utterance:
        if type(self.length) is not int or not 0 <= self.length <= len(self.scores):
            raise InputError("effective length is outside padded tensor")
        return Utterance(self.key, vocabulary,
                         tuple(tuple(self.scores[index]) for index in range(self.length)),
                         self.target, self.windows)


def validate_batch(samples: tuple[Utterance, ...]) -> None:
    if not samples:
        raise InputError("batch must contain at least one sample")
    if len({sample.key for sample in samples}) != len(samples):
        raise InputError("sample keys must be unique in a batch")
    vocabulary = samples[0].vocabulary
    if any(sample.vocabulary != vocabulary for sample in samples):
        raise InputError("all batch samples must have the same vocabulary")

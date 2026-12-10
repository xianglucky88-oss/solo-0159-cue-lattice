"""Serializable worker-to-coordinator messages and their validation."""
from dataclasses import dataclass

from ..errors import InputError
from .polynomial import Polynomial


class BlankCountError(ValueError):
    """Every utterance aligns locally but the batch blank total is unreachable."""


@dataclass(frozen=True, slots=True)
class BlankTotalMessage:
    """Everything a coordinator needs without holding the utterance's scores.

    ``polynomial`` maps a blank-frame count to the log total weight of every
    legal path (under the target windows) using exactly that many blanks.
    """

    key: str
    frames: int
    polynomial: Polynomial

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise InputError("blank-total message needs a nonempty sample key")
        if type(self.frames) is not int or self.frames < 0:
            raise InputError("blank-total frame count must be a nonnegative integer")
        polynomial = dict(self.polynomial)
        if not polynomial:
            raise InputError(f"blank-total message for {self.key!r} has no admissible path")
        for degree, weight in polynomial.items():
            if type(degree) is not int or degree < 0 or degree > self.frames:
                raise InputError("blank counts must be integers within the effective frame range")
            if not isinstance(weight, float):
                raise InputError("polynomial weights must be log-domain floats")
        object.__setattr__(self, "polynomial", polynomial)

    @property
    def blank_min(self) -> int:
        return min(self.polynomial)

    @property
    def blank_max(self) -> int:
        return max(self.polynomial)

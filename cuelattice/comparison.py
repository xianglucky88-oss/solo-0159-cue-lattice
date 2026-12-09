"""Measure how much label-path mass survives hard time constraints."""
from dataclasses import dataclass, replace
from math import exp

from .budget import Budget
from .errors import NoAlignment
from .loss import score
from .utterance import Utterance


@dataclass(frozen=True, slots=True)
class WindowComparison:
    unrestricted_loss: float
    restricted_loss: float | None
    retained_fraction: float


def compare_windows(sample: Utterance, *, budget: Budget = Budget()) -> WindowComparison:
    base = score(replace(sample, windows=()), budget=budget)
    try:
        restricted = score(sample, budget=budget) if sample.windows else base
    except NoAlignment:
        return WindowComparison(base, None, 0.0)
    return WindowComparison(base, restricted, exp(min(0.0, base - restricted)))

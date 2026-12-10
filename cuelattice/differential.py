"""Single-coordinate central differences for inspecting sample derivatives."""
from dataclasses import replace
from math import isfinite

from .budget import Budget
from .errors import InputError
from .loss import score
from .normalization import MAX_SCORE
from .utterance import Utterance


def _perturbed_loss(sample: Utterance, frame: int, label: int, row: tuple[float, ...],
                    value: float, delta: float, budget: Budget) -> float:
    changed = row[:label] + (value + delta,) + row[label + 1:]
    scores = sample.scores[:frame] + (changed,) + sample.scores[frame + 1:]
    return score(replace(sample, scores=scores), budget=budget)


def finite_difference(sample: Utterance, frame: int, label: int, *, step: float = 1e-4,
                      budget: Budget = Budget()) -> float:
    if (type(frame) is not int or type(label) is not int or not 0 <= frame < len(sample.scores)
            or not 0 <= label < sample.vocabulary.size or type(step) not in (int, float)
            or not 0 < step <= 1.0 or not isfinite(step)):
        raise InputError("difference requires a valid coordinate and a step in (0, 1]")
    row = sample.scores[frame]
    value = row[label]
    if type(value) not in (int, float) or not isfinite(value) or value + step == value or value - step == value:
        raise InputError("difference step must change the score in both directions")
    upper_fits = value + step <= MAX_SCORE
    lower_fits = value - step >= -MAX_SCORE
    if upper_fits and lower_fits:
        loss_plus = _perturbed_loss(sample, frame, label, row, value, step, budget)
        loss_minus = _perturbed_loss(sample, frame, label, row, value, -step, budget)
        return (loss_plus - loss_minus) / (2.0 * step)
    if upper_fits:
        # Coordinate sits at the lower score bound: a forward one-sided step
        # stays inside the contracted score range.
        loss_here = score(sample, budget=budget)
        loss_up = _perturbed_loss(sample, frame, label, row, value, step, budget)
        return (loss_up - loss_here) / step
    if lower_fits:
        # Coordinate sits at the upper score bound: a backward one-sided step.
        loss_here = score(sample, budget=budget)
        loss_down = _perturbed_loss(sample, frame, label, row, value, -step, budget)
        return (loss_here - loss_down) / step
    raise InputError("difference step leaves the contracted score range")

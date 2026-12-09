"""Single-coordinate central differences for inspecting sample derivatives."""
from dataclasses import replace
from math import isfinite

from .budget import Budget
from .errors import InputError
from .loss import score
from .utterance import Utterance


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
    losses = []
    for direction in (1.0, -1.0):
        changed = row[:label] + (value + direction * step,) + row[label + 1:]
        scores = sample.scores[:frame] + (changed,) + sample.scores[frame + 1:]
        losses.append(score(replace(sample, scores=scores), budget=budget))
    return (losses[0] - losses[1]) / (2.0 * step)

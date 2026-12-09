"""Normalize finite frame scores while retaining extremely small probabilities."""
from math import exp, fsum, isfinite, log

from .errors import InputError

MAX_SCORE = 1_000_000.0


def log_softmax(row: tuple[float, ...]) -> tuple[float, ...]:
    for value in row:
        if type(value) not in (int, float) or not -MAX_SCORE <= value <= MAX_SCORE or not isfinite(value):
            raise InputError(f"frame scores must be finite numbers in [-{MAX_SCORE:g}, {MAX_SCORE:g}]")
    peak = max(row)
    shifted = tuple(value - peak for value in row)
    normalizer = log(fsum(exp(value) for value in shifted))
    return tuple(value - normalizer for value in shifted)

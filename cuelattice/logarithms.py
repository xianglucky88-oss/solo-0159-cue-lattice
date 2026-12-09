"""Operations on log weights, with negative infinity denoting zero mass."""
from collections.abc import Iterable
from math import exp, fsum, log

ZERO = float("-inf")


def logsumexp(values: Iterable[float]) -> float:
    weights = tuple(values)
    peak = max(weights, default=ZERO)
    if peak == ZERO:
        return ZERO
    return peak + log(fsum(exp(value - peak) for value in weights))

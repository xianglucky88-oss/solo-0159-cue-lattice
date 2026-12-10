"""Log-domain polynomials in the blank-frame count.

A polynomial is a sparse mapping ``{blank_count: log_weight}``.  Multiplication
of two independent utterance polynomials is a log-domain convolution (their
blank counts add); adding messages with the same sample identity is a
logsumexp merge.  Raw frame scores never appear in these structures.
"""
from collections.abc import Iterable

from ..logarithms import ZERO, logsumexp

Polynomial = dict[int, float]


def add_into(target: Polynomial, degree: int, log_weight: float) -> None:
    if log_weight == ZERO:
        return
    if degree < 0:
        raise ValueError("blank count must be nonnegative")
    previous = target.get(degree, ZERO)
    target[degree] = log_weight if previous == ZERO else logsumexp((previous, log_weight))


def convolve(left: Polynomial, right: Polynomial) -> Polynomial:
    """Multiply two independent blank-count polynomials."""
    if not left or not right:
        return {}
    result: Polynomial = {}
    # Iterate the sparser factor on the inside; sums are exact order independent
    # because every resulting coefficient goes through one logsumexp call whose
    # inputs are re-normalized around the same peak.
    for degree_left, weight_left in left.items():
        for degree_right, weight_right in right.items():
            add_into(result, degree_left + degree_right, weight_left + weight_right)
    return result


def convolve_many(factors: Iterable[Polynomial]) -> Polynomial:
    """Multiply polynomials, with the empty product equal to one constant."""
    product: Polynomial = {0: 0.0}
    for factor in factors:
        product = convolve(product, factor)
    return product


def merge_messages(existing: Polynomial, other: Polynomial) -> Polynomial:
    """Add two polynomials that describe the same sample identity (a partition)."""
    result = dict(existing)
    for degree, log_weight in other.items():
        add_into(result, degree, log_weight)
    return result


def coefficient(polynomial: Polynomial, degree: int) -> float:
    return polynomial.get(degree, ZERO)

"""Derive normalized state marginals from prefix and suffix weights."""
from math import exp, fsum


def state_mass(prefix: tuple[float, ...], suffix: tuple[float, ...]) -> tuple[float, ...]:
    joints = tuple(a + b for a, b in zip(prefix, suffix, strict=True))
    peak = max(joints)
    weights = tuple(exp(value - peak) for value in joints)
    total = fsum(weights)
    return tuple(weight / total for weight in weights)

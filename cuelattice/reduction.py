"""Shared reduction semantics for sample losses and their derivatives."""
from math import fsum

from .errors import InputError


def reduction_scale(mode: str, sample_count: int) -> float:
    if mode == "sum":
        return 1.0
    if mode == "mean":
        return 1.0 / sample_count
    raise InputError("reduction mode must be mean or sum")


def reduce_losses(losses: tuple[float, ...], scale: float) -> float:
    return fsum(losses) * scale

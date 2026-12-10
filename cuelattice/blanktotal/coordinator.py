"""Coordinator-side combination and identity-attributed batch result.

The coordinator only sees :class:`BlankTotalMessage` polynomials; raw frame
scores stay on their workers.  Partitioning the batch across workers and later
re-merging it, or changing the merge order, must not change the numerical
result beyond floating-point roundoff because every combination is a
log-domain convolution whose coefficients are reduced in one pass.
"""
from collections.abc import Iterable
from dataclasses import dataclass

from ..budget import Budget
from ..input_batch import validate_batch
from ..logarithms import ZERO, logsumexp
from ..reduction import reduction_scale
from .local import BlankTotalWorker, blank_total_worker
from .messages import BlankCountError, BlankTotalMessage
from .polynomial import Polynomial, coefficient, convolve_many, merge_messages


@dataclass(frozen=True, slots=True)
class BlankTotalItem:
    key: str
    loss: float
    gradient: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class BlankTotalBatchResult:
    loss: float
    target_blank: int
    log_mass: float
    items: tuple[BlankTotalItem, ...]
    class_count: int
    reduction: str

    def padded_gradients(self, lengths: tuple[int, ...]) -> tuple[tuple[tuple[float, ...], ...], ...]:
        if len(lengths) != len(self.items):
            raise ValueError("provide a padded length for each sample in logical order")
        zero = (0.0,) * self.class_count
        outputs = []
        for item, length in zip(self.items, lengths, strict=True):
            if length < len(item.gradient):
                raise ValueError("padded length cannot truncate effective gradients")
            outputs.append(item.gradient + (zero,) * (length - len(item.gradient)))
        return tuple(outputs)


def combine_messages(messages: Iterable[BlankTotalMessage]) -> Polynomial:
    """Convolve one polynomial per sample identity into the batch polynomial."""
    factors = tuple(message.polynomial for message in messages)
    if not factors:
        raise ValueError("a blank-total batch needs at least one message")
    return convolve_many(factors)


def _require_target(polynomial: Polynomial, target_blank: int,
                    messages: tuple[BlankTotalMessage, ...]) -> float:
    if type(target_blank) is not int or target_blank < 0:
        raise ValueError("target blank total must be a nonnegative integer")
    log_mass = coefficient(polynomial, target_blank)
    if log_mass == ZERO:
        reachable_min = sum(message.blank_min for message in messages)
        reachable_max = sum(message.blank_max for message in messages)
        raise BlankCountError(
            "batch has no alignment with "
            f"{target_blank} blank frames (reachable total range is "
            f"[{reachable_min}, {reachable_max}])")
    return log_mass


def _item_loss(message: BlankTotalMessage, others: Polynomial,
               target_blank: int, global_log_mass: float) -> float:
    """Identity-attributed constrained NLL under the global blank event.

    The global blank total couples the identities, so this is the negative log
    of the identity's marginal mass within that event: every blank count it may
    supply, with the other identities providing the complementary count.  This
    is the loss term differentiable in this identity's own scores; the gradient
    returned to the worker is the derivative of the full batch NLL, which
    additionally accounts for the shared global normalization.  When the
    identity's blank count is forced by the constraint its conditional entropy
    is zero and this term is zero, while the coupling gradient stays nonzero.
    """
    terms = []
    for degree, local_weight in message.polynomial.items():
        complementary = coefficient(others, target_blank - degree)
        if complementary != ZERO:
            terms.append(local_weight + complementary)
    if not terms:
        return float("inf")
    return -logsumexp(terms)


def evaluate_blank_total_partition(workers: Iterable[BlankTotalWorker], target_blank: int, *,
                                   reduction: str = "mean") -> BlankTotalBatchResult:
    """Run the full constrained batch from already-resident worker handles."""
    worker_tuple = tuple(workers)
    if not worker_tuple:
        raise ValueError("a blank-total batch needs at least one worker")
    messages = tuple(worker.message() for worker in worker_tuple)
    polynomial = combine_messages(messages)
    log_mass = _require_target(polynomial, target_blank, messages)
    scale = reduction_scale(reduction, len(worker_tuple))
    # For a lone worker the other-identity polynomial is the multiplicative
    # identity (zero blanks, unit weight).
    sole_complement: Polynomial = {0: 0.0}
    items = []
    for index, (worker, message) in enumerate(zip(worker_tuple, messages, strict=True)):
        if len(worker_tuple) == 1:
            others = sole_complement
        else:
            others = convolve_many(other.polynomial for position, other in enumerate(messages)
                                   if position != index)
        local_loss = _item_loss(message, others, target_blank, log_mass)
        gradient = worker.gradient(log_mass, target_blank, scale=scale, complement=others)
        items.append(BlankTotalItem(message.key, local_loss, gradient))
    batch_loss = -log_mass if reduction == "sum" else -log_mass / len(worker_tuple)
    return BlankTotalBatchResult(batch_loss, target_blank, log_mass, tuple(items),
                                 worker_tuple[0].local.class_count, reduction)


def evaluate_blank_total(samples, target_blank: int, *, reduction: str = "mean",
                         budget: Budget = Budget()) -> BlankTotalBatchResult:
    """Evaluate a logical batch under one QC blank-frame total.

    Each sample is prepared on its own worker from its raw scores.  The
    coordinator only combines blank-count polynomials, then hands the global
    log partition back to each identity so gradients are computed where the
    frame rows live.  Tail padding is never supplied here: use
    :meth:`BlankTotalBatchResult.padded_gradients` to restore zero rows.
    """
    sample_tuple = tuple(samples)
    validate_batch(sample_tuple)
    workers = tuple(blank_total_worker(sample, budget=budget) for sample in sample_tuple)
    return evaluate_blank_total_partition(workers, target_blank, reduction=reduction)


def merge_partitions(partitions: Iterable[Polynomial]) -> Polynomial:
    """Merge polynomials belonging to one logical batch after repartitioning."""
    result: Polynomial = {}
    for partition in partitions:
        result = merge_messages(result, partition)
    return result


__all__ = [
    "BlankCountError", "BlankTotalBatchResult", "BlankTotalItem",
    "combine_messages", "evaluate_blank_total", "evaluate_blank_total_partition",
    "merge_partitions",
]

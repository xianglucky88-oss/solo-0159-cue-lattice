"""Validate the logical batch before determining physical evaluation order."""
from dataclasses import dataclass

from .buckets import frame_buckets
from .budget import Budget, work_cells
from .input_batch import validate_batch
from .utterance import Utterance


@dataclass(frozen=True, slots=True)
class BatchPlan:
    keys: tuple[str, ...]
    groups: tuple[tuple[int, ...], ...]
    cells: int


def plan_batch(samples: tuple[Utterance, ...], *, budget: Budget = Budget()) -> BatchPlan:
    validate_batch(samples)
    lengths = tuple(len(sample.scores) for sample in samples)
    cells = tuple(work_cells(length, len(sample.target), sample.vocabulary.size)
                  for sample, length in zip(samples, lengths, strict=True))
    for cost in cells:
        budget.check_sample(cost)
    total = sum(cells)
    budget.check_batch(total)
    return BatchPlan(tuple(sample.key for sample in samples), frame_buckets(lengths), total)

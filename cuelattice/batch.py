"""Evaluate a complete local batch and scatter results to the input ordinals."""
from collections.abc import Iterable

from .analysis import analyze
from .batch_result import BatchItem, BatchResult
from .budget import Budget
from .errors import NoAlignment
from .input_batch import PaddedSample
from .plan import plan_batch
from .reduction import reduce_losses, reduction_scale
from .utterance import Utterance
from .vocabulary import Vocabulary


def evaluate_batch(samples: Iterable[Utterance], *, reduction: str = "mean",
                   budget: Budget = Budget()) -> BatchResult:
    items = tuple(samples)
    plan = plan_batch(items, budget=budget)
    scale = reduction_scale(reduction, len(items))
    results = {}
    for group in plan.groups:
        for position in group:
            sample = items[position]
            try:
                outcome = analyze(sample, budget=budget)
            except NoAlignment as error:
                raise NoAlignment(f"{sample.key}: {error}") from error
            gradient = tuple(tuple(value * scale for value in row) for row in outcome.gradient)
            results[position] = BatchItem(sample.key, outcome.loss, gradient)
    ordered = tuple(results[index] for index in range(len(plan.keys)))
    return BatchResult(reduce_losses(tuple(item.loss for item in ordered), scale),
                       ordered, items[0].vocabulary.size, reduction)


def evaluate_padded(samples: Iterable[PaddedSample], vocabulary: Vocabulary, *,
                    reduction: str = "mean", budget: Budget = Budget()) -> BatchResult:
    return evaluate_batch((sample.unpack(vocabulary) for sample in samples),
                          reduction=reduction, budget=budget)

"""Preflight packed batches and run the same compiled plans in cost order."""
from collections.abc import Iterable
from dataclasses import dataclass

from ..batch_result import BatchItem, BatchResult
from ..budget import Budget
from ..errors import NoAlignment
from ..input_batch import validate_batch
from ..reduction import reduce_losses, reduction_scale
from ..utterance import Utterance
from .analysis import analyze_prepared
from .geometry import DEFAULT_PROBE_LIMIT
from .prepared import Prepared, prepare_packed


@dataclass(frozen=True, slots=True)
class PackedBatchPlan:
    _items: tuple[Prepared, ...]
    order: tuple[int, ...]
    work_cells: int

    @property
    def sample_costs(self) -> tuple[tuple[str, int], ...]:
        return tuple((item.sample.key, item.work_cells) for item in self._items)

    @property
    def sample_probes(self) -> tuple[tuple[str, int], ...]:
        return tuple((item.sample.key, item.geometry.probes) for item in self._items)


def plan_packed_batch(samples: Iterable[Utterance], *, budget: Budget = Budget(),
                      probe_limit: int = DEFAULT_PROBE_LIMIT) -> PackedBatchPlan:
    logical = tuple(samples)
    validate_batch(logical)
    items = []
    cells = 0
    for sample in logical:
        try:
            item = prepare_packed(sample, budget, probe_limit)
        except NoAlignment as exc:
            raise NoAlignment(f"{sample.key}: {exc}") from exc
        cells += item.work_cells
        budget.check_batch(cells)
        items.append(item)
    order = tuple(sorted(range(len(items)), key=lambda index: items[index].work_cells))
    return PackedBatchPlan(tuple(items), order, cells)


def run_packed_batch(plan: PackedBatchPlan, *, reduction: str = "mean") -> BatchResult:
    scale = reduction_scale(reduction, len(plan._items))
    results = {}
    for position in plan.order:
        item = plan._items[position]
        result = analyze_prepared(item)
        gradient = tuple(tuple(scale * value for value in row.gradient) for row in result.rows)
        results[position] = BatchItem(item.sample.key, result.loss, gradient)
    ordered = tuple(results[index] for index in range(len(plan._items)))
    return BatchResult(reduce_losses(tuple(item.loss for item in ordered), scale), ordered,
                       plan._items[0].sample.vocabulary.size, reduction)

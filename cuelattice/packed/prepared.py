"""Bind sparse work accounting to the exact sample and its compiled geometry."""
from dataclasses import dataclass

from ..budget import Budget
from ..utterance import Utterance
from .geometry import Geometry, compile_geometry


@dataclass(frozen=True, slots=True)
class Prepared:
    sample: Utterance
    geometry: Geometry
    work_cells: int


def prepare_packed(sample: Utterance, budget: Budget, probe_limit: int) -> Prepared:
    # The effective score columns are needed even when few CTC states survive.
    score_cells = max(1, len(sample.scores)) * sample.vocabulary.size
    budget.check_sample(score_cells)
    geometry = compile_geometry(sample, probe_limit)
    cells = score_cells + (geometry.active_cells if geometry.rows else 1)
    budget.check_sample(cells)
    return Prepared(sample, geometry, cells)

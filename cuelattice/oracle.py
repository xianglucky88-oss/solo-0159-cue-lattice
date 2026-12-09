"""An independent, explicitly bounded enumerator for inspecting small inputs."""
from dataclasses import dataclass
from itertools import groupby, product
from math import fsum

from .budget import Budget, work_cells
from .collapse import collapse
from .emissions import Emissions
from .errors import BudgetExceeded, NoAlignment
from .logarithms import ZERO, logsumexp
from .utterance import Utterance
from .windows import Window, index_windows


@dataclass(frozen=True, slots=True)
class OracleResult:
    log_probability: float
    best_log_probability: float
    path_count: int


def fits(path: tuple[int, ...], blank: int, windows: dict[int, Window]) -> bool:
    frame = position = 0
    for label, run in groupby(path):
        stop = frame + sum(1 for _ in run)
        if label != blank:
            window = windows.get(position)
            if window is not None and (frame < window.start or stop > window.stop):
                return False
            position += 1
        frame = stop
    return True


def enumerate_paths(sample: Utterance, *, budget: Budget = Budget()) -> OracleResult:
    width, frames = sample.vocabulary.size, len(sample.scores)
    budget.check_sample(work_cells(frames, len(sample.target), width))
    candidates = 1
    for _ in range(frames):
        candidates *= width
        if candidates > budget.oracle_paths:
            raise BudgetExceeded("exhaustive path count exceeds the oracle limit")
    emissions = Emissions.from_sample(sample)
    windows = index_windows(sample.windows, len(sample.target), frames)
    blank = sample.vocabulary.blank
    total = best = ZERO
    count = 0
    for path in product(range(width), repeat=frames):
        if collapse(path, blank) != sample.target or not fits(path, blank, windows):
            continue
        weight = fsum(row[label] for row, label in zip(emissions.rows, path, strict=True))
        count += 1
        total = logsumexp((total, weight))
        best = max(best, weight)
    if not count:
        raise NoAlignment("exhaustive enumeration found no legal path")
    return OracleResult(total, best, count)

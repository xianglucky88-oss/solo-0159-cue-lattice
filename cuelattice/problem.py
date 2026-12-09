"""Prepare exactly one bound, feasible dynamic-programming problem."""
from dataclasses import dataclass

from .budget import Budget, work_cells
from .emissions import Emissions
from .errors import NoAlignment
from .graph import Graph, build_graph
from .reachability import allowed, min_frames, verify_feasible
from .utterance import Utterance
from .windows import Window, index_windows


@dataclass(slots=True)
class Problem:
    graph: Graph
    emissions: Emissions
    windows: dict[int, Window]

    def weight(self, frame: int, state: int) -> float:
        if not allowed(state, frame, self.windows):
            return float("-inf")
        return self.emissions.rows[frame][self.graph.classes[state]]

    @property
    def frames(self) -> int:
        return len(self.emissions.rows)


def prepare(sample: Utterance, budget: Budget) -> Problem:
    frames = len(sample.scores)
    budget.check_sample(work_cells(frames, len(sample.target), sample.vocabulary.size))
    emissions = Emissions.from_sample(sample)
    if frames < min_frames(sample.target):
        raise NoAlignment("insufficient frames for the target and required blank separators")
    graph = build_graph(sample.target, sample.vocabulary.blank)
    windows = index_windows(sample.windows, len(sample.target), frames)
    verify_feasible(graph, frames, windows)
    return Problem(graph, emissions, windows)

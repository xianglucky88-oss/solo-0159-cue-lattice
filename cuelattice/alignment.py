"""Public maximum-probability alignment for a fixed target."""
from dataclasses import dataclass

from .budget import Budget
from .problem import prepare
from .segments import Segment, segments
from .utterance import Utterance
from .viterbi import best_path


@dataclass(frozen=True, slots=True)
class Alignment:
    log_probability: float
    frame_labels: tuple[int, ...]
    segments: tuple[Segment, ...]


def align(sample: Utterance, *, budget: Budget = Budget()) -> Alignment:
    problem = prepare(sample, budget)
    weight, path = best_path(problem)
    classes = problem.graph.classes
    return Alignment(weight, tuple(classes[state] for state in path), segments(path, classes))

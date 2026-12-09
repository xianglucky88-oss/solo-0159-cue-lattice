"""Derivative of constrained CTC negative log likelihood by frame logits."""
from .occupancy import by_class
from .problem import Problem


def frame_gradient(states: tuple[int, ...], masses: tuple[float, ...],
                   probabilities: tuple[float, ...]) -> tuple[float, ...]:
    occupied = by_class(states, masses, len(probabilities))
    return tuple(p - q for p, q in zip(probabilities, occupied, strict=True))


def logits_gradient(problem: Problem, marginals: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    return tuple(frame_gradient(problem.graph.classes, masses, problem.emissions.probabilities(frame))
                 for frame, masses in enumerate(marginals))

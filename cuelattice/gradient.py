"""Derivative of constrained CTC negative log likelihood by frame logits."""
from .occupancy import by_class
from .problem import Problem


def logits_gradient(problem: Problem, marginals: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    gradients = []
    for frame, masses in enumerate(marginals):
        probabilities = problem.emissions.probabilities(frame)
        occupied = by_class(problem.graph.classes, masses, len(probabilities))
        gradients.append(tuple(p - q for p, q in zip(probabilities, occupied, strict=True)))
    return tuple(gradients)

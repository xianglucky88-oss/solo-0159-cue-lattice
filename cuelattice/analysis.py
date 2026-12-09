"""Complete likelihood, occurrence-state posteriors, and gradient for a sample."""
from dataclasses import dataclass

from .backward import backward_rows
from .budget import Budget
from .forward import forward_rows, terminal_mass
from .gradient import logits_gradient
from .posterior import state_mass
from .problem import prepare
from .utterance import Utterance


@dataclass(frozen=True, slots=True)
class Analysis:
    loss: float
    state_classes: tuple[int, ...]
    state_marginals: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[float, ...], ...]


def analyze(sample: Utterance, *, budget: Budget = Budget()) -> Analysis:
    problem = prepare(sample, budget)
    prefix = tuple(forward_rows(problem))
    suffix = backward_rows(problem)
    marginals = tuple(state_mass(a, b) for a, b in zip(prefix, suffix, strict=True))
    return Analysis(-terminal_mass(problem, prefix[-1] if prefix else ()), problem.graph.classes,
                    marginals, logits_gradient(problem, marginals))

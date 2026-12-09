"""Likelihood-only API using a rolling lattice frontier."""
from .budget import Budget
from .forward import forward_rows, terminal_mass
from .problem import prepare
from .utterance import Utterance


def score(sample: Utterance, *, budget: Budget = Budget()) -> float:
    """Return negative log likelihood over all admissible frame paths."""
    problem = prepare(sample, budget)
    last = ()
    for last in forward_rows(problem):
        pass
    return -terminal_mass(problem, last)

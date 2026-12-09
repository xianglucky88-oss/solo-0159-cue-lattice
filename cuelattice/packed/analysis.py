"""Expose packed occurrence marginals and gradients in original class order."""
from dataclasses import dataclass
from math import exp

from ..budget import Budget
from ..gradient import frame_gradient
from ..posterior import state_mass
from ..utterance import Utterance
from .geometry import DEFAULT_PROBE_LIMIT
from .messages import forward_trace, reverse_messages
from .prepared import Prepared, prepare_packed


@dataclass(frozen=True, slots=True)
class PackedRow:
    states: tuple[int, ...]
    probabilities: tuple[float, ...]
    gradient: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PackedAnalysis:
    loss: float
    state_classes: tuple[int, ...]
    rows: tuple[PackedRow, ...]
    work_cells: int
    probes: int


def analyze_prepared(prepared: Prepared) -> PackedAnalysis:
    trace = forward_trace(prepared)
    classes = prepared.geometry.graph.classes
    rows = []
    for frame, suffix, emissions in reverse_messages(prepared):
        states = prepared.geometry.rows[frame]
        prefix = trace.prefixes[frame]
        masses = state_mass(tuple(prefix[state] for state in states), tuple(suffix[state] for state in states))
        gradient = frame_gradient(tuple(classes[state] for state in states), masses,
                                  tuple(exp(value) for value in emissions))
        rows.append(PackedRow(states, masses, gradient))
    rows.reverse()
    return PackedAnalysis(-trace.log_mass, classes, tuple(rows), prepared.work_cells, prepared.geometry.probes)


def analyze_packed(sample: Utterance, *, budget: Budget = Budget(),
                   probe_limit: int = DEFAULT_PROBE_LIMIT) -> PackedAnalysis:
    return analyze_prepared(prepare_packed(sample, budget, probe_limit))

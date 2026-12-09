"""Describe each occurrence's posterior frame support for labeling review."""
from dataclasses import dataclass
from math import fsum

from .analysis import analyze
from .budget import Budget
from .utterance import Utterance


@dataclass(frozen=True, slots=True)
class OccurrenceEvidence:
    position: int
    label: int
    expected_frames: float
    centroid: float
    peak_frame: int


def occurrence_evidence(sample: Utterance, *, budget: Budget = Budget()) -> tuple[OccurrenceEvidence, ...]:
    analysis = analyze(sample, budget=budget)
    evidence = []
    for position, label in enumerate(sample.target):
        masses = tuple(row[2 * position + 1] for row in analysis.state_marginals)
        duration = fsum(masses)
        centroid = fsum(index * mass for index, mass in enumerate(masses)) / duration
        peak = max(range(len(masses)), key=masses.__getitem__)
        evidence.append(OccurrenceEvidence(position, label, duration, centroid, peak))
    return tuple(evidence)

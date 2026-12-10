"""Independent bounded enumeration reference for the rule-QC semantics.

This module deliberately does not share the engine's dynamic program: it
enumerates every raw frame path for small inputs, derives the CTC-collapsed
sequence and maximal keyword runs directly, and accumulates probability-space
masses with :func:`math.fsum`.  It is the independent reference used by the
local verification suite.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, fsum

from ..collapse import collapse
from ..normalization import log_softmax
from .graph import CompiledGraph
from .witness import iter_keyword_runs, segment_is_witness


@dataclass(frozen=True, slots=True)
class OracleRuleQC:
    compliance_probability: float
    compliance_log_probability: float
    loss: float
    rule_probabilities: tuple[float, ...]
    rule_masses: tuple[float, ...]
    frame_posteriors: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[float, ...], ...]
    path_count: int
    compliant_path_count: int


def oracle_rule_qc(*, vocabulary, scores, keyword: int, windows,
                   graphs: tuple[CompiledGraph, ...] | list,
                   path_limit: int = 200_000) -> OracleRuleQC:
    """Brute-force reference for one recording."""
    width = vocabulary.size
    blank = vocabulary.blank
    frames = len(scores)
    graphs = tuple(graphs)
    windows = tuple(windows)
    log_rows = tuple(log_softmax(tuple(row)) for row in scores)
    soft_rows = tuple(tuple(exp(value) for value in row) for row in log_rows)

    total_candidates = width ** frames if frames else 1
    if total_candidates > path_limit:
        raise ValueError(f"oracle path count {total_candidates} exceeds limit {path_limit}")

    compliance_mass_terms: list[float] = []
    rule_mass_terms = [[] for _ in graphs]
    frame_mass_terms: list[list[list[float]]] = [
        [[] for _ in range(width)] for _ in range(frames)]
    compliant_count = 0
    path_count = 0

    for path in product(range(width), repeat=frames):
        path_count += 1
        collapsed = collapse(path, blank)
        accepted = tuple(graph.accepts_sequence(collapsed) for graph in graphs)
        if not any(accepted):
            continue
        witnessed = any(
            segment_is_witness(start, stop, windows)
            for start, stop in iter_keyword_runs(path, keyword)
        )
        if not witnessed:
            continue
        log_weight = fsum(log_rows[frame][label] for frame, label in enumerate(path))
        weight = exp(log_weight)
        compliant_count += 1
        compliance_mass_terms.append(weight)
        for index, is_accepted in enumerate(accepted):
            if is_accepted:
                rule_mass_terms[index].append(weight)
        for frame, label in enumerate(path):
            frame_mass_terms[frame][label].append(weight)

    compliance_mass = fsum(compliance_mass_terms)
    rule_masses = tuple(fsum(terms) for terms in rule_mass_terms)
    if compliance_mass <= 0.0:
        raise ValueError("oracle found no compliant path")

    rule_probabilities = tuple(mass / compliance_mass for mass in rule_masses)
    posteriors = tuple(
        tuple(fsum(frame_mass_terms[frame][label]) / compliance_mass
              for label in range(width))
        for frame in range(frames)
    )
    gradients = tuple(
        tuple(soft_rows[frame][label] - posteriors[frame][label] for label in range(width))
        for frame in range(frames)
    )
    return OracleRuleQC(
        compliance_probability=compliance_mass,
        compliance_log_probability=__import__("math").log(compliance_mass),
        loss=-__import__("math").log(compliance_mass),
        rule_probabilities=rule_probabilities,
        rule_masses=rule_masses,
        frame_posteriors=posteriors,
        gradient=gradients,
        path_count=path_count,
        compliant_path_count=compliant_count,
    )

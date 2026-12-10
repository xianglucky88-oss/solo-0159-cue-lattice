"""Log-domain forward/backward engine for rule-union compliance.

The DP streams the *raw* frame label path and tracks a joint state:

``(product_dfa_state, previous_raw_label, witness_latched, window_mask)``

* the product DFA runs all applicable rule graphs in parallel, each with an
  implicit dead sink for unknown transitions, so its accepting predicate is
  exactly the union of the rule languages;
* the previous raw label detects CTC run boundaries (a collapsed symbol is
  appended only when a non-blank label starts a new maximal raw run);
* the witness tracker records whether a maximal keyword run was fully
  contained in one of the declared half-open windows.

All masses are computed in log space with stabilized log-sum-exp, and the
frame gradients are the exact derivative of the compliance negative
log-likelihood w.r.t. the raw frame logits: ``softmax(logits) - posterior``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite

from ..logarithms import ZERO, logsumexp
from ..normalization import log_softmax
from .graph import CompiledGraph
from .witness import KeywordWindow, extend_mask, start_mask

DEAD = -1


@dataclass(frozen=True, slots=True)
class ComplianceAnalysis:
    """Complete per-recording compliance computation."""

    key: str | None
    frames: int
    class_count: int
    blank: int
    keyword: int
    windows: tuple[KeywordWindow, ...]
    graphs: tuple[CompiledGraph, ...]
    compliance_log_mass: float
    compliance_probability: float
    loss: float
    rule_log_masses: tuple[float, ...]
    rule_probabilities: tuple[float, ...]
    frame_posteriors: tuple[tuple[float, ...], ...]
    gradient: tuple[tuple[float, ...], ...]

    @property
    def feasible(self) -> bool:
        return self.compliance_log_mass != ZERO and isfinite(self.compliance_log_mass)

    @property
    def compliance_loss(self) -> float:
        return self.loss

    @property
    def compliance(self) -> float:
        return self.compliance_probability

    @property
    def probability(self) -> float:
        return self.compliance_probability

    @property
    def nll(self) -> float:
        return self.loss

    @property
    def log_probability(self) -> float:
        return self.compliance_log_mass

    @property
    def acceptance_probabilities(self) -> tuple[float, ...]:
        return self.rule_probabilities

    @property
    def rule_acceptance_probabilities(self) -> tuple[float, ...]:
        return self.rule_probabilities


def _initial_state(graphs: tuple[CompiledGraph, ...], class_count: int) -> tuple:
    return (tuple(graph.start for graph in graphs), class_count, 0, 0)


def _advance(state: tuple, label: int, frame: int, *, blank: int, keyword: int,
             windows: tuple[KeywordWindow, ...], graphs: tuple[CompiledGraph, ...]) -> tuple:
    q, previous, witnessed, mask = state

    # --- CTC collapse -> rule DFA product ---------------------------------
    if label == blank or label == previous:
        q_next = q
    else:
        q_next = tuple(
            DEAD if component == DEAD else graph.maps[component].get(label, DEAD)
            for component, graph in zip(q, graphs, strict=True)
        )

    # --- keyword witness tracking -----------------------------------------
    if witnessed:
        # A witness already exists; further runs cannot change the outcome.
        return (q_next, label, 1, 0)

    if label == keyword:
        if previous == keyword:
            mask_next = extend_mask(mask, frame, windows)
        else:
            mask_next = start_mask(frame, windows)
        return (q_next, label, 0, mask_next)

    if previous == keyword and mask:
        # The current keyword run ends at this frame: [run_start, frame) is
        # fully inside a window whose bit survived the frame checks.
        return (q_next, label, 1, 0)

    return (q_next, label, 0, 0)


def _witness_final(state: tuple, keyword: int) -> bool:
    _, previous, witnessed, mask = state
    return bool(witnessed) or (previous == keyword and mask != 0)


def _union_accepted(state: tuple, graphs: tuple[CompiledGraph, ...]) -> bool:
    q = state[0]
    return any(component != DEAD and component in graph.accepting
               for component, graph in zip(q, graphs, strict=True))


def _rule_accepted(rule_index: int, state: tuple, graphs: tuple[CompiledGraph, ...]) -> bool:
    component = state[0][rule_index]
    return component != DEAD and component in graphs[rule_index].accepting


def analyze_compliance(*, key: str | None = None, vocabulary: object,
                       scores: tuple[tuple[float, ...], ...] | list,
                       keyword: int, windows: tuple[KeywordWindow, ...],
                       graphs: tuple[CompiledGraph, ...] | list) -> ComplianceAnalysis:
    """Run the joint DP for one recording and return all reported quantities."""
    vocab = vocabulary
    class_count = vocab.size
    blank = vocab.blank
    frames = len(scores)
    graphs = tuple(graphs)
    windows = tuple(windows)
    log_rows = tuple(log_softmax(tuple(float(value) for value in row)) for row in scores)
    probs_rows = tuple(tuple(exp(value) for value in row) for row in log_rows)

    empty_gradient = tuple(tuple(0.0 for _ in range(class_count)) for _ in range(frames))
    if frames == 0 or not graphs:
        return ComplianceAnalysis(
            key, frames, class_count, blank, keyword, windows, graphs,
            ZERO, 0.0, float("inf"), (ZERO,) * len(graphs),
            (0.0,) * len(graphs), (), empty_gradient)

    initial = _initial_state(graphs, class_count)

    # Forward rows: alpha[f][state-after-frame-f] = log mass of prefixes.
    alpha: list[dict[tuple, float]] = []
    previous_row = {initial: 0.0}
    for frame in range(frames):
        log_emission = log_rows[frame]
        terms_by_state: dict[tuple, list[float]] = {}
        for state, mass in previous_row.items():
            for label in range(class_count):
                nxt = _advance(state, label, frame, blank=blank, keyword=keyword,
                               windows=windows, graphs=graphs)
                terms_by_state.setdefault(nxt, []).append(mass + log_emission[label])
        current_row = {state: logsumexp(terms) for state, terms in terms_by_state.items()}
        alpha.append(current_row)
        previous_row = current_row

    final_row = alpha[-1]

    # Compliance terminal predicate: union accepted AND witness exists.
    def compliant_final(state: tuple) -> bool:
        return _union_accepted(state, graphs) and _witness_final(state, keyword)

    log_compliance = logsumexp(mass for state, mass in final_row.items() if compliant_final(state))
    feasible = log_compliance != ZERO

    # Per-rule numerator masses: A_r intersect the witness event.
    rule_log_masses: list[float] = []
    for rule_index in range(len(graphs)):
        terms = [mass for state, mass in final_row.items()
                 if _rule_accepted(rule_index, state, graphs) and _witness_final(state, keyword)]
        rule_log_masses.append(logsumexp(terms))

    if not feasible:
        return ComplianceAnalysis(
            key, frames, class_count, blank, keyword, windows, graphs,
            ZERO, 0.0, float("inf"), tuple(rule_log_masses),
            (0.0,) * len(graphs), (), empty_gradient)

    compliance_probability = exp(log_compliance)
    loss = -log_compliance
    rule_probabilities = tuple(
        min(1.0, max(0.0, exp(log_mass - log_compliance))) if log_mass != ZERO else 0.0
        for log_mass in rule_log_masses
    )

    # Backward rows constrained to compliant terminal states.
    beta: list[dict[tuple, float] | None] = [None] * frames
    beta_last = {state: (0.0 if compliant_final(state) else ZERO) for state in final_row}
    beta[frames - 1] = beta_last
    for frame in range(frames - 2, -1, -1):
        next_beta = beta[frame + 1]
        next_log_emission = log_rows[frame + 1]
        beta_row: dict[tuple, float] = {}
        for state in alpha[frame]:
            terms: list[float] = []
            for label in range(class_count):
                nxt = _advance(state, label, frame + 1, blank=blank, keyword=keyword,
                               windows=windows, graphs=graphs)
                suffix = next_beta.get(nxt, ZERO)  # type: ignore[union-attr]
                if suffix != ZERO:
                    terms.append(next_log_emission[label] + suffix)
            beta_row[state] = logsumexp(terms)
        beta[frame] = beta_row

    # Frame label posteriors under the compliant event and exact logits gradient.
    posteriors: list[tuple[float, ...]] = []
    gradients: list[tuple[float, ...]] = []
    for frame in range(frames):
        alpha_prev = alpha[frame - 1] if frame > 0 else {initial: 0.0}
        beta_row = beta[frame]
        terms_by_label: list[list[float]] = [[] for _ in range(class_count)]
        log_emission = log_rows[frame]
        for state, prefix_mass in alpha_prev.items():
            for label in range(class_count):
                nxt = _advance(state, label, frame, blank=blank, keyword=keyword,
                               windows=windows, graphs=graphs)
                suffix_mass = beta_row.get(nxt, ZERO)  # type: ignore[union-attr]
                if suffix_mass == ZERO:
                    continue
                terms_by_label[label].append(prefix_mass + log_emission[label] + suffix_mass)
        log_marginals = [logsumexp(terms) for terms in terms_by_label]
        peak = max(log_marginals)
        if peak == ZERO:
            posterior = (0.0,) * class_count
        else:
            shifted = tuple(exp(value - peak) for value in log_marginals)
            total = fsum(shifted)
            posterior = tuple(value / total for value in shifted)
        posteriors.append(posterior)
        probabilities = probs_rows[frame]
        gradients.append(tuple(probabilities[label] - posterior[label]
                               for label in range(class_count)))

    return ComplianceAnalysis(
        key, frames, class_count, blank, keyword, windows, graphs,
        log_compliance, compliance_probability, loss, tuple(rule_log_masses),
        rule_probabilities, tuple(posteriors), tuple(gradients))

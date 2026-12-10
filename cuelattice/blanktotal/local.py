"""Worker-local blank-count forward/backward DP and score-attributed gradients.

A worker owns one utterance's raw frame rows.  It never shares them: the only
coordinator-facing output is the blank-count polynomial in
:mod:`cuelattice.blanktotal.messages`.  The forward and backward messages track
the number of occupied blank states explicitly, so every path is weighted by
both its CTC path weight and its exact blank-frame count.
"""
from dataclasses import dataclass
from math import exp

from ..budget import Budget, work_cells
from ..emissions import Emissions
from ..errors import NoAlignment
from ..graph import build_graph
from ..logarithms import ZERO, logsumexp
from ..reachability import allowed, min_frames, verify_feasible
from ..windows import index_windows
from .messages import BlankTotalMessage
from .polynomial import Polynomial, add_into

# A per-state vector of log weights indexed by blank count.
CountRow = tuple[Polynomial, ...]


def _empty_states(size: int) -> list[Polynomial]:
    return [{} for _ in range(size)]


def _shift(polynomial: Polynomial) -> Polynomial:
    """Add one blank frame to every path represented by a state message."""
    return {degree + 1: weight for degree, weight in polynomial.items()}


@dataclass(frozen=True, slots=True)
class LocalBlankTotal:
    key: str
    frames: int
    class_count: int
    graph_classes: tuple[int, ...]
    blank: int
    forward: tuple[CountRow, ...]
    backward: tuple[CountRow, ...]
    terminal: Polynomial
    emissions: Emissions
    windows: dict

    def message(self) -> BlankTotalMessage:
        return BlankTotalMessage(self.key, self.frames, dict(self.terminal))


@dataclass(frozen=True, slots=True)
class BlankTotalWorker:
    """Handle for one worker; the bound local trace stays on this worker."""

    local: LocalBlankTotal

    @property
    def key(self) -> str:
        return self.local.key

    def message(self) -> BlankTotalMessage:
        return self.local.message()

    def gradient(self, global_log_mass: float, target_blank: int, *,
                 scale: float = 1.0,
                 complement: Polynomial | None = None) -> tuple[tuple[float, ...], ...]:
        """Derive this worker's gradient of the constrained batch NLL.

        ``global_log_mass`` is the log partition function over the whole batch
        after enforcing the global blank total and ``target_blank`` is the QC
        total.  ``complement`` is the blank-count polynomial of every *other*
        identity; it is required in a multi-worker batch so a local state joint
        is weighted by the ways the remaining workers supply the complementary
        blank count.  A standalone batch (one worker) uses the empty product.
        Only raw scores on this worker are read, so the result returns to the
        owning worker.
        """
        return constrained_gradient(self.local, global_log_mass, target_blank, scale,
                                    complement if complement is not None else {0: 0.0})

    def marginals(self, global_log_mass: float, target_blank: int, *,
                  complement: Polynomial | None = None) -> tuple[tuple[float, ...], ...]:
        """Occurrence-state posteriors conditioned on the global blank event.

        Useful for audits: rows are aligned to the compiled CTC states in
        ``local.graph_classes`` and each row sums to one.  Raw scores remain on
        this worker.
        """
        return constrained_marginals(self.local, target_blank, global_log_mass,
                                     complement if complement is not None else {0: 0.0})


def blank_total_worker(sample, *, budget: Budget = Budget()) -> BlankTotalWorker:
    frames = len(sample.scores)
    budget.check_sample(work_cells(frames, len(sample.target), sample.vocabulary.size) * max(1, frames + 1))
    emissions = Emissions.from_sample(sample)
    if frames < min_frames(sample.target):
        raise NoAlignment("insufficient frames for the target and required blank separators")
    graph = build_graph(sample.target, sample.vocabulary.blank)
    windows = index_windows(sample.windows, len(sample.target), frames)
    verify_feasible(graph, frames, windows)

    # Zero effective frames are only legal with an empty target: the unique
    # empty path uses zero blanks and has unit weight, and there is no gradient.
    if frames == 0:
        terminal: Polynomial = {0: 0.0}
        local = LocalBlankTotal(sample.key, frames, sample.vocabulary.size, graph.classes,
                                sample.vocabulary.blank, (), (), terminal, emissions, windows)
        return BlankTotalWorker(local)

    forward = _forward(graph, emissions, windows)
    terminal = {}
    for state in graph.ends:
        for degree, weight in forward[-1][state].items():
            add_into(terminal, degree, weight)
    if not terminal:
        raise NoAlignment("the target windows admit no complete CTC path")
    backward = _backward(graph, emissions, windows, terminal)
    local = LocalBlankTotal(sample.key, frames, sample.vocabulary.size, graph.classes,
                            sample.vocabulary.blank, tuple(forward), tuple(backward),
                            terminal, emissions, windows)
    return BlankTotalWorker(local)


def _is_blank_state(state: int) -> bool:
    return state % 2 == 0


def _forward(graph, emissions: Emissions, windows) -> list[CountRow]:
    state_count = len(graph.classes)
    previous = _empty_states(state_count)
    rows: list[CountRow] = []
    for frame in range(len(emissions.rows)):
        current = _empty_states(state_count)
        for state in range(state_count):
            weight = _state_weight(graph, emissions, windows, frame, state)
            if weight == ZERO:
                continue
            if frame == 0:
                if state in graph.starts:
                    degree = 1 if _is_blank_state(state) else 0
                    current[state][degree] = weight
                continue
            merged: Polynomial = {}
            for origin in graph.predecessors[state]:
                for degree, path_weight in previous[origin].items():
                    add_into(merged, degree, path_weight)
            if not merged:
                continue
            if _is_blank_state(state):
                merged = _shift(merged)
            current[state] = {degree: path_weight + weight for degree, path_weight in merged.items()}
        rows.append(tuple(current))
        previous = current
    return rows


def _backward(graph, emissions: Emissions, windows, terminal: Polynomial) -> list[CountRow]:
    """End-exclusive suffix weights: blank mass strictly after frame ``t``.

    ``backward[t][s]`` at degree ``b`` is the total weight of every suffix that
    starts in state ``s`` at the end of frame ``t`` and occupies exactly ``b``
    blank frames on frames ``t+1 .. T-1``.  Frame ``t``'s own emission is never
    included, so joining forward and backward at a frame counts that frame once.
    At the final frame the zero-length suffix of an accepting state is the
    empty path (degree zero, weight one); non-terminal states cannot finish.
    """
    state_count = len(graph.classes)
    frames = len(emissions.rows)
    suffix = _empty_states(state_count)
    rows: list[CountRow] = []
    for frame in range(frames - 1, -1, -1):
        if frame == frames - 1:
            for state in graph.ends:
                suffix[state] = {0: 0.0}
        else:
            updated = _empty_states(state_count)
            for state in range(state_count):
                merged: Polynomial = {}
                for destination in graph.successors[state]:
                    weight = _state_weight(graph, emissions, windows, frame + 1, destination)
                    if weight == ZERO:
                        continue
                    for degree, suffix_weight in suffix[destination].items():
                        degree_next = degree + (1 if _is_blank_state(destination) else 0)
                        add_into(merged, degree_next, suffix_weight + weight)
                updated[state] = merged
            suffix = updated
        rows.append(tuple(suffix))
    rows.reverse()
    return rows


def _state_weight(graph, emissions: Emissions, windows, frame: int, state: int) -> float:
    if not allowed(state, frame, windows):
        return ZERO
    return emissions.rows[frame][graph.classes[state]]


def constrained_marginals(local: LocalBlankTotal, target_blank: int,
                          global_log_mass: float,
                          complement: Polynomial) -> tuple[tuple[float, ...], ...]:
    """Per-state conditional posteriors on the global blank-total event.

    A local state joint only sums this worker's paths.  In a distributed batch
    it must be multiplied by the other workers' mass at the complementary blank
    count; dividing by the coordinator's global mass then gives the true
    posterior, and the per-frame state masses sum to one.
    """
    marginals = []
    for frame in range(local.frames):
        joints = []
        for state in range(len(local.graph_classes)):
            joint = _state_joint(local, frame, state, target_blank, complement)
            joints.append(joint)
        # Normalize directly against the coordinator's global log mass.  The
        # state joints already partition every admissible batch alignment, so
        # their exponentials sum to one; a second renormalization would hide
        # bugs and bias the gradient away from the finite-difference reference.
        masses = tuple(exp(joint - global_log_mass) for joint in joints)
        marginals.append(masses)
    return tuple(marginals)


def _state_joint(local: LocalBlankTotal, frame: int, state: int,
                 target_blank: int, complement: Polynomial) -> float:
    alpha = local.forward[frame][state]
    beta = local.backward[frame][state]
    if not alpha or not beta:
        return ZERO
    # Alpha counts blanks on frames 0..t (including frame t); beta counts
    # blanks strictly after t.  A joined local path therefore uses
    # degree_alpha + degree_beta blanks, and the other identities must supply
    # the remainder to reach the QC total.
    joint = ZERO
    for degree_alpha, weight_alpha in alpha.items():
        for degree_beta, weight_beta in beta.items():
            other_mass = complement.get(target_blank - degree_alpha - degree_beta)
            if other_mass is None:
                continue
            value = weight_alpha + weight_beta + other_mass
            joint = value if joint == ZERO else logsumexp((joint, value))
    return joint


def constrained_gradient(local: LocalBlankTotal, global_log_mass: float,
                         target_blank: int, scale: float,
                         complement: Polynomial) -> tuple[tuple[float, ...], ...]:
    from ..occupancy import by_class

    if local.frames == 0:
        return ()
    marginals = constrained_marginals(local, target_blank, global_log_mass, complement)
    rows = []
    for frame, masses in enumerate(marginals):
        probabilities = local.emissions.probabilities(frame)
        occupied = by_class(local.graph_classes, masses, local.class_count)
        rows.append(tuple((probability - mass) * scale
                          for probability, mass in zip(probabilities, occupied, strict=True)))
    return tuple(rows)

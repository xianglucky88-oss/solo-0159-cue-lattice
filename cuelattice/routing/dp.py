"""Joint lattice DP for multi-channel route compliance.

The latent complete route and the CTC alignment are traversed in one lattice:
a frame configuration is ``(q, c, b)`` where ``q`` is the CTC occurrence
state, ``c`` the channel selected at this frame and ``b`` the number of
channel switches used so far.  Complexity is
``O(T * Q * C * (K+1) * fan-in)`` -- route enumeration is never required.

The forward mass is exactly ``Z = sum_{r in R} L_r`` where ``R`` is the set of
routes satisfying availability and the switch cap and ``L_r`` is the
window-constrained CTC likelihood of the transcript under route ``r``.
"""
from dataclasses import dataclass
from math import exp, fsum

from ..logarithms import ZERO, logsumexp
from .prepare import Prepared, ensure_transcript_solution


@dataclass(frozen=True, slots=True)
class DpOutcome:
    log_mass: float
    channel_posteriors: tuple[tuple[float, ...], ...]   # T x C
    gradient: tuple[tuple[tuple[float, ...], ...], ...]  # C x T x V (recording loss)
    active_slots: tuple[tuple[bool, ...], ...]          # T x C on a compliant route
    frame_log_normalizers: tuple[float, ...]


def run_dp(prepared: Prepared) -> DpOutcome:
    """Run the joint forward/backward pass and derive posteriors and gradients."""
    T, C, V, Q, Bd = prepared.T, prepared.C, prepared.V, prepared.Q, prepared.Bd
    graph = prepared.graph
    logp = prepared.logp
    prob = prepared.prob
    avail = prepared.avail
    state_allowed = prepared.state_allowed
    stride = prepared.stride
    neg = ZERO

    if T == 0:
        # The empty axis has one empty route; the empty target gives mass 0.
        if not prepared.recording.target:
            zeros_c = tuple((0.0,) * C for _ in ())
            grad = tuple(tuple(() for _ in range(T)) for _ in range(C))
            active = tuple(tuple(False for _ in range(C)) for _ in range(T))
            return DpOutcome(0.0, (), grad, active, ())
        ensure_transcript_solution(prepared, ZERO)  # raises TranscriptNoSolution
        raise AssertionError("unreachable")

    avail_prev_mask = [tuple(c in avail[t - 1] for c in range(C)) for t in range(1, T)]

    # ---------------------------------------------------------------- forward
    forward: list[list[float]] = []
    first = [neg] * stride
    for q in graph.starts:
        if not state_allowed[0][q]:
            continue
        class_k = graph.classes[q]
        q_base = q * C * Bd
        for c in avail[0]:
            first[q_base + c * Bd] = logp[c][0][class_k]  # b == 0
    forward.append(first)

    for t in range(1, T):
        previous = forward[-1]
        current = [neg] * stride
        allowed_here = state_allowed[t]
        channels_here = avail[t]
        channels_prev = avail[t - 1]
        prev_mask = avail_prev_mask[t - 1]
        for q in range(Q):
            if not allowed_here[q]:
                continue
            class_k = graph.classes[q]
            q_base = q * C * Bd
            predecessors = graph.predecessors[q]
            for c in channels_here:
                emission = logp[c][t][class_k]
                c_base = q_base + c * Bd
                same_available = prev_mask[c]
                for b in range(Bd):
                    incoming: list[float] = []
                    # Last transition keeps the same channel: switch count b.
                    if same_available:
                        offset = c * Bd + b
                        for qp in predecessors:
                            value = previous[qp * C * Bd + offset]
                            if value != neg:
                                incoming.append(value)
                    # Last transition switches from another previous channel:
                    # the previous switch count was b - 1.
                    if b >= 1:
                        prev_b = b - 1
                        for cp in channels_prev:
                            if cp == c:
                                continue
                            offset = cp * Bd + prev_b
                            for qp in predecessors:
                                value = previous[qp * C * Bd + offset]
                                if value != neg:
                                    incoming.append(value)
                    if incoming:
                        current[c_base + b] = emission + logsumexp(incoming)
        forward.append(current)

    last_row = forward[-1]
    terminal_values = [
        last_row[(q * C + c) * Bd + b]
        for q in graph.ends
        for c in avail[T - 1]
        for b in range(Bd)
    ]
    log_mass = logsumexp(terminal_values)
    ensure_transcript_solution(prepared, log_mass)

    # --------------------------------------------------------------- backward
    beta = [neg] * stride
    for q in graph.ends:
        q_base = q * C * Bd
        for c in avail[T - 1]:
            c_base = q_base + c * Bd
            for b in range(Bd):
                beta[c_base + b] = 0.0

    channel_posteriors: list[list[float]] = [[0.0] * C for _ in range(T)]
    gradient: list[list[list[float]]] = [
        [[0.0] * V for _ in range(T)] for _ in range(C)
    ]
    active_slots: list[list[bool]] = [[False] * C for _ in range(T)]
    frame_norm_log: list[float] = []

    for t in range(T - 1, -1, -1):
        alpha = forward[t]
        channels_here = avail[t]
        allowed_here = state_allowed[t]

        # Collect every configuration lying on a complete compliant path.
        joints: list[tuple[int, int, int, int, float]] = []
        peak = neg
        for q in range(Q):
            q_base = q * C * Bd
            class_k = graph.classes[q]
            for c in channels_here:
                c_base = q_base + c * Bd
                for b in range(Bd):
                    index = c_base + b
                    a = alpha[index]
                    bmsg = beta[index]
                    if a == neg or bmsg == neg:
                        continue
                    joint = a + bmsg
                    joints.append((index, q, c, class_k, joint))
                    if joint > peak:
                        peak = joint
                    active_slots[t][c] = True

        if not joints:
            # log_mass is finite, so every frame must touch a complete path.
            raise RuntimeError(f"routing DP lost all mass at frame {t}")

        weights = [exp(joint - peak) for *_, joint in joints]
        total = fsum(weights)
        frame_norm_log.append(peak + _log(total))

        chan_mass = [0.0] * C
        class_occ: list[list[float]] = [[0.0] * V for _ in range(C)]
        for (_, q, c, class_k, joint), weight in zip(joints, weights, strict=True):
            gamma = weight / total
            if gamma == 0.0:
                continue
            chan_mass[c] += gamma
            class_occ[c][class_k] += gamma

        for c in channels_here:
            pi = chan_mass[c]
            channel_posteriors[t][c] = pi
            softmax_row = prob[c][t]
            grad_row = gradient[c][t]
            occ_row = class_occ[c]
            for k in range(V):
                # d(-log Z)/d S[t,c,k] = p[t,c,k] * P(c_t=c|y) - occ[t,c,k]
                grad_row[k] = softmax_row[k] * pi - occ_row[k]

        if t > 0:
            beta = _backward_step(prepared, t, beta)

    # The reverse loop appended normalisers from T-1 down to 0.
    frame_norm_log.reverse()

    return DpOutcome(
        log_mass=log_mass,
        channel_posteriors=tuple(tuple(row) for row in channel_posteriors),
        gradient=tuple(tuple(tuple(row) for row in channel) for channel in gradient),
        active_slots=tuple(tuple(row) for row in active_slots),
        frame_log_normalizers=tuple(frame_norm_log),
    )


def _log(value: float) -> float:
    from math import log
    return log(value)


def _backward_step(prepared: Prepared, frame: int, beta_next: list[float]) -> list[float]:
    """Compute beta at ``frame - 1`` from the message at ``frame``.

    The emission of ``frame`` is added here because the message at ``frame``
    pairs with the forward row that already contains that frame's emission.
    """
    C, Q, Bd = prepared.C, prepared.Q, prepared.Bd
    graph = prepared.graph
    logp = prepared.logp
    avail = prepared.avail
    stride = prepared.stride
    neg = ZERO

    out = [neg] * stride
    next_channels = avail[frame]
    prev_channels = avail[frame - 1]
    next_mask = tuple(c in next_channels for c in range(C))
    # Emissions at ``frame`` are part of this suffix message, so window masking
    # must be applied here exactly as the forward pass applies it.
    allowed_here = prepared.state_allowed[frame]

    for qp in range(Q):
        successors = graph.successors[qp]
        qp_base = qp * C * Bd
        for cp in prev_channels:
            cp_base = qp_base + cp * Bd
            same_available = next_mask[cp]
            for bp in range(Bd):
                incoming: list[float] = []
                if same_available:
                    offset = cp * Bd + bp
                    for q in successors:
                        if not allowed_here[q]:
                            continue
                        value = beta_next[(q * C + cp) * Bd + bp]
                        if value != neg:
                            incoming.append(logp[cp][frame][graph.classes[q]] + value)
                if bp + 1 < Bd:
                    for c in next_channels:
                        if c == cp:
                            continue
                        offset = c * Bd + (bp + 1)
                        for q in successors:
                            if not allowed_here[q]:
                                continue
                            value = beta_next[(q * C + c) * Bd + (bp + 1)]
                            if value != neg:
                                incoming.append(logp[c][frame][graph.classes[q]] + value)
                if incoming:
                    out[cp_base + bp] = logsumexp(incoming)
    return out

"""Exact gradient of the teacher->student joint-start KL wrt student logits.

The adjoint seeds are the derivatives of the merged-cell KL with respect to
each student frame-cell log mass.  They are propagated backward through the
tagged start DP, the scalar forward entry messages and the scalar suffix
backward messages.  Finally the log-softmax Jacobian converts log-emission
adjoints into derivatives with respect to the original frame scores.
"""
from math import exp, fsum

from ..logarithms import ZERO, logsumexp
from ..normalization import log_softmax
from .joint import JointDP, _entry_origins, _orientation_frames
from .joint import JointStartDistribution


def _add(table: dict[int, float], key: int, value: float) -> None:
    table[key] = table.get(key, 0.0) + value


def student_pair_gradient(dp: JointDP, teacher: JointStartDistribution) -> tuple[tuple[float, ...], ...]:
    """Gradient of ``KL(teacher_time_cells || student_time_cells)``.

    The returned rows cover the student's effective frames only; padding rows
    are added by :meth:`WorkerEnd.padded_gradient`.
    """
    end = dp.end
    frames = end.frames
    state_count = dp.lattice.states
    class_count = end.vocabulary.size
    graph = dp.lattice.graph
    weights = dp.lattice.weights
    forward = dp.forward
    backward = dp.backward
    tagged = dp.tagged
    pstart = dp.pstart
    sp = 2 * dp.p + 1
    sq = 2 * dp.q + 1
    origins_p = _entry_origins(graph, sp)
    origins_q = _entry_origins(graph, sq)

    def time_key_of(a_p: int, b_q: int) -> tuple[int, int]:
        frame_a, frame_b = _orientation_frames(dp, a_p, b_q)
        return (end.left_ns[frame_a], end.left_ns[frame_b])

    # Merged student time-key log probabilities and adjoint seeds on the
    # canonical frame-pair cells.  For a merged key the teacher mass is
    # distributed over student cells in proportion to the student's own mass.
    student_key_log: dict[tuple[int, int], float] = {}
    for (a_p, b_q), mass in dp.cells.items():
        key = time_key_of(a_p, b_q)
        log_probability = mass - dp.log_mass
        student_key_log[key] = logsumexp((student_key_log.get(key, ZERO), log_probability))

    cell_seed: dict[tuple[int, int], float] = {}
    beta = [[0.0] * state_count for _ in range(frames)]
    teacher_prob = {key: exp(value) for key, value in teacher.time_log.items()}
    for (a_p, b_q), mass in dp.cells.items():
        log_probability = mass - dp.log_mass
        student_cell_prob = exp(log_probability)
        key = time_key_of(a_p, b_q)
        merged_log = student_key_log[key]
        teacher_mass = teacher_prob.get(key, 0.0)
        target_share = teacher_mass * exp(log_probability - merged_log)
        seed = student_cell_prob - target_share
        cell_seed[(a_p, b_q)] = seed
        beta[b_q][sq] += seed

    adj_w = [[0.0] * state_count for _ in range(frames)]

    # --- Reverse the scalar suffix backward table -------------------------
    adj_b = [row[:] for row in beta]
    for frame in range(0, frames - 1):
        adjoint_row = adj_b[frame]
        suffix_row = backward[frame]
        for state in range(state_count):
            adjoint = adjoint_row[state]
            if adjoint == 0.0 or suffix_row[state] == ZERO:
                continue
            lse = suffix_row[state]
            for destination in graph.successors[state]:
                candidate = weights[frame + 1][destination] + backward[frame + 1][destination]
                if candidate == ZERO:
                    continue
                weight = exp(candidate - lse)
                contribution = adjoint * weight
                adj_w[frame + 1][destination] += contribution
                adj_b[frame + 1][destination] += contribution

    # --- Reverse the tagged two-start DP ----------------------------------
    adj_t: list[list[dict[int, float]]] = [
        [{} for _ in range(sq + 1)] for _ in range(frames)
    ]
    adj_pstart = [0.0] * frames

    # Seeds enter through the q first-entry readout.
    for (a_p, b_q), seed in cell_seed.items():
        if seed == 0.0:
            continue
        readout_mass = dp.cells[(a_p, b_q)] - backward[b_q][sq]
        adj_w[b_q][sq] += seed
        entry_lse = readout_mass - weights[b_q][sq]
        for origin in origins_q:
            origin_mass = tagged[b_q - 1][origin].get(a_p, ZERO)
            if origin_mass == ZERO or entry_lse == ZERO:
                continue
            weight = exp(origin_mass - entry_lse)
            _add(adj_t[b_q - 1][origin], a_p, seed * weight)

    for frame in range(frames - 1, 0, -1):
        tagged_frame = tagged[frame]
        adjoint_frame = adj_t[frame]
        weight_row = weights[frame]
        for state in range(sq + 1):
            adjoint_table = adjoint_frame[state]
            if not adjoint_table:
                continue
            if state == sp:
                for coordinate, adjoint in adjoint_table.items():
                    if coordinate == frame:
                        # The coordinate-frame slot is the p-entry injection.
                        adj_pstart[frame] += adjoint
                    else:
                        # T[frame][sp][a] = W[frame][sp] + T[frame-1][sp][a].
                        adj_w[frame][sp] += adjoint
                        _add(adj_t[frame - 1][sp], coordinate, adjoint)
                continue

            message_table = tagged_frame[state]
            for coordinate, adjoint in adjoint_table.items():
                message = message_table.get(coordinate, ZERO)
                if message == ZERO:
                    continue
                adj_w[frame][state] += adjoint
                entry_lse = message - weight_row[state]
                for origin in graph.predecessors[state]:
                    if origin > sq:
                        continue
                    origin_mass = tagged[frame - 1][origin].get(coordinate, ZERO)
                    if origin_mass == ZERO:
                        continue
                    weight = exp(origin_mass - entry_lse)
                    _add(adj_t[frame - 1][origin], coordinate, adjoint * weight)

    # Frame-zero tagged residual is exactly the p=0 injection leaf.
    for coordinate, adjoint in adj_t[0][sp].items():
        adj_pstart[0] += adjoint

    # --- Reverse the scalar forward table through p-entry masses ----------
    adj_f = [[0.0] * state_count for _ in range(frames)]
    for frame, adjoint in enumerate(adj_pstart):
        if adjoint == 0.0:
            continue
        if frame == 0:
            adj_f[0][sp] += adjoint
            continue
        p_entry = pstart[frame]
        adj_w[frame][sp] += adjoint
        entry_lse = p_entry - weights[frame][sp]
        for origin in origins_p:
            origin_mass = forward[frame - 1][origin]
            if origin_mass == ZERO:
                continue
            weight = exp(origin_mass - entry_lse)
            adj_f[frame - 1][origin] += adjoint * weight

    for frame in range(frames - 1, 0, -1):
        forward_row = forward[frame]
        adjoint_row = adj_f[frame]
        weight_row = weights[frame]
        for state in range(state_count):
            adjoint = adjoint_row[state]
            if adjoint == 0.0 or forward_row[state] == ZERO:
                continue
            adj_w[frame][state] += adjoint
            entry_lse = forward_row[state] - weight_row[state]
            for origin in graph.predecessors[state]:
                origin_mass = forward[frame - 1][origin]
                if origin_mass == ZERO:
                    continue
                weight = exp(origin_mass - entry_lse)
                adj_f[frame - 1][origin] += adjoint * weight

    for state in range(state_count):
        adj_w[0][state] += adj_f[0][state]

    # --- Log-softmax Jacobian back to the original raw scores -------------
    gradient = [[0.0] * class_count for _ in range(frames)]
    for frame in range(frames):
        class_adjoint = [0.0] * class_count
        for state in range(state_count):
            class_adjoint[graph.classes[state]] += adj_w[frame][state]
        log_probabilities = log_softmax(end.scores[frame])
        probabilities = [exp(value) for value in log_probabilities]
        total_adjoint = fsum(class_adjoint)
        for label in range(class_count):
            gradient[frame][label] = (
                class_adjoint[label] - probabilities[label] * total_adjoint
            )
    return tuple(tuple(row) for row in gradient)

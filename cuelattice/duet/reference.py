"""Independent bounded brute-force reference for the two-position start joint.

It enumerates raw frame class sequences exactly like the core oracle and maps
non-blank runs to transcription positions.  Used only by diagnostics and
tests; production paths use the dynamic program.
"""
from collections.abc import Sequence
from itertools import groupby, product
from math import exp, fsum

from ..collapse import collapse
from ..logarithms import ZERO, logsumexp
from ..normalization import log_softmax
from .end import WorkerEnd


def brute_joint_cells(end: WorkerEnd, positions: tuple[int, int]
                      ) -> tuple[dict[tuple[int, int], float], float]:
    """Return ``(canonical cell log masses {(p_frame,q_frame): logW}, log Z)``.

    Positions are sorted into transcription order for the canonical axes.
    """
    first, second = positions
    p, q = sorted((first, second))
    target = end.target
    blank = end.vocabulary.blank
    width = end.vocabulary.size
    frames = end.frames
    rows = tuple(log_softmax(row) for row in end.valid_scores)
    windows = end.window_index
    times = end.left_ns

    cells: dict[tuple[int, int], float] = {}
    total = ZERO
    for path in product(range(width), repeat=frames):
        if collapse(path, blank) != target:
            continue
        starts: dict[int, int] = {}
        position = 0
        frame = 0
        legal = True
        for label, run in groupby(path):
            run_length = sum(1 for _ in run)
            stop = frame + run_length
            if label != blank:
                window = windows.get(position)
                if window is not None:
                    for occupied in range(frame, stop):
                        if not window.contains_left(times[occupied]):
                            legal = False
                            break
                if legal:
                    starts[position] = frame
                position += 1
            frame = stop
            if not legal:
                break
        if not legal or len(starts) != len(target):
            continue
        weight = fsum(rows[frame_index][path[frame_index]] for frame_index in range(frames))
        cell = (starts[p], starts[q])
        cells[cell] = logsumexp((cells.get(cell, ZERO), weight))
        total = logsumexp((total, weight))
    if total == ZERO:
        from ..errors import NoAlignment

        raise NoAlignment(f"{end.recording_id}/{end.version}: brute force found no legal path")
    return cells, total


def brute_time_distribution(end: WorkerEnd, positions: tuple[int, int]
                            ) -> dict[tuple[int, int], float]:
    """Merged nanosecond time-cell conditional probabilities (linear)."""
    cells, log_z = brute_joint_cells(end, positions)
    first, second = positions
    merged: dict[tuple[int, int], float] = {}
    for (a_p, b_q), mass in cells.items():
        if (first, second) == (min(positions), max(positions)):
            frame_a, frame_b = a_p, b_q
        else:
            frame_a, frame_b = b_q, a_p
        key = (end.left_ns[frame_a], end.left_ns[frame_b])
        merged[key] = merged.get(key, 0.0) + exp(mass - log_z)
    return merged

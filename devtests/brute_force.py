"""Independent brute-force reference for the global blank-total constraint.

Enumerates every class sequence for every utterance (small inputs only),
keeps the CTC-legal paths under the per-position windows, groups them by blank
count, and combines utterances by convolution.  Gradients are checked with
central finite differences against this exact reference.
"""
import sys
from itertools import product
from math import exp, fsum, log

sys.path.insert(0, "/workspace")

from cuelattice.collapse import collapse
from cuelattice.logarithms import ZERO, logsumexp
from cuelattice.normalization import log_softmax
from cuelattice.oracle import fits
from cuelattice.windows import index_windows


def utterance_paths(sample):
    """Return {blank_count: [(path, log_weight), ...]} for every legal path."""
    width, frames = sample.vocabulary.size, len(sample.scores)
    emissions = tuple(log_softmax(row) for row in sample.scores)
    windows = index_windows(sample.windows, len(sample.target), frames)
    blank = sample.vocabulary.blank
    grouped: dict[int, list[tuple[tuple[int, ...], float]]] = {}
    for path in product(range(width), repeat=frames):
        if collapse(path, blank) != sample.target or not fits(path, blank, windows):
            continue
        weight = fsum(emissions[t][path[t]] for t in range(frames))
        count = sum(1 for label in path if label == blank)
        grouped.setdefault(count, []).append((path, weight))
    if not grouped:
        raise AssertionError(f"{sample.key}: brute force found no path")
    return grouped


def reference_polynomial(sample):
    grouped = utterance_paths(sample)
    return {count: logsumexp(weight for _, weight in paths)
            for count, paths in grouped.items()}


def reference_batch(samples, target_blank):
    """Constrained log partition via exhaustive cross-product of legal paths."""
    per_sample = [utterance_paths(sample) for sample in samples]
    total = ZERO
    # Enumerate blank-count splits, then path combinations.
    def recurse(index, remaining, weight):
        nonlocal total
        if index == len(per_sample):
            if remaining == 0:
                total = weight if total == ZERO else logsumexp((total, weight))
            return
        for count, paths in per_sample[index].items():
            if count > remaining:
                continue
            for _, path_weight in paths:
                recurse(index + 1, remaining - count, weight + path_weight)

    recurse(0, target_blank, 0.0)
    return total


def reference_gradient(samples, target_blank, frame_scores, sample_index, frame, label, step=1e-4):
    """Central finite difference of the constrained NLL in raw score space."""
    losses = []
    for direction in (1.0, -1.0):
        changed_samples = []
        for index, sample in enumerate(samples):
            if index != sample_index:
                changed_samples.append(sample)
                continue
            row = frame_scores[index][frame]
            new_row = row[:label] + (row[label] + direction * step,) + row[label + 1:]
            scores = frame_scores[index][:frame] + (new_row,) + frame_scores[index][frame + 1:]
            changed_samples.append(_replace_scores(sample, scores))
        log_mass = reference_batch(tuple(changed_samples), target_blank)
        if log_mass == ZERO:
            raise AssertionError("finite-difference perturbation lost feasibility")
        losses.append(-log_mass)
    return (losses[0] - losses[1]) / (2.0 * step)


def _replace_scores(sample, scores):
    from dataclasses import replace

    return replace(sample, scores=scores)

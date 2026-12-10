"""Semantic identities for the global blank-total constrained loss."""
import sys
from math import fsum, isclose, log

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/devtests")

from cuelattice import Utterance, Vocabulary, analyze
from cuelattice.blanktotal import (
    blank_total_worker,
    combine_messages,
    evaluate_blank_total,
)
from cuelattice.blanktotal.polynomial import convolve_many
from cuelattice.logarithms import logsumexp

TOL = 1e-12
VOCAB = Vocabulary(("b", "a", "c"))


def main():
    samples = (
        Utterance("p", VOCAB,
                  ((0.1, 0.9, -0.4), (0.7, 0.2, -0.5), (0.3, 0.6, -0.2), (-0.4, 1.1, 0.0)),
                  (1, 1)),
        Utterance("q", VOCAB,
                  ((0.5, -0.2, 0.4), (-0.6, 0.3, 0.9), (0.2, 0.7, -0.1)),
                  (2,)),
        Utterance("r", VOCAB,
                  ((0.0, 0.4, 0.2), (0.6, -0.5, 0.3)),
                  (1, 2)),
    )
    workers = tuple(blank_total_worker(sample) for sample in samples)
    messages = tuple(worker.message() for worker in workers)
    batch_poly = combine_messages(messages)

    # Identity 1: summing the constrained partition over every reachable blank
    # total reproduces ordinary, unconstrained CTC for the whole batch.
    unconstrained_log_mass = logsumexp(batch_poly.values())
    ordinary_log_mass = 0.0
    for sample in samples:
        ordinary_log_mass += -analyze(sample).loss
    assert isclose(unconstrained_log_mass, ordinary_log_mass, abs_tol=TOL)
    print("[ok] summing constrained partitions equals unconstrained CTC mass")

    # Identity 2: every constrained frame-state posterior row sums to one and
    # lies in [0, 1].
    target = sorted(batch_poly)[2]
    global_log_mass = batch_poly[target]
    for index, worker in enumerate(workers):
        others = convolve_many(message.polynomial for position, message in enumerate(messages)
                               if position != index)
        marginals = worker.marginals(global_log_mass, target, complement=others)
        for row in marginals:
            assert all(0.0 <= value <= 1.0 + 1e-15 for value in row)
            assert isclose(sum(row), 1.0, abs_tol=1e-12)
    print("[ok] distributed posteriors are valid distributions on every frame")

    # Identity 3: the returned gradient row sums to zero, as a softmax-Jacobian
    # contraction of posteriors must.
    result = evaluate_blank_total(samples, target, reduction="sum")
    for item in result.items:
        for row in item.gradient:
            assert isclose(sum(row), 0.0, abs_tol=1e-12)
    print("[ok] every gradient row sums to zero (softmax contraction)")

    # Identity 4: a single-utterance batch at a fixed feasible blank count is a
    # strictly tighter event than the same utterance's full CTC likelihood.
    lone = samples[0]
    lone_worker = blank_total_worker(lone)
    lone_poly = lone_worker.message().polynomial
    constrained_mass = lone_poly[min(lone_poly)]
    full_mass = logsumexp(lone_poly.values())
    assert constrained_mass < full_mass
    print("[ok] fixing a blank count restricts the single-utterance likelihood")

    # Identity 5: mean and sum results share log_mass; only scaling differs.
    mean_result = evaluate_blank_total(samples, target, reduction="mean")
    sum_result = evaluate_blank_total(samples, target, reduction="sum")
    assert isclose(mean_result.log_mass, sum_result.log_mass, abs_tol=TOL)
    assert isclose(mean_result.loss, sum_result.loss / len(samples), abs_tol=TOL)
    print("[ok] reduction only scales; the constrained log mass is shared")

    # Identity 6: a non-default blank index is counted and differentiated right.
    from itertools import product
    from cuelattice.collapse import collapse as collapse_labels
    from cuelattice.normalization import log_softmax

    shifted_vocab = Vocabulary(("a", "b", "BLANK"), blank=2)
    first = Utterance("x", shifted_vocab,
                      ((0.5, -0.5, 0.2), (0.1, 0.9, -0.3), (0.8, -0.2, 0.0), (-0.4, 1.0, 0.3)),
                      (0, 1))
    second = Utterance("y", shifted_vocab, ((0.2, 0.7, -0.1), (0.9, -0.5, 0.4)), (1,))
    shifted_workers = (blank_total_worker(first), blank_total_worker(second))
    shifted_poly = combine_messages(worker.message() for worker in shifted_workers)

    def blank_polynomial(utterance):
        emissions = [log_softmax(row) for row in utterance.scores]
        grouped = {}
        for path in product(range(shifted_vocab.size), repeat=len(utterance.scores)):
            if collapse_labels(path, shifted_vocab.blank) != utterance.target:
                continue
            count = sum(1 for label in path if label == shifted_vocab.blank)
            weight = fsum(emissions[t][path[t]] for t in range(len(path)))
            grouped.setdefault(count, []).append(weight)
        return {count: logsumexp(weights) for count, weights in grouped.items()}

    from math import exp

    poly_a = blank_polynomial(first)
    poly_b = blank_polynomial(second)
    for degree in shifted_poly:
        expected = log(fsum(exp(poly_a[a]) * exp(poly_b[degree - a])
                            for a in poly_a if degree - a in poly_b))
        assert isclose(shifted_poly[degree], expected, abs_tol=TOL)
    print("[ok] non-default blank index matches exhaustive blank counting")


if __name__ == "__main__":
    main()

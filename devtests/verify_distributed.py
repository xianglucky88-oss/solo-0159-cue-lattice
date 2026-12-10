"""Distributed repartition/reorder equivalence at the required 1e-9 tolerance.

Two independent code paths compute the same *logical* batch:

* the single-process reference :func:`evaluate_blank_total`;
* a hand-rolled distributed run where workers first export blank-count
  polynomials, a coordinator convolves arbitrary partitions in arbitrary
  orders, and per-identity complements are rebuilt from those partitions before
  the log partition is handed back to each worker for its gradient.

Losses and identity-keyed gradients must agree to within 1e-9.  Edge cases
cover zero effective frames, empty targets, repeated labels and windows.
"""
import itertools
import sys
from math import isclose

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/devtests")

from cuelattice import Utterance, Vocabulary, Window
from cuelattice.blanktotal import (
    BlankTotalWorker,
    blank_total_worker,
    combine_messages,
    evaluate_blank_total,
)
from cuelattice.blanktotal.polynomial import convolve, convolve_many
from cuelattice.logarithms import logsumexp

TOL = 1e-9
VOCAB = Vocabulary(("b", "a", "c"))


def make_batch():
    return (
        Utterance("alpha", VOCAB,
                  ((0.1, 0.9, -0.4), (0.7, 0.2, -0.5), (0.3, 0.6, -0.2),
                   (-0.4, 1.1, 0.0), (0.8, -0.3, 0.2)),
                  (1, 1), (Window(0, 0, 2), Window(1, 3, 5))),
        Utterance("beta", VOCAB,
                  ((0.5, -0.2, 0.4), (-0.6, 0.3, 0.9), (0.2, 0.7, -0.1)),
                  (2,)),
        Utterance("gamma", VOCAB,
                  ((0.0, 0.4, 0.2), (0.6, -0.5, 0.3)),
                  (1, 2)),
        Utterance("delta", VOCAB, (), ()),
        Utterance("epsilon", VOCAB,
                  ((0.9, -0.8, -0.7), (-0.2, 0.5, 0.1), (0.4, 0.0, 0.6), (0.1, 0.3, -0.4)),
                  (2, 2, 1)),
    )


def distributed_run(samples, target_blank, partition_order, convolution_order, reduction):
    """Mimic workers -> partitioned coordinator -> identity-attributed gradients."""
    workers = {sample.key: blank_total_worker(sample) for sample in samples}
    messages = {key: worker.message() for key, worker in workers.items()}

    # Group message keys into partitions following the given order.
    partitions = []
    cursor = 0
    for size in convolution_order:
        group = partition_order[cursor:cursor + size]
        cursor += size
        polys = [messages[key].polynomial for key in group]
        # Deliberately reverse factor order inside one convolution.
        partitions.append(convolve_many(reversed(polys)))
    assert cursor == len(partition_order)

    # Merge partitions in a shuffled order; result must be order independent.
    batch_poly = partitions[0]
    for partial in partitions[1:]:
        batch_poly = convolve(partial, batch_poly)

    global_log_mass = batch_poly[target_blank]
    scale = 1.0 if reduction == "sum" else 1.0 / len(samples)

    gradients = {}
    for key, worker in workers.items():
        # Rebuild this identity's complement purely from exported polynomials,
        # multiplying in yet another order.
        complement_factors = [messages[other].polynomial
                              for other in reversed(partition_order) if other != key]
        complement = convolve_many(complement_factors) if complement_factors else {0: 0.0}
        gradients[key] = worker.gradient(global_log_mass, target_blank,
                                         scale=scale, complement=complement)
    return -global_log_mass if reduction == "sum" else -global_log_mass / len(samples), gradients


def main():
    samples = make_batch()
    keys = tuple(sample.key for sample in samples)
    reference_poly = combine_messages(tuple(blank_total_worker(s).message() for s in samples))
    targets = sorted(reference_poly)

    partition_schemes = [
        (5,),
        (1, 4),
        (2, 3),
        (3, 1, 1),
        (1, 2, 2),
    ]
    orders = list(itertools.permutations(keys))
    checked = 0
    for target in targets:
        reference = evaluate_blank_total(samples, target, reduction="sum")
        reference_mean = evaluate_blank_total(samples, target, reduction="mean")
        for scheme in partition_schemes:
            for order in (orders[0], orders[len(orders) // 2], orders[-1]):
                loss, gradients = distributed_run(samples, target, order, scheme, "sum")
                mean_loss, mean_gradients = distributed_run(samples, target, order, scheme, "mean")
                assert isclose(loss, reference.loss, abs_tol=TOL), (target, scheme, order)
                assert isclose(mean_loss, reference_mean.loss, abs_tol=TOL)
                ref_by_key = {item.key: item for item in reference.items}
                mean_ref_by_key = {item.key: item for item in reference_mean.items}
                for key in keys:
                    expected = ref_by_key[key].gradient
                    actual = gradients[key]
                    assert len(actual) == len(expected)
                    for row_a, row_b in zip(actual, expected, strict=True):
                        for a, b in zip(row_a, row_b, strict=True):
                            assert abs(a - b) <= TOL, (target, scheme, order, key, a, b)
                    for row_a, row_b in zip(mean_gradients[key],
                                            mean_ref_by_key[key].gradient,
                                            strict=True):
                        for a, b in zip(row_a, row_b, strict=True):
                            assert abs(a - b) <= TOL
                checked += 1
    print(f"[ok] {checked} repartition/order combinations match within {TOL:g}")

    # The zero-frame utterance contributes an empty gradient and unit polynomial.
    zero_worker = blank_total_worker(samples[3])
    assert zero_worker.message().polynomial == {0: 0.0}
    assert zero_worker.gradient(0.0, 0, complement={0: 0.0}) == ()
    print("[ok] zero-frame utterance: unit polynomial, empty gradient, no blank frames")

    # Padded restore on a distributed result stays zero on padding.
    target = targets[len(targets) // 2]
    result = evaluate_blank_total(samples, target, reduction="mean")
    lengths = (7, 5, 4, 2, 6)
    padded = result.padded_gradients(lengths)
    zero = (0.0,) * VOCAB.size
    for index, (tensor, length) in enumerate(zip(padded, lengths, strict=True)):
        effective = len(samples[index].scores)
        assert len(tensor) == length
        assert all(tensor[t] == zero for t in range(effective, length))
    print("[ok] distributed padded restore keeps fill rows exactly zero")


if __name__ == "__main__":
    main()

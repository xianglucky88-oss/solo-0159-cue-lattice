"""Full verification: brute-force loss/gradients, repartition, reorder, padding."""
import random
import sys
from math import isclose

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/devtests")

from cuelattice import Utterance, Vocabulary, Window
from cuelattice.blanktotal import (
    BlankCountError,
    BlankTotalWorker,
    blank_total_worker,
    combine_messages,
    evaluate_blank_total,
    evaluate_blank_total_partition,
)
from cuelattice.blanktotal.polynomial import convolve, convolve_many, merge_messages

from brute_force import reference_batch, reference_gradient, reference_polynomial

TOL = 1e-9
VOCAB = Vocabulary(("b", "a", "c"))


def sample(key, rows, target, windows=()):
    return Utterance(key, VOCAB, tuple(tuple(row) for row in rows), tuple(target), tuple(windows))


def main():
    random.seed(7)
    s1 = sample("u1", ((0.0, 1.0, -1.0),
                       (1.0, 0.0, -1.0),
                       (0.0, 1.5, -1.0),
                       (0.5, 0.5, -1.0)), (1,))
    s2 = sample("u2", ((0.2, 0.8, -2.0),
                       (1.2, -0.3, -2.0),
                       (-0.4, 1.0, -2.0)), (1, 2),
                (Window(0, 0, 2), Window(1, 1, 3)))
    s3 = sample("u3", ((0.7, -0.5, 0.3),
                       (-0.2, 0.9, 0.1),
                       (0.4, 0.2, -0.6),
                       (1.1, -0.7, 0.0),
                       (-0.3, 0.6, 0.8)), (2, 1, 2))
    samples = (s1, s2, s3)
    frame_scores = tuple(s.scores for s in samples)

    workers = tuple(blank_total_worker(s) for s in samples)
    # Local polynomials must match brute force degree by degree.
    for sample_obj, worker in zip(samples, workers, strict=True):
        expected = reference_polynomial(sample_obj)
        actual = worker.message().polynomial
        assert set(actual) == set(expected)
        for degree, value in expected.items():
            assert isclose(actual[degree], value, abs_tol=1e-12), (sample_obj.key, degree)
    print("[ok] local blank-count polynomials match exhaustive enumeration")

    batch_poly = combine_messages(tuple(w.message() for w in workers))
    reachable = sorted(batch_poly)
    for target in reachable:
        result = evaluate_blank_total(samples, target, reduction="sum")
        expected_log_mass = reference_batch(samples, target)
        assert isclose(result.log_mass, expected_log_mass, abs_tol=TOL), target
        assert isclose(result.loss, -expected_log_mass, abs_tol=TOL)
        # Every gradient coordinate matches an independent finite difference
        # of the full batch NLL (the coupling normalization included).
        for si, item in enumerate(result.items):
            for t, row in enumerate(item.gradient):
                for label in range(VOCAB.size):
                    fd = reference_gradient(samples, target, frame_scores, si, t, label, step=1e-4)
                    assert isclose(row[label], fd, abs_tol=2e-7), (item.key, target, t, label, row[label], fd)
    print(f"[ok] constrained loss and all gradients match brute force for {len(reachable)} targets")

    # Unreachable totals: local alignment exists but the batch total cannot.
    for bad in (reachable[-1] + 1, reachable[-1] + 5):
        try:
            evaluate_blank_total(samples, bad)
        except BlankCountError:
            pass
        else:
            raise AssertionError("expected BlankCountError for target %d" % bad)
    # A negative total is an invalid request rather than an infeasible alignment.
    try:
        evaluate_blank_total(samples, -1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for negative target")
    print("[ok] infeasible global totals raise BlankCountError")

    # Repartition: split the logical batch into worker groups and re-merge.
    groups = ((workers[0],), (workers[1], workers[2]))
    partials = [combine_messages(tuple(w.message() for w in group)) for group in groups]
    merged = convolve_many(partials)
    assert set(merged) == set(batch_poly)
    for degree in batch_poly:
        assert isclose(merged[degree], batch_poly[degree], abs_tol=1e-12)
    print("[ok] repartition then re-merge reproduces the batch polynomial")

    # Merge-order and conv-order invariance.
    shuffled = convolve(partials[1], partials[0])
    reordered_workers = (workers[2], workers[0], workers[1])
    reordered_poly = combine_messages(tuple(w.message() for w in reordered_workers))
    for degree in batch_poly:
        assert isclose(shuffled[degree], batch_poly[degree], abs_tol=1e-12)
        assert isclose(reordered_poly[degree], batch_poly[degree], abs_tol=1e-12)
    print("[ok] convolution and merge order do not change coefficients")

    # Identity attribution after reordering the physical evaluation order.
    target = reachable[len(reachable) // 2]
    base = evaluate_blank_total(samples, target, reduction="sum")
    reordered_samples = (s3, s1, s2)
    moved = evaluate_blank_total(reordered_samples, target, reduction="sum")
    by_key_base = {item.key: item for item in base.items}
    assert isclose(moved.loss, base.loss, abs_tol=TOL)
    for item in moved.items:
        reference_item = by_key_base[item.key]
        assert isclose(item.loss, reference_item.loss, abs_tol=TOL)
        for row_a, row_b in zip(item.gradient, reference_item.gradient, strict=True):
            for a, b in zip(row_a, row_b, strict=True):
                assert isclose(a, b, abs_tol=TOL)
    print("[ok] gradients returned by identity match across evaluation orders")

    # mean reduction scaling.
    mean_result = evaluate_blank_total(samples, target, reduction="mean")
    assert isclose(mean_result.loss, base.loss / len(samples), abs_tol=TOL)
    for mean_item, sum_item in zip(mean_result.items, base.items, strict=True):
        for row_a, row_b in zip(mean_item.gradient, sum_item.gradient, strict=True):
            for a, b in zip(row_a, row_b, strict=True):
                assert isclose(a, b / len(samples), abs_tol=TOL)
    print("[ok] mean reduction scales loss and gradients consistently")

    # Padding: padded frames contribute zero gradient and stay out of the total.
    padded_lengths = (6, 5, 8)
    padded = mean_result.padded_gradients(padded_lengths)
    zero = (0.0,) * VOCAB.size
    for sample_index, (tensor, length) in enumerate(zip(padded, padded_lengths, strict=True)):
        effective = len(samples[sample_index].scores)
        assert len(tensor) == length
        for t in range(effective, length):
            assert tensor[t] == zero
        for t in range(effective):
            for a, b in zip(tensor[t], mean_result.items[sample_index].gradient[t], strict=True):
                assert a == b
    print("[ok] padded frames are zero-gradient and excluded from the total")

    # Empty target: every effective frame must be blank; polynomial has one degree.
    empty = sample("empty", ((0.5, -0.5, -0.5), (0.2, 0.4, 0.1)), ())
    empty_worker = blank_total_worker(empty)
    assert set(empty_worker.message().polynomial) == {2}
    mixed = evaluate_blank_total((s1, empty), target_blank=3, reduction="sum")
    assert isclose(mixed.log_mass, reference_batch((s1, empty), 3), abs_tol=TOL)
    print("[ok] empty-target utterance forces every frame to blank")


if __name__ == "__main__":
    main()

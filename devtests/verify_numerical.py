"""Numerical stress: extreme scores, near-deterministic paths, worst-case drift."""
import random
import sys
from math import isclose

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/devtests")

from cuelattice import Utterance, Vocabulary
from cuelattice.blanktotal import (
    blank_total_worker,
    combine_messages,
    evaluate_blank_total,
)
from cuelattice.blanktotal.polynomial import convolve, convolve_many
from cuelattice.logarithms import logsumexp

TOL = 1e-9
VOCAB = Vocabulary(("b", "a", "c", "d"))


def random_sample(rng, key, frames):
    from itertools import pairwise

    from cuelattice.reachability import min_frames

    while True:
        target_len = rng.randint(1, min(3, frames))
        target = tuple(rng.randint(1, VOCAB.size - 1) for _ in range(target_len))
        if min_frames(target) <= frames:
            break
    rows = tuple(tuple(round(rng.uniform(-8, 8), 4) for _ in range(VOCAB.size))
                 for _ in range(frames))
    return Utterance(key, VOCAB, rows, target)


def main():
    rng = random.Random(2026)

    # Extreme but valid scores must stay finite and internally consistent.
    extreme = Utterance("极端", VOCAB,
                        ((999_999.0, -999_999.0, 0.0, -1.0),
                         (-999_999.0, 999_999.0, -1.0, 0.0),
                         (999_999.0, -999_999.0, 1.0, -1.0)),
                        (1,))
    worker = blank_total_worker(extreme)
    assert all(isinstance(weight, float) for weight in worker.message().polynomial.values())
    result = evaluate_blank_total((extreme,), 2, reduction="sum")
    assert all(value == value and abs(value) != float("inf")
               for item in result.items for row in item.gradient for value in row)
    print("[ok] extreme logits yield finite loss and gradients")

    # A batch where one blank total is supported by exactly one cross-product.
    sharp_a = Utterance("锐甲", VOCAB,
                        ((100.0, -100.0, -100.0, -100.0),
                         (-100.0, 100.0, -100.0, -100.0),
                         (100.0, -100.0, -100.0, -100.0)),
                        (1,))
    sharp_b = Utterance("锐乙", VOCAB,
                        ((-100.0, -100.0, 100.0, -100.0),
                         (100.0, -100.0, -100.0, -100.0)),
                        (2,))
    sharp = evaluate_blank_total((sharp_a, sharp_b), 3, reduction="sum")
    for item in sharp.items:
        for row in item.gradient:
            assert all(abs(value) <= 1.0 + 1e-12 for value in row)
    print("[ok] near-deterministic alignment keeps gradients bounded in [-1, 1]")

    # Random batches: measure the real max abs drift across partition orders.
    worst_loss = worst_grad = 0.0
    for trial in range(40):
        samples = tuple(random_sample(rng, f"rand-{trial}-{i}", rng.randint(1, 6))
                        for i in range(rng.randint(2, 5)))
        workers = tuple(blank_total_worker(sample) for sample in samples)
        messages = tuple(worker.message() for worker in workers)
        polynomial = combine_messages(messages)
        target = rng.choice(sorted(polynomial))
        reference = evaluate_blank_total(samples, target, reduction="sum")

        # Alternative physical path: reversed messages, pairwise convolutions.
        rebuilt = messages[-1].polynomial
        for message in reversed(messages[:-1]):
            rebuilt = convolve(rebuilt, message.polynomial)
        assert isclose(rebuilt[target], polynomial[target], abs_tol=TOL)
        log_mass = rebuilt[target]
        for index, (sample_obj, worker_obj) in enumerate(zip(samples, workers, strict=True)):
            factors = [message.polynomial for j, message in enumerate(messages) if j != index]
            rng.shuffle(factors)
            complement = convolve_many(factors) if factors else {0: 0.0}
            gradient = worker_obj.gradient(log_mass, target, complement=complement)
            expected = reference.items[index].gradient
            for row_a, row_b in zip(gradient, expected, strict=True):
                for a, b in zip(row_a, row_b, strict=True):
                    worst_grad = max(worst_grad, abs(a - b))
        worst_loss = max(worst_loss, abs(-log_mass - reference.loss))
    assert worst_loss <= TOL and worst_grad <= TOL, (worst_loss, worst_grad)
    print(f"[ok] 40 random batches: max loss drift {worst_loss:.3e}, "
          f"max gradient drift {worst_grad:.3e} (<= {TOL:g})")


if __name__ == "__main__":
    main()

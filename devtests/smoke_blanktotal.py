"""Smoke checks for the batch blank-total constrained CTC loss."""
import sys
from math import isclose, log

sys.path.insert(0, "/workspace")

from cuelattice import Utterance, Vocabulary, Window, score
from cuelattice.blanktotal import (
    BlankCountError,
    BlankTotalWorker,
    blank_total_worker,
    combine_messages,
    evaluate_blank_total,
)
from cuelattice.blanktotal.polynomial import convolve, convolve_many

VOCAB = Vocabulary(("b", "a", "c"))


def make_samples():
    first = Utterance("u1", VOCAB,
                      ((0.0, 1.0, -1.0),
                       (1.0, 0.0, -1.0),
                       (0.0, 1.5, -1.0),
                       (0.5, 0.5, -1.0)),
                      (1,))
    second = Utterance("u2", VOCAB,
                       ((0.2, 0.8, -2.0),
                        (1.2, -0.3, -2.0),
                        (-0.4, 1.0, -2.0)),
                       (1, 2),
                       (Window(0, 0, 2), Window(1, 1, 3)))
    return first, second


def main():
    first, second = make_samples()
    w1 = blank_total_worker(first)
    w2 = blank_total_worker(second)
    print("u1 polynomial:", {k: round(v, 6) for k, v in w1.message().polynomial.items()})
    print("u2 polynomial:", {k: round(v, 6) for k, v in w2.message().polynomial.items()})
    combined = combine_messages((w1.message(), w2.message()))
    print("batch polynomial degrees:", min(combined), max(combined))

    # Pick a reachable target.
    target = min(combined) + 1
    result = evaluate_blank_total((first, second), target, reduction="sum")
    print("target blanks:", target, "loss:", result.loss, "log mass:", result.log_mass)
    for item in result.items:
        print(item.key, "item loss:", item.loss, "gradient rows:", len(item.gradient))
    # Item losses are identity marginals under the global coupling event;
    # the batch NLL is the authoritative scalar and gradients carry the coupling.
    assert all(item.loss >= 0.0 for item in result.items)
    assert isclose(result.loss, -result.log_mass, abs_tol=1e-12)

    mean_result = evaluate_blank_total((first, second), target, reduction="mean")
    assert isclose(mean_result.loss, result.loss / 2, abs_tol=1e-12)
    for mean_item, sum_item in zip(mean_result.items, result.items, strict=True):
        for row_mean, row_sum in zip(mean_item.gradient, sum_item.gradient, strict=True):
            for a, b in zip(row_mean, row_sum, strict=True):
                assert isclose(a, b / 2, abs_tol=1e-15)

    # Unreachable total raises BlankCountError even though each sample aligns.
    impossible = max(combined) + 1
    try:
        evaluate_blank_total((first, second), impossible)
    except BlankCountError as error:
        print("expected no-solution:", error)
    else:
        raise AssertionError("expected BlankCountError")

    # Sum over all blank counts must equal the ordinary independent CTC masses.
    from cuelattice.logarithms import logsumexp
    ordinary = score(first) + score(second)
    marginal_mass = logsumexp(combined.values())
    assert isclose(-marginal_mass, ordinary, abs_tol=1e-12), (-marginal_mass, ordinary)
    print("marginal NLL matches independent CTC:", ordinary)


if __name__ == "__main__":
    main()

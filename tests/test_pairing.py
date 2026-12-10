"""Contract tests for the recording/manuscript pairing batch layer.

The independent reference below re-enumerates every complete
(permutation, offset) combination with its own aggregation path; the pairing
module's bucket/fsum implementation is checked against it, together with
finite-difference gradients and the order / symmetry / no-solution rules from
the task statement.

Run from the repository root:

    python3 -m unittest discover -s tests -v
or directly:

    python3 tests/test_pairing.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import unittest
from itertools import permutations
from math import exp, fsum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cuelattice import Vocabulary, Window  # noqa: E402
from cuelattice.budget import Budget  # noqa: E402
from cuelattice.errors import InputError, NoAlignment  # noqa: E402
from cuelattice.pairing import (  # noqa: E402
    PairingInfeasible,
    Recording,
    Manuscript,
    cell_evidence,
    evaluate_pairing,
    pairing_report,
)
from cuelattice.utterance import Utterance  # noqa: E402
from cuelattice.analysis import analyze  # noqa: E402


VOCAB = Vocabulary(("blank", "松", "岩", "声"))


def make_scores(frames: int, width: int, rng: random.Random, scale: float = 2.0):
    return tuple(tuple(round(rng.uniform(-scale, scale), 6) for _ in range(width))
                 for _ in range(frames))


def build_main_batch():
    """A solvable 3x3 batch whose offsets both keep every cell in frame."""
    rng = random.Random(20261210)
    recordings = (
        Recording("rec-0", make_scores(6, 4, rng), endpoint="edge-a"),
        Recording("rec-1", make_scores(5, 4, rng), endpoint="edge-b"),
        Recording("rec-2", make_scores(4, 4, rng), endpoint="edge-a"),
    )
    manuscripts = (
        Manuscript("ms-a", (1, 2), (Window(0, 0, 1), Window(1, 2, 3))),
        Manuscript("ms-b", (3,), (Window(0, 1, 2),)),
        Manuscript("ms-c", (1, 3), (Window(0, 0, 2), Window(1, 2, 3))),
    )
    offsets = (0, 1)
    return recordings, manuscripts, offsets


# ---------------------------------------------------------------------------
# Independent reference: direct combo enumeration, combo-level weighting.
# ---------------------------------------------------------------------------


def reference_pairing(recordings, manuscripts, offsets, vocabulary=VOCAB):
    deltas = tuple(sorted(set(offsets)))
    n, m, d_count = len(recordings), len(manuscripts), len(deltas)

    def cell(rec, man, delta):
        frames = rec.frames
        shifted = []
        for w in man.windows:
            start, stop = w.start + delta, w.stop + delta
            if start < 0 or stop > frames:
                return None
            shifted.append(Window(w.position, start, stop))
        sample = Utterance(
            f"ref-{rec.key}-{man.key}-{delta}", vocabulary,
            rec.effective_scores, man.target, tuple(shifted),
        )
        try:
            outcome = analyze(sample)
        except NoAlignment:
            return None
        return -outcome.loss, outcome.gradient

    evidence = [[[cell(recordings[i], manuscripts[j], deltas[d])
                  for d in range(d_count)] for j in range(m)] for i in range(n)]

    combos = []
    for d, delta in enumerate(deltas):
        for perm in permutations(range(n)):
            total = 0.0
            ok = True
            for i, j in enumerate(perm):
                item = evidence[i][j][d]
                if item is None:
                    ok = False
                    break
                total += item[0]
            if ok:
                combos.append((total, d, perm))
    if not combos:
        raise PairingInfeasible("reference: no feasible combo")

    peak = max(e for e, _, _ in combos)
    weights = [exp(e - peak) for e, _, _ in combos]
    z = fsum(weights)
    log_z = peak + math.log(z)
    k = math.factorial(n) * d_count
    nll = math.log(k) - log_z

    post = [[0.0] * m for _ in range(n)]
    off_post = [0.0] * d_count
    for (_, d, perm), w in zip(combos, weights):
        q = w / z
        off_post[d] += q
        for i, j in enumerate(perm):
            post[i][j] += q

    grads = []
    for i, rec in enumerate(recordings):
        grad = [[0.0] * vocabulary.size for _ in range(rec.frames)]
        for (_, d, perm), w in zip(combos, weights):
            j = perm[i]
            g = evidence[i][j][d][1]
            q = w / z
            for t in range(rec.frames):
                for v in range(vocabulary.size):
                    grad[t][v] += q * g[t][v]
        grads.append(tuple(tuple(row) for row in grad))
    return nll, tuple(tuple(row) for row in post), tuple(off_post), tuple(grads)


def aligned_post_map(result):
    return {(rk, mk): result.posterior(rk, mk)
            for rk in result.recording_keys for mk in result.manuscript_keys}


def aligned_grad_map(result):
    return {rk: result.gradient_for_recording(rk) for rk in result.recording_keys}


class PairingMathTests(unittest.TestCase):
    def test_matches_independent_bruteforce_reference(self):
        recs, mans, offsets = build_main_batch()
        result = evaluate_pairing(recs, mans, offsets, VOCAB)
        ref_nll, ref_post, ref_off, ref_grads = reference_pairing(recs, mans, offsets)

        self.assertAlmostEqual(result.nll, ref_nll, delta=1e-10)
        self.assertAlmostEqual(result.log_partition,
                               math.log(math.factorial(3) * 2) - ref_nll, delta=1e-10)
        self.assertAlmostEqual(result.nll,
                               math.log(math.factorial(3) * 2) - result.log_partition, delta=1e-12)
        for i, rk in enumerate(result.recording_keys):
            self.assertAlmostEqual(fsum(result.posteriors[i]), 1.0, delta=1e-12)
            for j, mk in enumerate(result.manuscript_keys):
                self.assertAlmostEqual(result.posteriors[i][j], ref_post[i][j], delta=1e-10,
                                       msg=f"posterior {rk}/{mk}")
            for t in range(recs[i].frames):
                for v in range(VOCAB.size):
                    self.assertAlmostEqual(result.gradients[i][t][v], ref_grads[i][t][v],
                                           delta=1e-10, msg=f"grad {rk} t{t} v{v}")
        for d in range(len(offsets)):
            self.assertAlmostEqual(result.offset_posteriors[d], ref_off[d], delta=1e-10)
        self.assertAlmostEqual(fsum(result.offset_posteriors), 1.0, delta=1e-12)
        # Every delivered gradient row has the softmax score-gradient sum zero.
        for gradient in result.gradients:
            for row in gradient:
                self.assertLess(abs(fsum(row)), 1e-12)
        # JSON view is strict-JSON serializable without NaN/Infinity.
        json.dumps(result.to_jsonable(), allow_nan=False)

    def test_gradient_matches_finite_differences_of_batch_nll(self):
        recs, mans, offsets = build_main_batch()
        result = evaluate_pairing(recs, mans, offsets, VOCAB)

        def nll_with(recording_index, frame, label, value):
            new_rows = [list(row) for row in recs[recording_index].scores]
            new_rows[frame] = list(new_rows[frame])
            new_rows[frame][label] = value
            new_rec = Recording(recs[recording_index].key,
                                 tuple(tuple(row) for row in new_rows),
                                 recs[recording_index].endpoint)
            new_recs = list(recs)
            new_recs[recording_index] = new_rec
            return evaluate_pairing(new_recs, mans, offsets, VOCAB).nll

        h = 1e-4
        checks = ((0, 0, 0), (0, 3, 2), (1, 2, 1), (2, 1, 3))
        for i, t, v in checks:
            base = recs[i].scores[t][v]
            plus = nll_with(i, t, v, base + h)
            minus = nll_with(i, t, v, base - h)
            fd = (plus - minus) / (2 * h)
            analytic = result.gradients[i][t][v]
            self.assertLess(abs(fd - analytic), 2e-6,
                            msg=f"FD {fd} vs analytic {analytic} at rec{i} t{t} v{v}")

    def test_prior_factor_for_single_recording_duplicate_offsets(self):
        vocab = Vocabulary(("b", "a"))
        rec = Recording("solo", ((0.0, 1.0), (1.0, 0.0), (-0.5, 0.5)), endpoint="e")
        man = Manuscript("only", (1,), ())  # no windows -> offsets are observationally identical
        result = evaluate_pairing((rec,), (man,), (0, 7, -3), vocab)
        cell = analyze(Utterance("cell", vocab, rec.scores, man.target, ()))
        # K = 1! * 3; Z = 3 * exp(-cell_loss); nll = log 3 - log Z = cell loss.
        self.assertAlmostEqual(result.nll, cell.loss, delta=1e-12)
        self.assertEqual(result.posteriors[0], (1.0,))
        for value in result.offset_posteriors:
            self.assertAlmostEqual(value, 1 / 3, delta=1e-12)
        for t in range(3):
            for v in range(2):
                self.assertAlmostEqual(result.gradients[0][t][v], cell.gradient[t][v], delta=1e-12)


class OrderInvarianceTests(unittest.TestCase):
    def test_reorderings_and_partition_are_invariant(self):
        recs, mans, offsets = build_main_batch()
        base = evaluate_pairing(recs, mans, offsets, VOCAB)
        base_post = aligned_post_map(base)
        base_grad = aligned_grad_map(base)

        rng = random.Random(99)
        variants = {}
        variants["recordings_reversed"] = (tuple(reversed(recs)), mans, offsets, VOCAB)
        variants["manuscripts_reversed"] = (recs, tuple(reversed(mans)), offsets, VOCAB)
        shuffled_recs = list(recs)
        shuffled_mans = list(mans)
        rng.shuffle(shuffled_recs)
        rng.shuffle(shuffled_mans)
        variants["both_shuffled"] = (tuple(shuffled_recs), tuple(shuffled_mans), offsets, VOCAB)
        variants["offsets_as_set"] = (recs, mans, set(offsets), VOCAB)
        # Repartition recordings across endpoints ("改变划批" at the owning end).
        repartitioned = tuple(
            Recording(r.key, r.scores, endpoint=("hub" if i % 2 == 0 else "edge"))
            for i, r in enumerate(recs)
        )
        variants["endpoint_repartition"] = (repartitioned, mans, offsets, VOCAB)
        # Streaming arrival through generators instead of materialized tuples.
        variants["generator_arrival"] = (iter(recs), iter(mans), iter(offsets), VOCAB)
        # PairingBatch carrier and non-raising report path.
        from cuelattice.pairing import PairingBatch
        variants["batch_carrier"] = (PairingBatch(recs, mans, offsets, VOCAB), None, None, None)

        for name, (vrecs, vmans, voffs, vvocab) in variants.items():
            if name == "batch_carrier":
                result = evaluate_pairing(vrecs)
            else:
                result = evaluate_pairing(vrecs, vmans, voffs, vvocab)
            self.assertAlmostEqual(result.nll, base.nll, delta=1e-12, msg=name)
            vpost = aligned_post_map(result)
            vgrad = aligned_grad_map(result)
            self.assertEqual(set(vpost), set(base_post), msg=name)
            for key, value in base_post.items():
                self.assertAlmostEqual(vpost[key], value, delta=1e-12, msg=f"{name} post {key}")
            for rk in base_grad:
                for t, row in enumerate(base_grad[rk]):
                    for v, value in enumerate(row):
                        self.assertAlmostEqual(vgrad[rk][t][v], value, delta=1e-12,
                                               msg=f"{name} grad {rk} t{t} v{v}")

        report = pairing_report(recs, mans, offsets, VOCAB)
        self.assertTrue(report.solvable)
        self.assertIsNotNone(report.result)


class DuplicateManuscriptTests(unittest.TestCase):
    def test_identical_content_and_window_have_identical_posteriors(self):
        vocab = Vocabulary(("blank", "a", "b"))
        rng = random.Random(7)
        recs = tuple(Recording(f"r{i}", make_scores(6, 3, rng), endpoint=f"e{i}")
                     for i in range(3))
        spec = ((1, 2), (Window(0, 0, 1), Window(1, 2, 3)))
        mans = tuple(Manuscript(f"dup-{i}", spec[0], spec[1]) for i in range(3))
        result = evaluate_pairing(recs, mans, (0, 1), vocab)
        for i in range(3):
            row = result.posteriors[i]
            self.assertEqual(len(set(row)), 1)  # all identity columns exactly equal
            self.assertAlmostEqual(row[0], 1 / 3, delta=1e-12)
            for j in range(3):
                self.assertEqual(result.posterior(f"r{i}", f"dup-{j}"), row[0])
        # Symmetry must survive a different manuscript enumeration order.
        flipped = evaluate_pairing(recs, tuple(reversed(mans)), (1, 0), vocab)
        for i in range(3):
            self.assertEqual(len(set(flipped.posteriors[i])), 1)
            self.assertAlmostEqual(flipped.nll, result.nll, delta=1e-12)

    def test_two_duplicates_against_distinct_manuscript(self):
        vocab = Vocabulary(("blank", "a", "b"))
        recs = (Recording("r0", ((0.0, 3.0, -3.0),) * 4, endpoint="e"),
                Recording("r1", ((0.0, -3.0, 3.0),) * 4, endpoint="e"))
        mans = (
            Manuscript("same-1", (1,), (Window(0, 0, 4),)),
            Manuscript("same-2", (1,), (Window(0, 0, 4),)),
        )
        result = evaluate_pairing(recs, mans, (0,), vocab)
        for i in range(2):
            self.assertEqual(result.posteriors[i][0], result.posteriors[i][1])
            self.assertAlmostEqual(result.posteriors[i][0], 0.5, delta=1e-12)
        # The symmetry-averaged gradient must still match combo-level reference.
        ref_nll, ref_post, ref_off, ref_grads = reference_pairing(recs, mans, (0,), vocab)
        self.assertAlmostEqual(result.nll, ref_nll, delta=1e-10)
        for i in range(2):
            for t in range(4):
                for v in range(2):
                    self.assertAlmostEqual(result.gradients[i][t][v],
                                           ref_grads[i][t][v], delta=1e-10)


class NoSolutionTests(unittest.TestCase):
    def test_shared_clock_can_make_whole_batch_unsolvable_despite_local_cells(self):
        vocab = Vocabulary(("blank", "a", "b"))
        recs = (Recording("r0", ((0.0, 1.0, -1.0),) * 5, endpoint="e"),
                Recording("r1", ((0.0, -1.0, 1.0),) * 5, endpoint="e"))
        # A is reachable only at delta=-2; B only at delta=+2.
        man_a = Manuscript("A", (1,), (Window(0, 2, 5),))
        man_b = Manuscript("B", (2,), (Window(0, 0, 2),))
        offsets = (-2, 2)

        # Local evidence exists on both sides: the failure is global coverage.
        self.assertIsNotNone(cell_evidence(recs[0], man_a, -2, vocab, Budget()))
        self.assertIsNone(cell_evidence(recs[0], man_a, 2, vocab, Budget()))
        self.assertIsNone(cell_evidence(recs[0], man_b, -2, vocab, Budget()))
        self.assertIsNotNone(cell_evidence(recs[0], man_b, 2, vocab, Budget()))

        with self.assertRaises(PairingInfeasible) as ctx:
            evaluate_pairing(recs, (man_a, man_b), offsets, vocab)
        error = ctx.exception
        self.assertEqual(error.feasible_per_offset, (0, 0))
        self.assertTrue(issubclass(PairingInfeasible, NoAlignment))

        report = pairing_report(recs, (man_a, man_b), offsets, vocab)
        self.assertFalse(report.solvable)
        self.assertIsNone(report.result)
        self.assertIsInstance(report.error, PairingInfeasible)

        # Adding the unbiased offset 0 restores a complete matching.
        solved = evaluate_pairing(recs, (man_a, man_b), (-2, 0, 2), vocab)
        self.assertGreater(solved.feasible_combo_count, 0)
        self.assertTrue(math.isfinite(solved.nll))

    def test_structural_failure_also_reports_batch_level(self):
        vocab = Vocabulary(("blank", "a"))
        rec = Recording("tiny", ((0.0, 0.0),), endpoint="e")  # one frame
        # target length 3 with adjacent equal labels needs >= 4 frames.
        man = Manuscript("long", (1, 1, 1), ())
        with self.assertRaises(PairingInfeasible):
            evaluate_pairing((rec,), (man,), (0, 1, -1), vocab)

    def test_empty_and_mismatched_inputs_are_input_errors(self):
        vocab = VOCAB
        rec = Recording("r", make_scores(2, 4, random.Random(1)))
        man = Manuscript("m", (1,))
        with self.assertRaises(InputError):
            evaluate_pairing((), (man,), (0,), vocab)
        with self.assertRaises(InputError):
            evaluate_pairing((rec,), (man, man), (0,), vocab)
        with self.assertRaises(InputError):
            evaluate_pairing((rec,), (man,), (), vocab)
        with self.assertRaises(InputError):
            evaluate_pairing((rec,), (man,), (0, 1.5), vocab)
        with self.assertRaises(InputError):
            evaluate_pairing((rec,), (man,), 12345, vocab)
        with self.assertRaises(InputError):
            evaluate_pairing((rec,), (man,), ("x",), vocab)
        # duplicate recording / manuscript identities
        dup_recs = (Recording("x", rec.scores), Recording("x", rec.scores))
        dup_mans = (Manuscript("y", (1,)), Manuscript("z", (1,)))
        with self.assertRaises(InputError):
            evaluate_pairing(dup_recs, dup_mans, (0,), vocab)


class EndpointRoutingTests(unittest.TestCase):
    def test_gradients_routed_to_owning_endpoint(self):
        recs, mans, offsets = build_main_batch()
        result = evaluate_pairing(recs, mans, offsets, VOCAB)
        endpoints = {report.endpoint: report for report in result.endpoint_reports}
        self.assertEqual(set(endpoints), {"edge-a", "edge-b"})
        routed = {item.key: item.gradient
                  for report in result.endpoint_reports for item in report.recordings}
        for i, key in enumerate(result.recording_keys):
            self.assertEqual(routed[key], result.gradients[i])
            owner = next(r.endpoint for r in recs if r.key == key)
            self.assertIn(key, [item.key for item in endpoints[owner].recordings])
        # Unknown endpoint lookup is a clear input error.
        with self.assertRaises(InputError):
            result.report_for_endpoint("missing")


class StressContractTests(unittest.TestCase):
    """Randomized cross-checks at the task's 1e-8 absolute tolerance."""

    def _batch(self, rng, n, d_count, *, windowed):
        width = rng.choice((2, 3, 4, 5))
        vocab = Vocabulary(tuple(f"c{i}" for i in range(width)), blank=0)
        if windowed:
            frames = [rng.randint(9, 12) for _ in range(n)]
            offsets = tuple(sorted(rng.sample((-1, 0, 1), d_count)))
        else:
            frames = [rng.randint(1, 8) for _ in range(n)]
            offsets = tuple(sorted(rng.sample(range(-5, 9), d_count)))
        recordings = tuple(
            Recording(f"r{i}", make_scores(frames[i], width, rng, scale=3.0),
                      endpoint=rng.choice(("ep-a", "ep-b", "ep-c")))
            for i in range(n)
        )
        manuscripts = []
        for j in range(n):
            target_len = rng.randint(0, 4)
            target = tuple(rng.randint(1, width - 1) for _ in range(target_len))
            windows = []
            if windowed:
                # Keep every shifted window inside every axis for all offsets.
                for pos in range(target_len):
                    if rng.random() < 0.8:
                        start = rng.randint(1, 3)
                        stop = rng.randint(start + 2, 6)
                        windows.append(Window(pos, start, stop))
            manuscripts.append(Manuscript(f"m{j}", target, tuple(windows)))
        return vocab, recordings, manuscripts, offsets

    def _assert_matches_reference(self, vocab, recs, mans, offsets):
        ref = reference_pairing(recs, mans, offsets, vocab)
        result = evaluate_pairing(recs, mans, offsets, vocab)
        ref_nll, ref_post, ref_off, ref_grads = ref
        worst = {"nll": abs(result.nll - ref_nll), "post": 0.0, "grad": 0.0}
        n = len(recs)
        for i in range(n):
            for j in range(n):
                worst["post"] = max(worst["post"],
                                    abs(result.posteriors[i][j] - ref_post[i][j]))
            for t in range(recs[i].frames):
                for v in range(vocab.size):
                    worst["grad"] = max(worst["grad"],
                                        abs(result.gradients[i][t][v] - ref_grads[i][t][v]))
        for d in range(len(offsets)):
            self.assertAlmostEqual(result.offset_posteriors[d], ref_off[d], delta=1e-9)
        self.assertLess(worst["nll"], 1e-8, msg=str(worst))
        self.assertLess(worst["post"], 1e-8, msg=str(worst))
        self.assertLess(worst["grad"], 1e-8, msg=str(worst))

        # Order / arrival / enumeration invariance on this same logical batch.
        rng = random.Random(sum(map(ord, "".join(r.key for r in recs))))
        order = list(range(n))
        rng.shuffle(order)
        shuffled_recs = tuple(recs[k] for k in order)
        morder = list(range(n))
        rng.shuffle(morder)
        shuffled_mans = tuple(mans[k] for k in morder)
        variant = evaluate_pairing(shuffled_recs, shuffled_mans, set(offsets), vocab)
        base_post = aligned_post_map(result)
        var_post = aligned_post_map(variant)
        for key, value in base_post.items():
            self.assertLess(abs(var_post[key] - value), 1e-8)
        base_grad = aligned_grad_map(result)
        var_grad = aligned_grad_map(variant)
        for rk in base_grad:
            for t, row in enumerate(base_grad[rk]):
                for v, value in enumerate(row):
                    self.assertLess(abs(var_grad[rk][t][v] - value), 1e-8)
        self.assertLess(abs(variant.nll - result.nll), 1e-8)
        return worst

    def _draw_solvable(self, rng, *, windowed, count, max_n=4):
        drawn = []
        attempts = 0
        while len(drawn) < count and attempts < 300:
            attempts += 1
            n = rng.choice(tuple(range(1, max_n + 1)))
            d_choices = (1, 2, 3) if windowed else (1, 2, 3, 4)
            d_count = rng.choice(d_choices)
            vocab, recs, mans, offsets = self._batch(rng, n, d_count, windowed=windowed)
            try:
                reference_pairing(recs, mans, offsets, vocab)
            except PairingInfeasible:
                continue
            # Our solver must agree the batch is solvable.
            report = pairing_report(recs, mans, offsets, vocab)
            self.assertTrue(report.solvable, msg="reference found a solution but solver rejected it")
            drawn.append((vocab, recs, mans, offsets))
        self.assertEqual(len(drawn), count, f"only drew {len(drawn)} solvable batches")
        return drawn

    def test_dense_feasible_batches_match_reference_within_1e_8(self):
        rng = random.Random(424242)
        worst = {"nll": 0.0, "post": 0.0, "grad": 0.0}
        for vocab, recs, mans, offsets in self._draw_solvable(rng, windowed=False, count=12, max_n=5):
            w = self._assert_matches_reference(vocab, recs, mans, offsets)
            for key in worst:
                worst[key] = max(worst[key], w[key])
        print(f"\n[stress-dense] worst diffs: {worst}")

    def test_windowed_batches_match_reference_within_1e_8(self):
        rng = random.Random(777)
        worst = {"nll": 0.0, "post": 0.0, "grad": 0.0}
        for vocab, recs, mans, offsets in self._draw_solvable(rng, windowed=True, count=10):
            w = self._assert_matches_reference(vocab, recs, mans, offsets)
            for key in worst:
                worst[key] = max(worst[key], w[key])
        print(f"\n[stress-windowed] worst diffs: {worst}")

    def test_random_unsolvable_batches_are_reported_as_batch_failures(self):
        rng = random.Random(31337)
        seen_unsolvable = 0
        for _ in range(24):
            vocab, recs, mans, offsets = self._batch(rng, rng.choice((2, 3, 4)),
                                                     rng.choice((1, 2, 3)), windowed=True)
            try:
                reference_pairing(recs, mans, offsets, vocab)
            except PairingInfeasible:
                seen_unsolvable += 1
                report = pairing_report(recs, mans, offsets, vocab)
                self.assertFalse(report.solvable)
                self.assertIsNone(report.result)
                with self.assertRaises(PairingInfeasible):
                    evaluate_pairing(recs, mans, offsets, vocab)
            else:
                self.assertTrue(pairing_report(recs, mans, offsets, vocab).solvable)
        self.assertGreaterEqual(seen_unsolvable, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

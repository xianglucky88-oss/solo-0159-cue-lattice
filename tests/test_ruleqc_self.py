"""Self-verification for the rule-graph QC subsystem.

Runs with the standard library only::

    python3 -B tests/test_ruleqc_self.py

It compares the production DP against the independent brute-force oracle on
random small cases, checks analytic gradients against central differences,
verifies the union-preserving split invariance and exercises the registry and
batch transaction semantics.  It is also a normal ``unittest`` module so an
external pytest run collects it.
"""
from __future__ import annotations

import os
import random
import sys
import unittest
from math import isclose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cuelattice import (  # noqa: E402
    KeywordWindow,
    NoCompliantPath,
    Rule,
    RuleBatchInfeasible,
    RuleConflictError,
    RuleGraph,
    RuleRecording,
    RuleRef,
    RuleRegistry,
    RulesIncomplete,
    Vocabulary,
    VersionedRule,
    evaluate_rule_batch,
    evaluate_rule_recording,
)
from cuelattice.ruleqc.engine import analyze_compliance  # noqa: E402
from cuelattice.ruleqc.oracle import oracle_rule_qc  # noqa: E402


def random_graph(rng: random.Random, width: int) -> RuleGraph:
    """Build a random reachable-ish DFA with loops and random accepting states."""
    state_count = rng.randint(1, 5)
    transitions: dict[int, dict[int, int]] = {}
    for state in range(state_count):
        row: dict[int, int] = {}
        for label in range(1, width):  # non-blank labels only
            if rng.random() < 0.55:
                row[label] = rng.randrange(state_count)
        transitions[state] = row
    accepting = {s for s in range(state_count) if rng.random() < 0.45}
    if rng.random() < 0.3 and not accepting:
        accepting.add(rng.randrange(state_count))
    return RuleGraph(transitions, start=0, accepting=accepting)


def random_scores(rng: random.Random, frames: int, width: int) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(round(rng.uniform(-2.0, 2.0), 6) for _ in range(width))
                 for _ in range(frames))


def split_graph_by_first_label(graph: RuleGraph, labels_a: set[int],
                               vocabulary: Vocabulary) -> tuple[RuleGraph, RuleGraph]:
    """Split G into two graphs whose languages partition nonempty words by
    the first collapsed label (union exactly L(G))."""
    compiled = graph.bind(vocabulary)
    wrapper = compiled.state_count      # new dispatch start
    dead = compiled.state_count + 1    # explicit rejecting sink
    count = dead + 1

    def build(labels: set[int]) -> RuleGraph:
        table = {s: dict(row) for s, row in enumerate(compiled.maps)}
        wrapper_row: dict[int, int] = {}
        for label in range(1, vocabulary.size):
            if label in labels:
                wrapper_row[label] = compiled.maps[compiled.start].get(label, dead)
            else:
                wrapper_row[label] = dead
        table[wrapper] = wrapper_row
        table[dead] = {}
        accepting = set(compiled.accepting)
        return RuleGraph(table, start=wrapper, accepting=accepting, states=count)

    all_labels = set(range(1, vocabulary.size))
    return build(labels_a), build(all_labels - labels_a)


class OracleComparisonTests(unittest.TestCase):
    def test_random_cases_match_brute_force_reference(self):
        rng = random.Random(20261210)
        max_q_err = max_loss_err = max_rule_err = max_grad_err = 0.0
        compared = 0
        infeasible = 0
        for case in range(240):
            width = rng.randint(2, 4)
            vocab = Vocabulary(tuple(f"c{i}" for i in range(width)), blank=0)
            frames = rng.randint(1, 7)
            keyword = rng.randint(1, width - 1)
            w0 = rng.randint(0, frames - 1)
            w1 = rng.randint(w0 + 1, frames)
            window = KeywordWindow(w0, w1)
            rule_count = rng.randint(1, 3)
            graphs = tuple(random_graph(rng, width).bind(vocab) for _ in range(rule_count))
            scores = random_scores(rng, frames, width)

            analysis = analyze_compliance(
                key=f"case{case}", vocabulary=vocab, scores=scores, keyword=keyword,
                windows=(window,), graphs=graphs)
            try:
                oracle = oracle_rule_qc(
                    vocabulary=vocab, scores=scores, keyword=keyword,
                    windows=(window,), graphs=graphs, path_limit=200_000)
            except ValueError:
                self.assertFalse(analysis.feasible,
                                 f"case {case}: oracle infeasible but engine feasible")
                infeasible += 1
                continue

            self.assertTrue(analysis.feasible, f"case {case}: engine infeasible")
            max_q_err = max(max_q_err, abs(analysis.compliance_probability -
                                            oracle.compliance_probability))
            max_loss_err = max(max_loss_err, abs(analysis.loss - oracle.loss))
            max_rule_err = max(max_rule_err,
                               max(abs(a - b) for a, b in zip(
                                   analysis.rule_probabilities,
                                   oracle.rule_probabilities)))
            max_grad_err = max(
                max_grad_err,
                max(abs(a - b) for ra, rb in zip(analysis.gradient, oracle.gradient)
                    for a, b in zip(ra, rb)))
            # Conditional rule probabilities must sum-consistent with overlap.
            for p in analysis.rule_probabilities:
                self.assertTrue(0.0 <= p <= 1.0 + 1e-12)
            compared += 1

        self.assertGreater(compared, 100)
        self.assertGreater(infeasible, 0)  # random windows/graphs produce infeasible cases
        self.assertLess(max_q_err, 1e-10, max_q_err)
        self.assertLess(max_loss_err, 1e-10, max_loss_err)
        self.assertLess(max_rule_err, 1e-10, max_rule_err)
        self.assertLess(max_grad_err, 1e-10, max_grad_err)
        print(f"\n[oracle] compared={compared} infeasible={infeasible} "
              f"maxerr q={max_q_err:.2e} loss={max_loss_err:.2e} "
              f"rule={max_rule_err:.2e} grad={max_grad_err:.2e}")

    def test_window_boundary_runs(self):
        vocab = Vocabulary(("B", "K", "X"), blank=0)
        # Graph accepts any collapsed sequence containing K as the first symbol
        # followed by anything: K (X|K)*  (loop all non-blank after K).
        g = RuleGraph({0: {1: 1}, 1: {1: 1, 2: 1}}, start=0, accepting={1}).bind(vocab)
        # Path [K,K,K] occupies frames 0..2 as one maximal run [0,3).
        scores = ((0.0, 5.0, -5.0),) * 4
        path_like = RuleRecording("boundary", vocab, scores, keyword=1,
                                  window=(0, 3), rules=(g,))
        rep = evaluate_rule_recording(path_like)
        self.assertGreater(rep.compliance_probability, 0.0)
        # Window [1,3) does NOT contain run [0,3); but other paths with a K
        # run starting at frame >=1 exist, so the event is still nonempty.
        rec2 = RuleRecording("boundary2", vocab, scores, keyword=1,
                             window=(1, 3), rules=(g,))
        rep2 = evaluate_rule_recording(rec2)
        self.assertGreater(rep2.compliance_probability, 0.0)
        # Width-one window at frame 2: witness needs a K run exactly [2,3).
        rec3 = RuleRecording("boundary3", vocab, scores, keyword=1,
                             window=(2, 3), rules=(g,))
        rep3 = evaluate_rule_recording(rec3)
        o3 = oracle_rule_qc(vocabulary=vocab, scores=scores, keyword=1,
                            windows=(KeywordWindow(2, 3),), graphs=(g,))
        self.assertAlmostEqual(rep3.compliance_probability, o3.compliance_probability,
                               delta=1e-12)
        self.assertAlmostEqual(rep3.loss, o3.loss, delta=1e-12)

    def test_multiple_windows_any_contains_run(self):
        vocab = Vocabulary(("B", "K"), blank=0)
        g = RuleGraph({0: {1: 0}}, start=0, accepting={0}).bind(vocab)  # accepts (K*)
        scores = ((0.0, 0.0),) * 5
        rec = RuleRecording("mw", vocab, scores, keyword=1,
                            window=(KeywordWindow(0, 1), KeywordWindow(4, 5)), rules=(g,))
        rep = evaluate_rule_recording(rec)
        o = oracle_rule_qc(vocabulary=vocab, scores=scores, keyword=1,
                           windows=rec.windows, graphs=(g,))
        self.assertAlmostEqual(rep.compliance_probability, o.compliance_probability, delta=1e-12)
        self.assertAlmostEqual(rep.loss, o.loss, delta=1e-12)


class GradientTests(unittest.TestCase):
    def test_analytic_gradient_matches_central_differences(self):
        rng = random.Random(4242)
        vocab = Vocabulary(("B", "松", "岩", "码"), blank=0)
        g = RuleGraph({0: {1: 1, 3: 2}, 1: {3: 2, 1: 1}, 2: {2: 2, 3: 2}},
                      start=0, accepting={2}).bind(vocab)
        scores = random_scores(rng, 6, 4)
        rec = RuleRecording("fd", vocab, scores, keyword=3, window=(1, 5), rules=(g,))
        report = evaluate_rule_recording(rec)
        h = 1e-6
        max_err = 0.0
        for frame in range(6):
            for label in range(4):
                row = list(scores[frame])
                base = row[label]
                row[label] = base + h
                up = RuleRecording("fd", vocab, scores[:frame] + (tuple(row),) + scores[frame + 1:],
                                   3, (1, 5), rules=(g,))
                row_m = list(scores[frame])
                row_m[label] = base - h
                down = RuleRecording("fd", vocab,
                                     scores[:frame] + (tuple(row_m),) + scores[frame + 1:],
                                     3, (1, 5), rules=(g,))
                fd = (evaluate_rule_recording(up).loss -
                      evaluate_rule_recording(down).loss) / (2 * h)
                max_err = max(max_err, abs(fd - report.sample_gradient[frame][label]))
        self.assertLess(max_err, 2e-6, f"finite-difference gradient mismatch {max_err}")
        print(f"\n[grad] max central-difference error={max_err:.2e}")

    def test_gradient_conservation(self):
        vocab = Vocabulary(("B", "a", "b"), blank=0)
        g = RuleGraph({0: {1: 1, 2: 1}, 1: {2: 1}, 2: {1: 2}}, start=0,
                      accepting={1, 2}).bind(vocab)
        rec = RuleRecording("cons", vocab, ((0.1, -0.2, 0.3),) * 5,
                            keyword=1, window=(0, 5), rules=(g,))
        rep = evaluate_rule_recording(rec)
        for row in rep.sample_gradient:
            self.assertAlmostEqual(sum(row), 0.0, delta=1e-12)


class InvarianceTests(unittest.TestCase):
    def test_split_preserves_loss_and_gradient(self):
        rng = random.Random(777)
        compared = 0
        for case in range(60):
            width = rng.randint(3, 5)
            vocab = Vocabulary(tuple(f"c{i}" for i in range(width)), blank=0)
            frames = rng.randint(3, 9)
            keyword = rng.randint(1, width - 1)
            w0 = rng.randint(0, frames - 1)
            window = KeywordWindow(w0, rng.randint(w0 + 1, frames))
            g = random_graph(rng, width)
            scores = random_scores(rng, frames, width)
            labels_a = {l for l in range(1, width) if rng.random() < 0.5}
            g1, g2 = split_graph_by_first_label(g, labels_a, vocab)

            try:
                single = evaluate_rule_recording(
                    RuleRecording("inv", vocab, scores, keyword, window, rules=(g,)))
            except NoCompliantPath:
                continue  # random graph/window/keyword combination is structurally empty
            split = evaluate_rule_recording(
                RuleRecording("inv", vocab, scores, keyword, window, rules=(g1, g2)))

            self.assertLess(abs(single.compliance_probability - split.compliance_probability),
                            1e-10, case)
            self.assertLess(abs(single.loss - split.loss), 1e-9, case)
            grad_err = max(abs(a - b) for ra, rb in zip(single.sample_gradient,
                                                        split.sample_gradient)
                           for a, b in zip(ra, rb))
            self.assertLess(grad_err, 1e-9, f"case {case} grad err {grad_err}")
            # Per-rule reports are the only allowed difference.
            self.assertEqual(len(split.rule_probabilities), 2)
            for p in split.rule_probabilities:
                self.assertTrue(0.0 <= p <= 1.0 + 1e-12)
            compared += 1
        self.assertGreater(compared, 10)

    def test_duplicate_rule_factorization_invariant_at_scale(self):
        vocab = Vocabulary(("B", "a", "b", "k"), blank=0)
        # Compact DFA for (a|b)* k (a|b)* -- many accepted strings, few states.
        g = RuleGraph({0: {1: 0, 2: 0, 3: 1}, 1: {1: 1, 2: 1}},
                      start=0, accepting={1}, name="ab*k-ab*").bind(vocab)
        frames = 40
        rng = random.Random(99)
        scores = random_scores(rng, frames, 4)
        window = KeywordWindow(0, frames)
        one = evaluate_rule_recording(RuleRecording("big", vocab, scores, 3, window, rules=(g,)))
        two = evaluate_rule_recording(RuleRecording("big", vocab, scores, 3, window,
                                                     rules=(g, g)))
        self.assertLess(abs(one.loss - two.loss), 1e-12)
        self.assertLess(max(abs(a - b) for ra, rb in zip(one.sample_gradient,
                                                          two.sample_gradient)
                            for a, b in zip(ra, rb)), 1e-12)
        self.assertTrue(0.0 < one.compliance_probability <= 1.0)
        # Gradient still matches finite differences on a few coordinates.
        h = 1e-6
        for frame, label in ((0, 0), (12, 3), (39, 1)):
            row = list(scores[frame])
            base = row[label]
            row[label] = base + h
            up = evaluate_rule_recording(RuleRecording(
                "big", vocab, scores[:frame] + (tuple(row),) + scores[frame + 1:],
                3, window, rules=(g,))).loss
            row2 = list(scores[frame])
            row2[label] = base - h
            down = evaluate_rule_recording(RuleRecording(
                "big", vocab, scores[:frame] + (tuple(row2),) + scores[frame + 1:],
                3, window, rules=(g,))).loss
            fd = (up - down) / (2 * h)
            self.assertLess(abs(fd - one.sample_gradient[frame][label]), 5e-6)


class RegistryAndBatchTests(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary(("空白", "松", "岩", "码"), blank=0)
        self.greet = RuleGraph({0: {1: 1, 3: 2}, 1: {3: 2, 1: 1}, 2: {2: 2}},
                               start=0, accepting={2}, name="greet")
        self.other = RuleGraph({0: {2: 1}, 1: {3: 1}}, start=0, accepting={1}, name="other")
        self.scores = ((0.0, -0.5, 0.2, -0.1),) * 5
        self.window = (1, 5)

    def test_registry_dedup_conflict_and_versions(self):
        reg = RuleRegistry(default_station="station-a")
        ref = RuleRef("greeting", "v1", "station-a")
        outcome = reg.submit(VersionedRule(ref, self.greet))
        self.assertEqual(outcome.status, "accepted")
        self.assertEqual(len(reg), 1)

        dup = reg.submit(VersionedRule(RuleRef("greeting", 1, "station-a"), self.greet))
        self.assertEqual(dup.status, "duplicate")
        self.assertEqual(len(reg), 1)

        with self.assertRaises(RuleConflictError) as ctx:
            reg.submit(VersionedRule(ref, self.other))
        self.assertIn("greeting", str(ctx.exception))
        self.assertEqual(len(reg), 1)  # conflict not stored

        # Newer version then an old-version submission is flagged.
        reg.submit(VersionedRule("greeting", "v2", self.greet, station="station-a"))
        old_outcome = reg.submit(VersionedRule("greeting", "v1", self.greet,
                                               station="station-a"))
        # v1 exact key already existed as the first submission -> duplicate.
        self.assertEqual(old_outcome.status, "duplicate")
        reg2 = RuleRegistry()
        reg2.submit(VersionedRule("greeting", 2, self.greet))
        stale = reg2.submit(VersionedRule("greeting", 1, self.greet))
        self.assertEqual(stale.status, "outdated")
        self.assertEqual(stale.previous_latest, 2)

        report = reg2.ingest([
            VersionedRule("x", 1, self.greet),
            VersionedRule("x", 1, self.other),       # conflict
            VersionedRule("y", 3, self.other),
            VersionedRule("y", 2, self.other),        # old submission
            VersionedRule("y", 3, self.other),       # duplicate
        ])
        self.assertEqual(len(report.conflicts), 1)
        self.assertEqual(len(report.duplicates), 1)
        self.assertEqual(len(report.outdated), 1)
        self.assertEqual(len(report.accepted), 3)

    def test_missing_query_blocks_batch_then_runs(self):
        reg = RuleRegistry(default_station="station-a")
        rec = RuleRecording("rec-1", self.vocab, self.scores, keyword=3,
                           window=self.window,
                           rules=(RuleRef("greeting", "v1", "station-a"),),
                           station="station-a")
        missing = reg.missing_for((rec,))
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0].recording_key, "rec-1")
        with self.assertRaises(RulesIncomplete) as ctx:
            evaluate_rule_batch((rec,), reg)
        self.assertEqual(len(ctx.exception.missing), 1)

        reg.submit(VersionedRule(RuleRef("greeting", "v1", "station-a"), self.greet))
        result = evaluate_rule_batch((rec,), reg)
        self.assertEqual(result.keys, ("rec-1",))
        self.assertAlmostEqual(result.loss, result.reports[0].loss, delta=1e-15)
        self.assertEqual(len(result.reports[0].rule_probabilities), 1)
        # Declaring the older pinned version while v2 exists flags outdated.
        reg.submit(VersionedRule(RuleRef("greeting", "v2", "station-a"), self.greet))
        result2 = evaluate_rule_batch((rec,), reg)
        self.assertEqual(len(result2.outdated), 1)
        self.assertIn("v1", result2.outdated[0].display)

    def test_batch_equal_weight_and_scaled_gradients(self):
        reg = RuleRegistry()
        reg.submit(Rule("g", 1, self.greet))
        rec1 = RuleRecording("a", self.vocab, self.scores, 3, self.window,
                             rules=(RuleRef("g", 1),))
        rec2 = RuleRecording("b", self.vocab,
                             tuple((x * 0.7 - 0.1 for x in row) for row in self.scores),
                             3, (0, 4), rules=(RuleRef("g", 1),))
        result = evaluate_rule_batch((rec1, rec2), reg, reduction="mean")
        raw1 = evaluate_rule_recording(rec1, registry=reg)
        raw2 = evaluate_rule_recording(rec2, registry=reg)
        self.assertAlmostEqual(result.loss, (raw1.loss + raw2.loss) / 2, delta=1e-14)
        for got, raw in zip(result.reports[0].gradient, raw1.sample_gradient):
            for a, b in zip(got, raw):
                self.assertAlmostEqual(a, b / 2, delta=1e-15)
        total = evaluate_rule_batch((rec1, rec2), reg, reduction="sum")
        self.assertAlmostEqual(total.loss, raw1.loss + raw2.loss, delta=1e-14)
        for got, raw in zip(total.reports[0].gradient, raw1.sample_gradient):
            for a, b in zip(got, raw):
                self.assertAlmostEqual(a, b, delta=1e-15)
        # Order preserved despite any internal grouping.
        self.assertEqual(result.keys, ("a", "b"))

    def test_padded_gradients_zero_on_padding(self):
        from cuelattice import PaddedRuleRecording
        reg = RuleRegistry()
        reg.submit(Rule("g", 1, self.greet))
        padded = PaddedRuleRecording(
            "p", self.scores + ((0.0, 0.0, 0.0, 0.0),) * 3, 5, 3, self.window,
            rules=(RuleRef("g", 1),))
        result = evaluate_rule_batch((padded,), reg, vocabulary=self.vocab)
        padded_grad = result.padded_gradients((8,))
        self.assertEqual(len(padded_grad[0]), 8)
        self.assertEqual(padded_grad[0][5], (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(len(result.reports[0].gradient), 5)

    def test_infeasible_recording_names_key_and_blocks_batch(self):
        # Graph accepts exactly the collapsed word (1,); keyword class 2 can
        # therefore never witness, however the frames are emitted.
        only_a = RuleGraph({0: {1: 1}, 1: {}}, start=0, accepting={1})
        bad = RuleRecording("hopeless", self.vocab, self.scores, keyword=2,
                            window=(0, 5), rules=(only_a,))
        with self.assertRaises(NoCompliantPath) as ctx:
            evaluate_rule_recording(bad)
        self.assertEqual(ctx.exception.key, "hopeless")

        good = RuleRecording("fine", self.vocab, self.scores, keyword=3,
                             window=self.window, rules=(self.greet,))
        with self.assertRaises(RuleBatchInfeasible) as ctx:
            evaluate_rule_batch((good, bad))
        self.assertIn("hopeless", ctx.exception.keys)

    def test_duplicate_keys_rejected(self):
        rec = RuleRecording("dup", self.vocab, self.scores, 3, self.window,
                            rules=(self.greet,))
        with self.assertRaises(Exception):
            evaluate_rule_batch((rec, RuleRecording("dup", self.vocab, self.scores, 3,
                                                     self.window, rules=(self.greet,))))


class DirectGraphApiTests(unittest.TestCase):
    def test_graph_construction_shapes_and_names(self):
        vocab = Vocabulary(("blank", "松", "岩"), blank=0)
        g1 = RuleGraph({0: {"松": 1}, 1: {"岩": 1}}, start=0, accepting={1})
        g2 = RuleGraph.from_edges(((0, 1, 1), (1, 2, 1)), start=0, accepting={1})
        # Dense rows are indexed by full vocabulary label index (0=blank unused).
        g3 = RuleGraph.from_matrix([[-1, 1, -1], [-1, -1, 1]], start=0, accepting={1})
        b1 = g1.bind(vocab)
        b2 = g2.bind(vocab)
        b3 = g3.bind(vocab)
        self.assertTrue(b1.accepts_sequence((1, 2)))
        self.assertFalse(b1.accepts_sequence((2,)))
        self.assertEqual(b1.maps, b2.maps)  # name labels resolve to the same table
        self.assertEqual(b2.maps, b3.maps)
        self.assertEqual(g2.fingerprint, g3.fingerprint)  # same canonical content
        rec = RuleRecording("named", vocab, ((0.0, 1.0, 0.0),) * 4,
                            keyword="松", window=(0, 4), rules=(g1,))
        rep = evaluate_rule_recording(rec)
        self.assertGreater(rep.compliance_probability, 0.0)

    def test_flexible_ref_and_rule_constructors(self):
        vocab = Vocabulary(("B", "a"), blank=0)
        g = RuleGraph({0: {1: 0}}, start=0, accepting={0})
        ref1 = RuleRef("r", "v1")
        ref2 = RuleRef("s", "r", 1)
        ref3 = RuleRef({"rule_id": "r", "version": "2", "station": "s"})
        self.assertEqual(ref1.key, ("default", "r", 1))
        self.assertEqual(ref2.key, ("s", "r", 1))
        self.assertEqual(ref3.key, ("s", "r", 2))
        rule = VersionedRule("r", 1, g, station="s")
        self.assertEqual(rule.ref.key, ("s", "r", 1))
        reg = RuleRegistry()
        self.assertEqual(reg.submit(rule).status, "accepted")
        self.assertEqual(reg.submit(VersionedRule("r", "1", g, station="s")).status,
                         "duplicate")


class ContractReferenceTests(unittest.TestCase):
    """Fixed fixtures with values from the independent brute-force reference."""

    def test_hardcoded_reference_values_within_contract_tolerance(self):
        vocab = Vocabulary(("B", "松", "码"), blank=0)
        g1 = RuleGraph({0: {1: 1}, 1: {1: 1, 2: 2}, 2: {}}, start=0, accepting={2})
        g2 = RuleGraph({0: {1: 0, 2: 1}, 1: {1: 1, 2: 1}}, start=0, accepting={1})
        scores1 = ((0.0, 1.0, -0.5), (-0.5, 0.0, 1.0),
                   (1.0, -1.0, 0.5), (0.0, 0.0, 0.0))
        rec1 = RuleRecording("fixed-1", vocab, scores1, keyword=2, window=(1, 4),
                            rules=(g1, g2))
        g3 = RuleGraph({0: {2: 1}, 1: {1: 1}}, start=0, accepting={1})
        scores2 = ((0.3, -0.2, 0.4),) * 3
        rec2 = RuleRecording("fixed-2", vocab, scores2, keyword=2, window=(0, 3),
                              rules=(g3,))

        result = evaluate_rule_batch((rec1, rec2), reduction="mean")
        r1, r2 = result.reports
        # Independent reference values (brute-force enumeration, fsum masses).
        self.assertAlmostEqual(r1.compliance_probability, 0.7695898592238493, delta=1e-8)
        self.assertAlmostEqual(r1.loss, 0.26189755640164114, delta=1e-8)
        self.assertAlmostEqual(r1.rule_probabilities[0], 0.38604894233844217, delta=1e-8)
        self.assertAlmostEqual(r1.rule_probabilities[1], 1.0, delta=1e-8)
        ref_grad1 = [
            [-0.020730093458878357, -0.056350236351526695, 0.07708032981040512],
            [0.037197003582700755, 0.06132749101310761, -0.09852449459580837],
            [0.056694870493192995, 0.0076728163562593404, -0.06436768684945227],
            [0.043251682474223285, 0.043251682474223285, -0.08650336494844657],
        ]
        for got_row, ref_row in zip(r1.sample_gradient, ref_grad1, strict=True):
            for got, ref in zip(got_row, ref_row, strict=True):
                self.assertAlmostEqual(got, ref, delta=1e-8)
        self.assertAlmostEqual(r2.compliance_probability, 0.5148702421396132, delta=1e-8)
        self.assertAlmostEqual(r2.loss, 0.6638403670753609, delta=1e-8)
        expected_batch_loss = (0.26189755640164114 + 0.6638403670753609) / 2
        self.assertAlmostEqual(result.loss, expected_batch_loss, delta=1e-8)
        # Mean reduction scales every returned per-frame gradient by 1/B.
        for got_row, sample_row in zip(r1.gradient, r1.sample_gradient, strict=True):
            for got, sample in zip(got_row, sample_row, strict=True):
                self.assertAlmostEqual(got, sample / 2.0, delta=1e-12)
        # Gradients are returned at the original effective frame identities.
        self.assertEqual([len(row) for row in r1.gradient], [3] * 4)
        self.assertEqual([len(row) for row in r2.gradient], [3] * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

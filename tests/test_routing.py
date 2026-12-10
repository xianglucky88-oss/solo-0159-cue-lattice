"""Regression tests for cuelattice.routing (Python standard library only).

Run with::

    python3 -m unittest discover -s tests -v

The numerical contract is cross-checked against the independent brute-force
route oracle and central finite differences of the batch loss.
"""
from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cuelattice import Utterance, Vocabulary, Window, analyze  # noqa: E402
from cuelattice.routing import (  # noqa: E402
    ChannelBundle, ChannelDeclaration, ChannelsNotReady, NoCompleteRoute,
    RecordingRequest, RouteRecording, RoutingBatchError, RoutingBatchIngest,
    RoutingRequest, StationReport, TranscriptNoSolution, analyze_routing,
    build_recording, enumerate_routing_routes, evaluate_routing_batch,
    routing_oracle,
)


def small_recording(**overrides) -> RouteRecording:
    vocabulary = Vocabulary(("blank", "a", "b"), blank=0)
    scores = {
        "c0": ((0.0, 4.0, 0.0), (0.0, 0.0, 4.0), (0.0, 4.0, 0.0)),
        "c1": ((4.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 0.0, 0.0)),
    }
    defaults = dict(
        key="unit", vocabulary=vocabulary, scores=scores,
        availability=(("c0", "c1"), ("c0", "c1"), ("c0", "c1")),
        max_switches=1, target=(1, 1),
        windows=(Window(0, 0, 1), Window(1, 2, 3)),
        stations={"c0": "s-a", "c1": "s-b"}, versions={"c0": "v1", "c1": "v1"},
    )
    defaults.update(overrides)
    return build_recording(**defaults)


class OracleAgreementTests(unittest.TestCase):
    def test_tiny_case_matches_brute_force(self):
        rec = small_recording()
        analysis = analyze_routing(rec)
        oracle = routing_oracle(rec)
        self.assertEqual(analysis.route_count, oracle.route_count)
        self.assertEqual(oracle.enumerated_routes, oracle.route_count)
        self.assertAlmostEqual(analysis.loss, oracle.loss, places=12)
        self.assertAlmostEqual(analysis.log_route_mass, oracle.log_route_mass, places=12)
        for t in range(3):
            for c in range(2):
                self.assertAlmostEqual(
                    analysis.channel_posteriors[t][c],
                    oracle.channel_posteriors[t][c], places=10)
            self.assertAlmostEqual(sum(analysis.channel_posteriors[t]), 1.0, places=12)
        for c in range(2):
            for t in range(3):
                for k in range(3):
                    self.assertAlmostEqual(
                        analysis.gradient[c][t][k], oracle.gradient[c][t][k], places=10)
                self.assertAlmostEqual(sum(analysis.gradient[c][t]), 0.0, places=10)

    def test_single_channel_reduces_to_legacy_ctc(self):
        voc = Vocabulary(("空白", "松", "岩"))
        scores = ((0, 2, -1), (2, 0, -1), (0, 2, -1), (1, 1, -1))
        target = (1, 1)
        windows = (Window(0, 0, 1), Window(1, 2, 4))
        rec = build_recording("c1", voc, {"only": scores}, max_switches=0,
                              target=target, windows=windows)
        routing = analyze_routing(rec)
        legacy = analyze(Utterance("c1", voc, scores, target, windows))
        self.assertEqual(routing.route_count, 1)
        self.assertAlmostEqual(routing.loss, legacy.loss, places=12)
        for t in range(4):
            for k in range(3):
                self.assertAlmostEqual(routing.gradient[0][t][k],
                                       legacy.gradient[t][k], places=12)

    def test_non_default_blank_index(self):
        voc = Vocabulary(("x", "blank", "y"), blank=1)
        scores = {
            "c0": ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
            "c1": ((0.0, 0.0, 4.0), (0.0, 0.0, 4.0), (4.0, 0.0, 0.0)),
        }
        rec = build_recording("blank1", voc, scores,
                              availability=(("c0", "c1"),) * 3, max_switches=2,
                              target=(2,), windows=(Window(0, 1, 3),))
        analysis = analyze_routing(rec)
        oracle = routing_oracle(rec)
        self.assertAlmostEqual(analysis.loss, oracle.loss, places=10)
        for c in range(2):
            for t in range(3):
                for k in range(3):
                    self.assertAlmostEqual(analysis.gradient[c][t][k],
                                           oracle.gradient[c][t][k], places=9)

    def test_dropout_segments_and_switch_budget(self):
        voc = Vocabulary(("blank", "a"))
        scores = {"c0": ((0.0, 3.0),) * 8, "c1": ((3.0, 0.0),) * 8}
        availability = (
            ("c0", "c1"), ("c0", "c1"),
            ("c1",), ("c1",),                # c0 outage segment
            ("c0", "c1"), ("c0", "c1"),
            ("c0",), ("c0",),                # c1 outage segment
        )
        # Forced switches: c0/c1 at frames 2-3 require c1; frames 6-7 c0.
        # K=2 allows the two recovery transitions; K=1 must reject routing.
        rec_ok = build_recording("seg", voc, scores, availability=availability,
                                 max_switches=4, target=(1,),
                                 windows=(Window(0, 0, 8),))
        result = analyze_routing(rec_ok)
        oracle = routing_oracle(rec_ok, max_routes=200_000)
        self.assertAlmostEqual(result.loss, oracle.loss, places=9)
        self.assertEqual(result.route_count, oracle.enumerated_routes)
        # A zero cap cannot follow the c1 block (frames 2-3) and the c0 block
        # (frames 6-7) while keeping one channel throughout; K=1 can by staying
        # on c1 until the final c0-only frames.
        rec_zero = build_recording("seg-zero", voc, scores, availability=availability,
                                    max_switches=0, target=(1,))
        with self.assertRaises(NoCompleteRoute):
            analyze_routing(rec_zero)
        rec_one = build_recording("seg-one", voc, scores, availability=availability,
                                   max_switches=1, target=(1,))
        self.assertGreater(analyze_routing(rec_one).route_count, 0)

    def test_empty_axis_cases(self):
        voc = Vocabulary(("blank", "a"))
        empty_target = build_recording("empty", voc, {"c0": ()}, target=())
        result = analyze_routing(empty_target)
        self.assertEqual(result.loss, 0.0)
        self.assertEqual(result.gradient, ((),))
        self.assertEqual(result.route_count, 1)
        nonempty = build_recording("empty-bad", voc, {"c0": ()}, target=(1,))
        with self.assertRaises(TranscriptNoSolution):
            analyze_routing(nonempty)


class GradientTests(unittest.TestCase):
    def test_finite_difference_batch_mean(self):
        rec = small_recording()
        batch = evaluate_routing_batch((rec,), reduction="mean")
        item = batch.items[0]
        step = 1e-3

        def loss_at(c: int, t: int, k: int, delta: float) -> float:
            rows = [list(row) for row in rec.bundles[c].scores]
            rows[t][k] = float(rows[t][k]) + delta
            new_bundle = replace(rec.bundles[c],
                                  scores=tuple(tuple(r) for r in rows))
            new_bundles = list(rec.bundles)
            new_bundles[c] = new_bundle
            new_rec = replace(rec, bundles=tuple(new_bundles))
            return evaluate_routing_batch((new_rec,)).loss

        for c, t, k in ((0, 0, 1), (1, 1, 0), (0, 2, 2)):
            fd = (loss_at(c, t, k, step) - loss_at(c, t, k, -step)) / (2 * step)
            self.assertLess(abs(fd - item.gradient[c][t][k]), 2e-7,
                            msg=(c, t, k, fd, item.gradient[c][t][k]))

    def test_inactive_slot_gradient_exactly_zero(self):
        voc = Vocabulary(("blank", "a"))
        rec = build_recording("zero-slot", voc,
                              {"c0": ((0.0, 3.0), (0.0, 3.0)),
                               "c1": ((3.0, 0.0), (3.0, 0.0))},
                              availability=(("c0",), ("c0",)),
                              max_switches=0, target=(1,))
        result = analyze_routing(rec)
        # c1 is declared but never available: every c1 slot is off all routes.
        self.assertTrue(all(not row[1] for row in result.active_slots))
        for t in range(2):
            self.assertEqual(result.gradient[1][t], (0.0, 0.0))
            self.assertEqual(result.channel_routings[1].gradient[t], (0.0, 0.0))


class FailureBatchTests(unittest.TestCase):
    def test_two_failure_modes_reported_separately_and_batch_rejected(self):
        voc = Vocabulary(("blank", "a"))
        good = build_recording("good", voc, {"c0": ((0.0, 3.0), (3.0, 0.0), (0.0, 3.0))},
                              target=(1,), windows=(Window(0, 0, 1),))
        no_route = build_recording("no-route", voc,
                                   {"c0": ((0, 0), (0, 0)), "c1": ((0, 0), (0, 0))},
                                   availability=(("c0", "c1"), ()), target=(1,))
        no_solution = build_recording("no-sol", voc, {"c0": ((4, 0), (4, 0))},
                                      target=(1, 1))
        with self.assertRaises(NoCompleteRoute):
            analyze_routing(no_route)
        with self.assertRaises(TranscriptNoSolution):
            analyze_routing(no_solution)
        with self.assertRaises(RoutingBatchError) as ctx:
            evaluate_routing_batch((good, no_route, no_solution))
        kinds = {failure.kind for failure in ctx.exception.failures}
        self.assertEqual(kinds, {"no_complete_route", "transcript_no_solution"})
        self.assertEqual([f.key for f in ctx.exception.failures], ["no-route", "no-sol"])

    def test_duplicate_keys_rejected(self):
        rec = small_recording()
        with self.assertRaises(ValueError):
            evaluate_routing_batch((rec, rec))


class IngestAndInvarianceTests(unittest.TestCase):
    def _request(self, station_map):
        voc = Vocabulary(("blank", "a", "b", "d"))
        T, C = 10, 4
        channels = [f"mic{i}" for i in range(C)]
        scores = {c: tuple(tuple(float((i * 7 + t * 3 + k) % 5 - 2) for k in range(4))
                           for t in range(T)) for i, c in enumerate(channels)}
        availability = tuple(
            tuple(c for i, c in enumerate(channels)
                  if not (i == 1 and 3 <= t < 6) and not (i == 2 and 7 <= t < 9))
            for t in range(T))
        declarations = tuple(ChannelDeclaration(c, station_map[c], "ver-1") for c in channels)
        req = RecordingRequest(key="inv", vocabulary=voc, channels=declarations,
                                max_switches=3, target=(1, 2, 1),
                                windows=(Window(0, 0, 3), Window(1, 3, 7), Window(2, 7, 10)),
                                availability=availability)
        return RoutingRequest((req,)), scores, channels, availability, voc

    def _reports(self, request, scores, channels, station_map, *, shuffle=False,
                 add_empty=False):
        by_station = {}
        for c in channels:
            bundle = ChannelBundle("inv", c, station_map[c], "ver-1", scores[c])
            by_station.setdefault(station_map[c], []).append(bundle)
        reports = [StationReport(station=s, bundles=tuple(bundles))
                   for s, bundles in by_station.items()]
        if shuffle:
            reports = list(reversed(reports))
        if add_empty:
            reports.append(StationReport("empty-endpoint", ()))
        return tuple(reports)

    def test_station_order_arrival_empty_station_invariance(self):
        maps = [
            {c: c + "-ep" for c in ("mic0", "mic1", "mic2", "mic3")},
            {c: "hub" for c in ("mic0", "mic1", "mic2", "mic3")},
            {"mic0": "A", "mic2": "A", "mic1": "B", "mic3": "B"},
        ]
        base_map = maps[0]
        request, scores, channels, availability, voc = self._request(base_map)
        base_rec = RouteRecording(
            key="inv", vocabulary=voc,
            bundles=tuple(ChannelBundle("inv", c, base_map[c], "ver-1", scores[c])
                          for c in channels),
            max_switches=3, target=(1, 2, 1),
            windows=(Window(0, 0, 3), Window(1, 3, 7), Window(2, 7, 10)),
            availability=availability)
        reference = analyze_routing(base_rec)
        ref_post = {c: reference.channel_routings[i].posterior for i, c in enumerate(channels)}
        ref_grad = {c: reference.channel_routings[i].gradient for i, c in enumerate(channels)}

        for station_map in maps:
            for shuffle in (False, True):
                for add_empty in (False, True):
                    req, _, _, _, _ = self._request(station_map)
                    ingest = RoutingBatchIngest(req)
                    ingest.submit_many(self._reports(
                        req, scores, channels, station_map,
                        shuffle=shuffle, add_empty=add_empty))
                    self.assertTrue(ingest.is_ready())
                    result = ingest.evaluate()
                    canonical = result.canonical_gradients()["inv"]
                    item = result.items[0]
                    for i, c in enumerate(channels):
                        for t in range(10):
                            self.assertAlmostEqual(
                                item.channel_posteriors[t][i], ref_post[c][t], places=12)
                        for t in range(10):
                            for k in range(4):
                                self.assertAlmostEqual(
                                    canonical[c][t][k], ref_grad[c][t][k], places=12)
                    grouped = result.gradients_by_station()
                    for c in channels:
                        st = station_map[c]
                        for t in range(10):
                            for k in range(4):
                                self.assertAlmostEqual(
                                    grouped[st]["inv"][c][t][k],
                                    ref_grad[c][t][k], places=12)
                    self.assertNotIn("empty-endpoint", grouped)

    def test_missing_and_wrong_version_are_not_dropout(self):
        station_map = {"mic0": "A", "mic1": "B", "mic2": "A", "mic3": "B"}
        request, scores, channels, _, _ = self._request(station_map)
        ingest = RoutingBatchIngest(request)
        reports = self._reports(request, scores, channels, station_map)
        filtered = tuple(StationReport(
            r.station, tuple(b for b in r.bundles if b.channel != "mic3"))
            for r in reports)
        ingest.submit_many(filtered)
        self.assertFalse(ingest.is_ready())
        missing = ingest.missing_refs()
        self.assertIn("mic3", {ref.channel for ref in missing})
        with self.assertRaises(ChannelsNotReady):
            ingest.evaluate()

        wrong = RoutingBatchIngest(request)
        wrong_reports = []
        for report in self._reports(request, scores, channels, station_map):
            bundles = [replace(b, version="other") if b.channel == "mic0" else b
                       for b in report.bundles]
            wrong_reports.append(StationReport(report.station, tuple(bundles)))
        wrong.submit_many(wrong_reports)
        with self.assertRaises(ChannelsNotReady):
            wrong.assemble()


class LongRecordingTests(unittest.TestCase):
    def test_medium_multi_segment_recording(self):
        import random
        rng = random.Random(7)
        voc = Vocabulary(("blank", "a", "b", "c"), blank=0)
        T, C, V = 500, 4, 4
        channels = [f"mic{i}" for i in range(C)]
        scores = {c: tuple(tuple(float(rng.randint(-3, 3)) for _ in range(V))
                           for _ in range(T)) for c in channels}
        blocks = {"mic0": [(40, 80), (300, 340)], "mic1": [(120, 200)],
                  "mic2": [(220, 260), (420, 460)], "mic3": []}
        availability = tuple(
            tuple(c for c in channels if not any(s <= t < e for s, e in blocks[c]))
            for t in range(T))
        target = (1, 2, 3, 1, 1, 2)
        windows = tuple(Window(j, j * 70 + 5, j * 70 + 65) for j in range(len(target)))
        rec = build_recording("medium-long", voc, scores, availability=availability,
                              max_switches=4, target=target, windows=windows)
        analysis = analyze_routing(rec)
        self.assertEqual(analysis.frames, T)
        for t in range(T):
            self.assertAlmostEqual(sum(analysis.channel_posteriors[t]), 1.0, places=10)
        for c in range(C):
            for t in range(T):
                self.assertAlmostEqual(sum(analysis.gradient[c][t]), 0.0, places=9)
        # A dropout-frame slot of mic0 must be exactly inactive/zero.
        for t in range(40, 80):
            self.assertFalse(analysis.active_slots[t][0])
            self.assertEqual(analysis.gradient[0][t], (0.0,) * V)
        # Finite-difference spot check on a live slot of the batch loss.
        batch = evaluate_routing_batch((rec,))
        c, t, k, step = 3, 250, 2, 1e-3
        base = rec.bundles[c].scores[t][k]

        def loss_at(delta):
            rows = [list(row) for row in rec.bundles[c].scores]
            rows[t][k] = float(base) + delta
            new_bundle = replace(rec.bundles[c], scores=tuple(tuple(r) for r in rows))
            new_rec = replace(rec, bundles=tuple(
                new_bundle if i == c else b for i, b in enumerate(rec.bundles)))
            return evaluate_routing_batch((new_rec,)).loss

        fd = (loss_at(step) - loss_at(-step)) / (2 * step)
        self.assertLess(abs(fd - batch.items[0].gradient[c][t][k]), 2e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)

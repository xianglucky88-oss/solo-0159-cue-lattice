#!/usr/bin/env python3
"""Independent verification for cuelattice.routing (stdlib only).

Runs:
  * randomized DP-vs-brute-force-oracle comparisons (loss/posteriors/gradients);
  * C=1 equivalence with the legacy single-channel CTC analyser;
  * central finite differences of the equal-weight batch loss;
  * exact zero gradients on slots outside every compliant route;
  * the two failure modes and transactional batch rejection;
  * declaration/version arrival gate;
  * station repartition / arrival order / empty-station invariance;
  * a long multi-segment outage recording with invariant + FD spot checks;
  * the JSON CLI round trip.

Exit code is nonzero if any check fails.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cuelattice import Utterance, Vocabulary, Window, analyze, score  # noqa: E402
from cuelattice.errors import NoAlignment  # noqa: E402
from cuelattice.routing import (  # noqa: E402
    ChannelBundle, ChannelDeclaration, ChannelsNotReady, NoCompleteRoute,
    RecordingRequest, RouteRecording, RoutingBatchError, RoutingBatchIngest,
    RoutingRequest, StationReport, TranscriptNoSolution, analyze_routing,
    build_recording, evaluate_routing_batch, routing_oracle,
)
from cuelattice.routing.jsonio import run_payload  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(message)
        print(f"  FAIL: {message}")


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def make_vocab(rng: random.Random) -> Vocabulary:
    if rng.random() < 0.5:
        return Vocabulary(("blank", "a", "b", "c"), blank=0)
    return Vocabulary(("x", "blank", "y"), blank=1)


def nonblank(voc: Vocabulary) -> list[int]:
    return [k for k in range(voc.size) if k != voc.blank]


def random_case(rng: random.Random, *, long: bool = False):
    voc = make_vocab(rng)
    V = voc.size
    C = rng.randint(1, 3) if not long else rng.randint(4, 5)
    T = rng.randint(1, 7) if not long else 1400
    labels = nonblank(voc)
    n = rng.randint(0, 3) if not long else rng.randint(8, 14)
    target = tuple(rng.choice(labels) for _ in range(n))
    # Occasionally force adjacent equal labels (separator semantics).
    if n >= 2 and rng.random() < 0.4:
        target = target[:1] + (target[0],) + target[2:]

    scores = {}
    for c in range(C):
        rows = []
        for t in range(T):
            if rng.random() < 0.7:
                rows.append(tuple(float(rng.randint(-4, 4)) for _ in range(V)))
            else:
                rows.append(tuple(rng.choice((-8, -4, -1, 0, 1, 4, 8))
                                  + rng.uniform(-0.2, 0.2) for _ in range(V)))
        scores[f"ch{c}"] = rows

    # Per-frame availability with structured dropout blocks.
    availability: list[list[str]] = []
    dropout_blocks = {}
    if long:
        for c in range(C):
            blocks = []
            for _ in range(rng.randint(2, 4)):
                start = rng.randint(0, T - 200)
                stop = min(T, start + rng.randint(20, 260))
                blocks.append((start, stop))
            dropout_blocks[f"ch{c}"] = blocks
    else:
        for c in range(C):
            if rng.random() < 0.5:
                start = rng.randint(0, max(0, T - 1))
                stop = min(T, start + rng.randint(1, 3))
                dropout_blocks[f"ch{c}"] = [(start, stop)]
    for t in range(T):
        alive = []
        for c in range(C):
            cid = f"ch{c}"
            dropped = any(start <= t < stop for start, stop in dropout_blocks.get(cid, ()))
            if not dropped and rng.random() < 0.92:
                alive.append(cid)
        if not alive and (long or rng.random() < 0.7):
            # Keep at least one channel so the case stays routable.
            alive = [f"ch{rng.randrange(C)}"]
        availability.append(tuple(alive))

    K = rng.randint(0, 4) if not long else rng.randint(2, 8)
    windows = []
    for j, _label in enumerate(target):
        if rng.random() < (0.4 if not long else 0.6):
            wstart = rng.randint(0, max(0, T - 1))
            wstop = min(T, wstart + rng.randint(1, max(1, T - wstart)))
            windows.append(Window(j, wstart, wstop))
    windows = tuple(windows)

    stations = {f"ch{c}": rng.choice(["station-a", "station-b", "station-c"]) for c in range(C)}
    versions = {f"ch{c}": f"v{rng.randint(1, 3)}" for c in range(C)}
    rec = build_recording(
        f"case-{rng.randrange(10**9)}", voc, scores, availability=tuple(availability),
        max_switches=K, target=target, windows=windows, stations=stations,
        versions=versions,
    )
    return rec


def compare_with_oracle(rec: RouteRecording, tag: str) -> None:
    try:
        analysis = analyze_routing(rec)
    except (NoCompleteRoute, TranscriptNoSolution) as dp_err:
        # Oracle must agree on the failure class.
        try:
            routing_oracle(rec, max_routes=500_000)
        except (NoCompleteRoute, TranscriptNoSolution, NoAlignment) as or_err:
            check(type(dp_err).__name__ == type(or_err).__name__
                  or isinstance(or_err, type(dp_err)),
                  f"{tag}: failure class mismatch dp={type(dp_err).__name__} "
                  f"oracle={type(or_err).__name__}")
            return
        check(False, f"{tag}: DP failed with {type(dp_err).__name__} but oracle succeeded")
        return

    oracle = routing_oracle(rec, max_routes=500_000)
    check(close(analysis.loss, oracle.loss, 1e-9),
          f"{tag}: loss {analysis.loss} vs oracle {oracle.loss}")
    check(close(analysis.log_route_mass, oracle.log_route_mass, 1e-9),
          f"{tag}: Z {analysis.log_route_mass} vs {oracle.log_route_mass}")
    check(analysis.route_count == oracle.route_count,
          f"{tag}: route count {analysis.route_count} vs {oracle.route_count}")
    T, C = analysis.frames, len(analysis.channels)
    max_post = 0.0
    for t in range(T):
        row_sum = 0.0
        for c in range(C):
            d = abs(analysis.channel_posteriors[t][c] - oracle.channel_posteriors[t][c])
            max_post = max(max_post, d)
            row_sum += analysis.channel_posteriors[t][c]
        check(abs(row_sum - 1.0) < 1e-10, f"{tag}: posterior row {t} sums to {row_sum}")
    check(max_post < 1e-9, f"{tag}: posterior max diff {max_post}")
    max_grad = 0.0
    for c in range(C):
        for t in range(T):
            row_sum = 0.0
            for k in range(rec.vocabulary.size):
                d = abs(analysis.gradient[c][t][k] - oracle.gradient[c][t][k])
                max_grad = max(max_grad, d)
                row_sum += analysis.gradient[c][t][k]
            check(abs(row_sum) < 1e-9, f"{tag}: grad row sum c{c} t{t} = {row_sum}")
    check(max_grad < 1e-8, f"{tag}: gradient max diff {max_grad}")

    # Active slots must coincide with slots used by some CTC-feasible route
    # (structural reachability in the log domain, independent of underflow).
    feasible_slots = {(t, c) for route in oracle.route_channels for t, c in enumerate(route)}
    for t in range(T):
        for c in range(C):
            active = analysis.active_slots[t][c]
            structurally_active = (t, c) in feasible_slots
            check(active == structurally_active,
                  f"{tag}: active mismatch t{t} c{c} dp={active} oracle_struct={structurally_active}")
            if not active:
                check(all(v == 0.0 for v in analysis.gradient[c][t]),
                      f"{tag}: inactive slot gradient not exactly zero t{t} c{c}")


def finite_difference_batch(records, *, step: float = 1e-3, tol: float = 2e-7) -> None:
    result = evaluate_routing_batch(records, reduction="mean")
    B = len(records)
    rng = random.Random(1234)
    slots_checked = 0
    for i, rec in enumerate(records):
        item = result.items[i]
        C = len(rec.bundles)
        for _ in range(6):
            c = rng.randrange(C)
            t = rng.randrange(rec.frames)
            k = rng.randrange(rec.vocabulary.size)
            base = rec.bundles[c].scores[t][k]

            def perturbed(delta: float) -> tuple[RouteRecording, ...]:
                new_rows = [list(row) for row in rec.bundles[c].scores]
                new_rows[t][k] = float(base) + delta
                new_bundle = replace(rec.bundles[c], scores=tuple(tuple(r) for r in new_rows))
                new_bundles = list(rec.bundles)
                new_bundles[c] = new_bundle
                new_rec = replace(rec, bundles=tuple(new_bundles))
                batch = list(records)
                batch[i] = new_rec
                return tuple(batch)

            lp = evaluate_routing_batch(perturbed(step), reduction="mean").loss
            lm = evaluate_routing_batch(perturbed(-step), reduction="mean").loss
            fd = (lp - lm) / (2 * step)
            analytic = item.gradient[c][t][k]
            slots_checked += 1
            check(abs(fd - analytic) <= tol,
                  f"FD batch slot rec{i} c{c} t{t} k{k}: fd={fd:.10f} analytic={analytic:.10f} "
                  f"diff={abs(fd-analytic):.2e}")
            if not item.active_slots[t][c]:
                check(analytic == 0.0, f"FD: inactive analytic gradient nonzero rec{i} c{c} t{t}")
    print(f"  finite-difference slots checked: {slots_checked} (B={B})")


def check_c1_equivalence() -> None:
    voc = Vocabulary(("空白", "松", "岩"))
    scores = ((0, 2, -1), (2, 0, -1), (0, 2, -1), (1, 1, -1))
    target = (1, 1)
    windows = (Window(0, 0, 1), Window(1, 2, 4))
    rec = build_recording("c1", voc, {"only": scores}, max_switches=0,
                          target=target, windows=windows)
    routing = analyze_routing(rec)
    legacy = analyze(Utterance(
        "c1", voc, scores, target, windows))
    check(close(routing.loss, legacy.loss, 1e-12),
          f"C=1 loss {routing.loss} vs legacy {legacy.loss}")
    check(close(routing.log_route_mass, -legacy.loss, 1e-12), "C=1 Z equivalence")
    for t in range(4):
        for k in range(3):
            check(close(routing.gradient[0][t][k], legacy.gradient[t][k], 1e-12),
                  f"C=1 gradient t{t} k{k}")
    check(routing.route_count == 1 and routing.channel_posteriors ==
          tuple((1.0,) for _ in range(4)), "C=1 posterior is deterministically the only channel")


def check_failures_and_batch_transaction() -> None:
    voc = Vocabulary(("blank", "a"))
    # No complete route: frame 1 has no available channel.
    no_route = build_recording("no-route", voc,
                                {"c0": ((0, 0), (0, 0)), "c1": ((0, 0), (0, 0))},
                                availability=(("c0", "c1"), ()), max_switches=0, target=(1,))
    try:
        analyze_routing(no_route)
        check(False, "empty-frame case should raise NoCompleteRoute")
    except NoCompleteRoute:
        pass

    # No complete route under tight cap: forced two switches with K=1.
    tight = build_recording("tight", voc,
                             {"c0": ((0, 0),) * 3, "c1": ((0, 0),) * 3},
                             availability=(("c0",), ("c1",), ("c0",)),
                             max_switches=1, target=(1,))
    try:
        analyze_routing(tight)
        check(False, "tight cap case should raise NoCompleteRoute")
    except NoCompleteRoute:
        pass

    # Route exists but transcript unsolvable: repeated label without separator, T=2.
    no_sol = build_recording("no-sol", voc, {"c0": ((4, 0), (4, 0))},
                             max_switches=0, target=(1, 1))
    try:
        analyze_routing(no_sol)
        check(False, "repeated target without separator should raise TranscriptNoSolution")
    except TranscriptNoSolution:
        pass

    # Window conflict.
    conflict = build_recording("conflict", voc, {"c0": ((0, 4), (0, 4), (0, 4))},
                               max_switches=0, target=(1,),
                               windows=(Window(0, 2, 3),))
    # Label 1 strongly emitted at all frames; window [2,3) is frame 2 which is fine
    # structurally; use an impossible window for a 2-frame target? Instead target
    # length 2 repeated with window forcing both positions into frame 0.
    conflict2 = build_recording("conflict2", voc, {"c0": ((0, 4), (4, 0), (0, 4))},
                                max_switches=0, target=(1, 1),
                                windows=(Window(0, 0, 1), Window(1, 0, 1)))
    for rec, name in ((conflict, "window-ok?"), (conflict2, "window-conflict")):
        try:
            analyze_routing(rec)
            if name == "window-conflict":
                check(False, "conflicting windows should raise TranscriptNoSolution")
        except TranscriptNoSolution:
            if name == "window-ok?":
                check(False, "feasible window case unexpectedly failed")

    # Empty axis + empty target -> zero loss, empty answers.
    empty_ok = build_recording("empty", voc, {"c0": ()}, max_switches=0, target=())
    a = analyze_routing(empty_ok)
    check(a.loss == 0.0 and a.frames == 0 and not a.gradient[0]
          and a.route_count == 1, "empty axis + empty target yields zero loss")

    # Empty axis + nonempty target -> transcript failure (single empty route exists).
    empty_bad = build_recording("empty-bad", voc, {"c0": ()}, target=(1,))
    try:
        analyze_routing(empty_bad)
        check(False, "empty axis with target should raise TranscriptNoSolution")
    except TranscriptNoSolution:
        pass

    # Batch transaction: good + two failures -> RoutingBatchError with all reports.
    good = build_recording("good", voc, {"c0": ((0, 3), (3, 0), (0, 3))},
                           target=(1,), windows=(Window(0, 0, 1),))
    try:
        evaluate_routing_batch((good, no_route, no_sol))
        check(False, "batch with failures should raise RoutingBatchError")
    except RoutingBatchError as error:
        kinds = {f.kind for f in error.failures}
        check("no_complete_route" in kinds and "transcript_no_solution" in kinds,
              f"batch failure reports kinds {kinds}")
        check(len(error.failures) == 2, f"expected 2 failure reports, got {len(error.failures)}")


def check_ingest_and_invariance() -> None:
    voc = Vocabulary(("blank", "a", "b", "d"))
    T, C = 12, 4
    rng = random.Random(20261210)
    channels = [f"mic{i}" for i in range(C)]
    scores = {c: tuple(tuple(float(rng.randint(-3, 3)) for _ in range(4)) for _ in range(T))
              for c in channels}
    availability = []
    blocks = {"mic1": [(2, 5), (8, 10)], "mic2": [(6, 9)], "mic3": [(0, 2), (10, 12)]}
    for t in range(T):
        alive = [c for c in channels
                 if not any(s <= t < e for s, e in blocks.get(c, ()))]
        availability.append(tuple(alive))
    target = (1, 2, 1, 3)
    windows = (Window(0, 0, 2), Window(1, 3, 6), Window(2, 7, 9), Window(3, 10, 12))

    station_maps = [
        {c: c + "-endpoint" for c in channels},                 # each channel its own
        {c: "single-hub" for c in channels},                   # all on one station
        {"mic0": "A", "mic2": "A", "mic1": "B", "mic3": "B"},  # repartition
        {"mic0": "站甲", "mic1": "站乙", "mic2": "站甲", "mic3": "站乙"},
    ]
    base = build_recording("inv", voc, scores, availability=tuple(availability),
                           max_switches=3, target=target, windows=windows,
                           stations=station_maps[0], versions={c: "ver-1" for c in channels})
    ref = analyze_routing(base)
    ref_post = {c: ref.channel_routings[i].posterior for i, c in enumerate(channels)}
    ref_grad = {c: ref.channel_routings[i].gradient for i, c in enumerate(channels)}

    for variant, station_map in enumerate(station_maps):
        rec = build_recording("inv", voc, scores, availability=tuple(availability),
                              max_switches=3, target=target, windows=windows,
                              stations=station_map, versions={c: f"v{variant}" for c in channels})
        analysis = analyze_routing(rec)
        for i, c in enumerate(channels):
            dp = max(abs(analysis.channel_routings[i].posterior[t] - ref_post[c][t])
                     for t in range(T))
            dg = max(abs(analysis.channel_routings[i].gradient[t][k]
                         - ref_grad[c][t][k]) for t in range(T) for k in range(4))
            check(dp < 1e-12 and dg < 1e-12,
                  f"station repartition variant {variant} channel {c}: dp={dp} dg={dg}")

    # Arrival-order + empty-station invariance through the request/ingest path.
    declarations = tuple(
        ChannelDeclaration(id=c, station=station_maps[2][c], version="ver-1")
        for c in channels)
    req_rec = RecordingRequest(
        key="inv", vocabulary=voc, channels=declarations, max_switches=3,
        target=target, windows=windows, availability=tuple(availability))
    request = RoutingRequest((req_rec,))

    def make_reports(order):
        reports = []
        by_station = {}
        for c in channels:
            bundle = ChannelBundle(recording="inv", channel=c, station=station_maps[2][c],
                                   version="ver-1", scores=scores[c])
            by_station.setdefault(station_maps[2][c], []).append(bundle)
        for station, bundles in by_station.items():
            reports.append(StationReport(station=station, bundles=tuple(bundles)))
        rng2 = random.Random(777)
        shuffled = list(reports)
        rng2.shuffle(shuffled)
        # Also shuffle bundles inside reports.
        shuffled = [StationReport(r.station, tuple(sorted(r.bundles, key=lambda b: b.channel)))
                   for r in shuffled]
        if order == "empty":
            shuffled.append(StationReport(station="empty-station", bundles=()))
            shuffled.append(StationReport(station="also-empty", bundles=()))
        return tuple(shuffled)

    for order in ("normal", "shuffled", "empty"):
        ingest = RoutingBatchIngest(request)
        ingest.submit_many(make_reports(order))
        check(ingest.is_ready(), f"ingest {order} should be ready")
        result = ingest.evaluate(reduction="mean")
        canonical = result.canonical_gradients()["inv"]
        for c in channels:
            dg = max(abs(canonical[c][t][k] - ref_grad[c][t][k])
                     for t in range(T) for k in range(4))
            check(dg < 1e-12, f"arrival {order} canonical gradient {c} diff {dg}")
        item = result.items[0]
        for t in range(T):
            for i, c in enumerate(channels):
                check(abs(item.channel_posteriors[t][i] - ref_post[c][t]) < 1e-12,
                      f"arrival {order} posterior {c} t{t}")
        by_station = result.gradients_by_station()
        for c in channels:
            st = station_maps[2][c]
            got = by_station[st]["inv"][c]
            dg = max(abs(got[t][k] - ref_grad[c][t][k]) for t in range(T) for k in range(4))
            check(dg < 1e-12, f"station attribution {st}/{c} diff {dg}")
        check("empty-station" not in by_station and "also-empty" not in by_station,
              "empty stations must not produce attribution groups")

    # Missing arrival gate.
    incomplete = RoutingBatchIngest(request)
    reports = make_reports("normal")
    # Drop the report carrying mic3 (station B bundle order... just remove mic3 bundle).
    filtered = []
    for report in reports:
        kept = tuple(b for b in report.bundles if b.channel != "mic3")
        if kept or report.station not in ("A", "B"):
            filtered.append(StationReport(report.station, kept))
    incomplete.submit_many(filtered)
    check(not incomplete.is_ready(), "incomplete ingest must not be ready")
    missing = incomplete.missing_refs()
    check(any(ref.channel == "mic3" for ref in missing), f"missing refs {missing}")
    try:
        incomplete.evaluate()
        check(False, "incomplete ingest must raise ChannelsNotReady")
    except ChannelsNotReady as error:
        check(any(ref.channel == "mic3" for ref in error.missing), "ChannelsNotReady lists mic3")

    # Wrong version is also "not arrived", never dropout.
    wrong = RoutingBatchIngest(request)
    wrong_reports = []
    for report in make_reports("normal"):
        bundles = []
        for b in report.bundles:
            if b.channel == "mic0":
                b = replace(b, version="ver-999")
            bundles.append(b)
        wrong_reports.append(StationReport(report.station, tuple(bundles)))
    wrong.submit_many(wrong_reports)
    try:
        wrong.assemble()
        check(False, "wrong version must be reported as not ready")
    except ChannelsNotReady:
        pass


def make_long_case() -> RouteRecording:
    """Deterministic long recording with many outage/recovery segments."""
    rng = random.Random(20261210)
    voc = Vocabulary(("blank", "a", "b", "c"), blank=0)
    T, C, V = 1500, 5, 4
    channels = [f"mic{i}" for i in range(C)]
    scores = {
        c: tuple(tuple(float(rng.randint(-3, 3)) for _ in range(V)) for _ in range(T))
        for c in channels
    }
    blocks = {
        "mic0": [(120, 190), (1000, 1080)],
        "mic1": [(300, 420), (1200, 1260)],
        "mic2": [(50, 260), (880, 940)],
        "mic3": [(700, 780), (1300, 1400)],
        # mic4 is the always-on anchor guaranteeing route feasibility.
        "mic4": [],
    }
    availability = []
    for t in range(T):
        availability.append(tuple(c for c in channels
                                  if not any(s <= t < e for s, e in blocks[c])))
    target = (1, 2, 3, 1, 2, 3, 1, 1, 2, 3, 1, 2)  # includes an adjacent repeat
    windows = tuple(Window(j, j * 120 + 10, j * 120 + 110) for j in range(len(target)))
    return build_recording(
        "long-multi-segment", voc, scores, availability=tuple(availability),
        max_switches=6, target=target, windows=windows,
        stations={c: f"endpoint-{i % 3}" for i, c in enumerate(channels)},
        versions={c: "long-v1" for c in channels},
    )


def check_long_recording() -> None:
    rec = make_long_case()
    t0 = time.perf_counter()
    analysis = analyze_routing(rec)
    elapsed = time.perf_counter() - t0
    print(f"  long recording T={rec.frames} C={len(rec.bundles)} K={rec.max_switches} "
          f"n={len(rec.target)} elapsed={elapsed:.2f}s routes={analysis.route_count}")
    check(elapsed < 60.0, f"long DP too slow: {elapsed:.1f}s")
    T, C = analysis.frames, len(analysis.channels)
    for t in range(T):
        s = sum(analysis.channel_posteriors[t])
        check(abs(s - 1.0) < 1e-9, f"long posterior row {t} sum {s}")
    max_row_sum = 0.0
    for c in range(C):
        for t in range(T):
            max_row_sum = max(max_row_sum, abs(sum(analysis.gradient[c][t])))
    check(max_row_sum < 1e-8, f"long gradient row sums max {max_row_sum}")
    # Every channel must participate somewhere because the DP explores routes.
    for c in range(C):
        check(any(analysis.active_slots[t][c] for t in range(T)),
              f"long channel {c} has no active slot")

    # FD spot check on two slots of the batch loss.
    result = evaluate_routing_batch((rec,), reduction="mean")
    for c, t, k in ((0, 123, 0), (C - 1, 1000, rec.vocabulary.size - 1)):
        base = rec.bundles[c].scores[t][k]
        h = 1e-3

        def loss_at(delta, c=c, t=t, k=k, base=base):
            rows = [list(r) for r in rec.bundles[c].scores]
            rows[t][k] = float(base) + delta
            new_b = replace(rec.bundles[c], scores=tuple(tuple(r) for r in rows))
            new_rec = replace(rec, bundles=tuple(new_b if i == c else b
                                                  for i, b in enumerate(rec.bundles)))
            return evaluate_routing_batch((new_rec,), reduction="mean").loss

        fd = (loss_at(h) - loss_at(-h)) / (2 * h)
        analytic = result.items[0].gradient[c][t][k]
        diff = abs(fd - analytic)
        print(f"  long FD c{c} t{t} k{k}: fd={fd:.8f} analytic={analytic:.8f} diff={diff:.2e}")
        check(diff < 1e-6, f"long FD mismatch c{c} t{t} k{k} diff={diff}")


def check_cli() -> None:
    voc = Vocabulary(("blank", "a", "b"))
    payload = {
        "reduction": "mean",
        "recordings": [{
            "key": "cli-1",
            "vocabulary": {"names": ["blank", "a", "b"], "blank": 0},
            "channels": [
                {"id": "c0", "station": "s1", "version": "v1"},
                {"id": "c1", "station": "s2", "version": "v1"},
            ],
            "availability": [["c0", "c1"], ["c0"], ["c0", "c1"]],
            "max_switches": 1,
            "target": [1, 2],
            "windows": [[0, 0, 1], [1, 2, 3]],
        }],
        "reports": [
            {"station": "s1", "bundles": [
                {"recording": "cli-1", "channel": "c0", "version": "v1",
                 "scores": [[0, 3, 0], [0, 0, 3], [0, 3, 0]]}]},
            {"station": "s2", "bundles": [
                {"recording": "cli-1", "channel": "c1", "version": "v1",
                 "scores": [[3, 0, 0], [3, 0, 0], [3, 0, 0]]}]},
        ],
    }
    expected = run_payload(json.dumps(payload))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "req.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        proc = subprocess.run([sys.executable, "-B", "-m", "cuelattice.routing", path],
                             cwd=ROOT, capture_output=True, text=True, timeout=60)
        check(proc.returncode == 0, f"CLI success exit {proc.returncode}: {proc.stderr[-500:]}")
        if proc.returncode == 0:
            out = json.loads(proc.stdout)
            check(out["ok"] is True and close(out["loss"], expected.loss, 1e-12),
                  f"CLI loss {out.get('loss')} vs {expected.loss}")
            check(len(out["station_gradients"]) == 2, "CLI station groups count")
        # Failure payload -> exit 2 and ok=false without gradients.
        bad = {"recordings": [{"key": "bad", "vocabulary": ["blank", "a"],
                               "channels": [{"id": "c0", "station": "s", "version": "v"}],
                               "availability": [[], []], "max_switches": 0,
                               "target": [1],
                               "bundles": [{"channel": "c0", "station": "s", "version": "v",
                                            "scores": [[0, 1], [0, 1]]}]}]}
        bad_path = os.path.join(tmp, "bad.json")
        with open(bad_path, "w", encoding="utf-8") as fh:
            json.dump(bad, fh)
        proc2 = subprocess.run([sys.executable, "-B", "-m", "cuelattice.routing", bad_path],
                               cwd=ROOT, capture_output=True, text=True, timeout=60)
        check(proc2.returncode == 2, f"CLI failure exit {proc2.returncode}")
        if proc2.returncode == 2:
            out2 = json.loads(proc2.stdout)
            check(out2["ok"] is False and out2["error_type"] == "RoutingBatchError",
                  f"CLI failure report {out2.get('error_type')}")
            check("gradient" not in json.dumps(out2), "failure report must not contain gradients")


def main() -> int:
    print("== C=1 legacy equivalence ==")
    check_c1_equivalence()

    print("== randomized DP vs oracle ==")
    rng = random.Random(424242)
    for i in range(120):
        rec = random_case(rng)
        compare_with_oracle(rec, f"rand{i}:{rec.key}")
    print(f"  completed 120 randomized cases; total checks so far {CHECKS}")

    print("== finite differences ==")
    fd_records: list[RouteRecording] = []
    for i in range(12):
        candidate = random_case(random.Random(100 + i))
        try:
            analyze_routing(candidate)
        except (NoCompleteRoute, TranscriptNoSolution):
            continue
        fd_records.append(candidate)
        if len(fd_records) == 4:
            break
    check(len(fd_records) == 4, f"expected 4 solvable FD records, got {len(fd_records)}")
    finite_difference_batch(fd_records)

    print("== failures / batch transaction ==")
    check_failures_and_batch_transaction()

    print("== ingest gate and invariance ==")
    check_ingest_and_invariance()

    print("== long recording ==")
    check_long_recording()

    print("== JSON CLI ==")
    check_cli()

    print(f"\n{CHECKS} checks, {len(FAILURES)} failures")
    if FAILURES:
        for message in FAILURES[:50]:
            print(" -", message)
        return 1
    print("ALL ROUTING CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

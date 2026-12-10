"""Independent brute-force reference and invariance checks for recording joint loss.

Runs both under pytest (test_* functions) and directly:
    python3 -B tests/test_recording_joint.py

The reference enumerates raw frame category sequences per segment (an
independent code path from cuelattice.recording's product lattice), builds the
joint compatible tuples, and derives losses plus exact enumeration marginals
and gradients.  It then checks the public API under nested, flat-shuffled and
mapping layouts against 1e-8 (we aim much tighter) and checks finite
differences of the batch loss.
"""
from __future__ import annotations

import math
import os
import random
import sys
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cuelattice as cl  # noqa: E402
from cuelattice import (  # noqa: E402
    Budget, NoCommonExplanation, Recording, RecordingSegment, Vocabulary, Window,
    evaluate_recordings, evaluate_segments, analyze_recording,
)

TOL = 1e-9
REQ_TOL = 1e-8


# ---------------------------------------------------------------------------
# Independent reference (pure stdlib, written separately from the library DP)
# ---------------------------------------------------------------------------

def ref_lse(values):
    vals = list(values)
    if not vals:
        return float("-inf")
    peak = max(vals)
    if peak == float("-inf"):
        return float("-inf")
    return peak + math.log(math.fsum(math.exp(v - peak) for v in vals))


def ref_log_softmax(row):
    peak = max(row)
    shifted = [v - peak for v in row]
    norm = math.log(math.fsum(math.exp(v) for v in shifted))
    return [v - norm for v in shifted]


def ref_collapse(labels, blank):
    out = []
    prev = None
    for label in labels:
        if label != prev:
            if label != blank:
                out.append(label)
            prev = label
    return tuple(out)


def ref_window_fits(catseq, target, blank, windows):
    """windows: dict position -> (start, stop) in segment-local frames."""
    frame = 0
    position = 0
    run_start = 0
    prev = catseq[0] if catseq else None
    runs = []
    if catseq:
        start = 0
        for i in range(1, len(catseq) + 1):
            if i == len(catseq) or catseq[i] != prev:
                runs.append((prev, start, i))
                if i < len(catseq):
                    prev = catseq[i]
                    start = i
    for label, rs, re_ in runs:
        if label != blank:
            win = windows.get(position)
            if win is not None:
                ws, we = win
                if rs < ws or re_ > we:
                    return False
            position += 1
    return position == len(target)


def ref_segment_paths(spec, vocab_size, blank):
    scores = spec["scores"]
    n = len(scores)
    logrows = [ref_log_softmax(row) for row in scores]
    windows = {w[0]: (w[1], w[2]) for w in spec.get("windows", ())}
    paths = []
    for catseq in product(range(vocab_size), repeat=n):
        if ref_collapse(catseq, blank) != tuple(spec["target"]):
            continue
        if not ref_window_fits(catseq, spec["target"], blank, windows):
            continue
        weight = math.fsum(logrows[i][catseq[i]] for i in range(n))
        paths.append((catseq, weight))
    if not paths:
        raise AssertionError(f"reference found no legal path for segment {spec['id']}")
    z_log = ref_lse(w for _, w in paths)
    # q[s][i][c] unconstrained CTC category posterior
    q = [[0.0] * vocab_size for _ in range(n)]
    for i in range(n):
        for c in range(vocab_size):
            cell = ref_lse(w for seq, w in paths if seq[i] == c)
            q[i][c] = math.exp(cell - z_log) if cell != float("-inf") else 0.0
    p = [[math.exp(v) for v in row] for row in logrows]
    return paths, z_log, q, p


def reference_recording(rid, specs, vocab_size, blank=0):
    """Return dict with L_A, L_B and per-segment gA/gB (loss-level, unscaled)."""
    seg_data = [ref_segment_paths(s, vocab_size, blank) for s in specs]
    all_path_lists = [data[0] for data in seg_data]
    z_logs = [data[1] for data in seg_data]
    qs = [data[2] for data in seg_data]
    ps = [data[3] for data in seg_data]

    # cell log masses under compatible joint tuples
    cell_logs = [[[[] for _ in range(vocab_size)] for _ in range(len(s["scores"]))]
                 for s in specs]
    joint_weights = []
    compatible_count = 0
    capped = False
    LIMIT = 300000

    def walk(k, chosen, joint_w):
        nonlocal compatible_count, capped
        if capped:
            return
        if k == len(specs):
            compatible_count += 1
            if compatible_count > LIMIT:
                capped = True
                return
            joint_weights.append(joint_w)
            for si, (catseq, _w) in enumerate(chosen):
                for i, cat in enumerate(catseq):
                    cell_logs[si][i][cat].append(joint_w)
            return
        spec = specs[k]
        a, bnd = spec["start"], spec["stop"]
        for catseq, w in all_path_lists[k]:
            ok = True
            for tj, other in enumerate(chosen):
                ospec = specs[tj]
                oseq = chosen[tj][0]
                lo = max(a, ospec["start"])
                hi = min(bnd, ospec["stop"])
                for t in range(lo, hi):
                    if catseq[t - a] != oseq[t - ospec["start"]]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                walk(k + 1, chosen + [(catseq, w)], joint_w + w)

    walk(0, [], 0.0)
    if capped:
        raise RuntimeError("reference joint enumeration too large; shrink the case")
    if not joint_weights:
        return {"rid": rid, "impossible": True, "compatible": 0}
    w_log = ref_lse(joint_weights)
    m = []
    g_a = []
    g_b = []
    for si, spec in enumerate(specs):
        n = len(spec["scores"])
        m_s = [[0.0] * vocab_size for _ in range(n)]
        for i in range(n):
            for c in range(vocab_size):
                cell = ref_lse(cell_logs[si][i][c])
                m_s[i][c] = math.exp(cell - w_log) if cell != float("-inf") else 0.0
        m.append(m_s)
        g_a.append([[qs[si][i][c] - m_s[i][c] for c in range(vocab_size)] for i in range(n)])
        g_b.append([[ps[si][i][c] - m_s[i][c] for c in range(vocab_size)] for i in range(n)])
    sum_loss = math.fsum(-z for z in z_logs)
    loss_a = -w_log + math.fsum(z_logs)   # -log(W / prod Z)
    loss_b = -w_log
    return {"rid": rid, "impossible": False, "compatible": compatible_count,
            "loss_a": loss_a, "loss_b": loss_b, "g_a": g_a, "g_b": g_b,
            "q": qs, "m": m}


# ---------------------------------------------------------------------------
# Case construction
# ---------------------------------------------------------------------------

def make_segment(rng, sid, rid, vocab_names, blank, target, start, length,
                 score_scale=2.0, windows=()):
    width = len(vocab_names)
    scores = tuple(tuple(round(rng.uniform(-score_scale, score_scale), 6)
                         for _ in range(width)) for _ in range(length))
    return {
        "id": sid, "rid": rid, "scores": scores, "target": tuple(target),
        "start": start, "stop": start + length, "windows": tuple(windows),
    }


def build_recording_case(rng, rid, k, vocab_names, blank=0, force_triple=False):
    width = len(vocab_names)
    nonblank = [i for i in range(width) if i != blank]
    specs = []
    # Common overlap anchor.
    q = rng.randint(2, 6)
    w_overlap = rng.randint(1, 3)
    for j in range(k):
        target_len = rng.randint(1, 2)
        target = tuple(rng.choice(nonblank) for _ in range(target_len))
        min_frames = target_len + sum(1 for a, b in zip(target, target[1:]) if a == b)
        left = rng.randint(0, 3)
        right = rng.randint(0, 3)
        length = max(min_frames + rng.randint(0, 2), w_overlap + left + right)
        start = max(0, q - left)
        # Ensure the common anchor [q, q+w_overlap) lies inside [start, start+length).
        if start + length < q + w_overlap:
            length = q + w_overlap - start + rng.randint(0, 2)
        if force_triple and j > 0:
            start = q - rng.randint(0, 1)
            length = max(length, (q + w_overlap + rng.randint(0, 2)) - start)
        sid = f"{rid}-seg{j}"
        specs.append(make_segment(rng, sid, rid, vocab_names, blank, target, start, length))
    return specs


def to_dataclasses(specs, vocab):
    return tuple(RecordingSegment(
        s["id"], s["rid"], vocab, s["scores"], s["target"], s["start"], s["stop"],
        tuple(Window(p, a, b) for p, a, b in s["windows"]),
    ) for s in specs)


def max_abs(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_case_against_reference(specs_by_recording, vocab_names, blank=0, label=""):
    vocab = Vocabulary(tuple(vocab_names), blank=blank)
    refs = [reference_recording(rid, specs, len(vocab_names), blank)
            for rid, specs in specs_by_recording.items()]
    possible = [r for r in refs if not r["impossible"]]
    impossible_rids = {r["rid"] for r in refs if r["impossible"]}

    # ---- nested canonical layout ----
    recordings = [Recording(rid, to_dataclasses(specs, vocab))
                  for rid, specs in specs_by_recording.items()]
    if impossible_rids:
        for rid, rec in zip(specs_by_recording.keys(), recordings):
            if rid in impossible_rids:
                try:
                    analyze_recording(rec)
                except NoCommonExplanation as exc:
                    assert rid in str(exc), (label, rid, str(exc))
                    assert exc.recording_id == rid
                else:
                    raise AssertionError(f"{label}: expected NoCommonExplanation for {rid}")
        return impossible_rids
    analysis_map = {rec.recording_id: analyze_recording(rec) for rec in recordings}
    for ref in possible:
        ana = analysis_map[ref["rid"]]
        # Primary recording loss: joint annotation+overlap CTC NLL = -log W.
        assert abs(ana.loss - ref["loss_b"]) <= REQ_TOL, (label, ref["rid"], ana.loss, ref["loss_b"])
        # Secondary conditional agreement penalty: -log(W / prod Z).
        assert abs(ana.agreement_loss - ref["loss_a"]) <= REQ_TOL, (
            label, ref["rid"], ana.agreement_loss, ref["loss_a"])
        for si, spec in enumerate(specs_by_recording[ref["rid"]]):
            sid = spec["id"]
            gb = ana.gradients[sid]
            ga = ana.agreement_gradients[sid]
            assert max_abs(gb, ref["g_b"][si]) <= TOL, (label, sid, max_abs(gb, ref["g_b"][si]))
            assert max_abs(ga, ref["g_a"][si]) <= TOL, (label, sid, max_abs(ga, ref["g_a"][si]))
            # Both gradient forms are differences of normalized distributions.
            for row in gb:
                assert abs(math.fsum(row)) < 1e-12, (label, sid, math.fsum(row))
            for row in ga:
                assert abs(math.fsum(row)) < 1e-12, (label, sid, math.fsum(row))

    batch = evaluate_recordings(recordings, reduction="mean")
    r_count = len(recordings)
    ref_batch_loss = math.fsum(r["loss_b"] for r in possible) / r_count
    assert abs(batch.loss - ref_batch_loss) <= REQ_TOL, (label, batch.loss, ref_batch_loss)
    assert batch.scale == 1.0 / r_count
    for ref in possible:
        item = batch.recording(ref["rid"])
        assert abs(item.loss - ref["loss_b"]) <= REQ_TOL
        assert abs(item.agreement_loss - ref["loss_a"]) <= REQ_TOL
        for si, spec in enumerate(specs_by_recording[ref["rid"]]):
            sid = spec["id"]
            expected_batch_gb = [[v / r_count for v in row] for row in ref["g_b"][si]]
            assert max_abs(batch.gradient_for(sid), expected_batch_gb) <= TOL
            assert max_abs(item.recording_gradients[sid], ref["g_b"][si]) <= TOL
            expected_batch_ga = [[v / r_count for v in row] for row in ref["g_a"][si]]
            assert max_abs(batch.agreement_gradients[sid], expected_batch_ga) <= TOL
            assert max_abs(item.agreement_gradients[sid], expected_batch_ga) <= TOL
            assert max_abs(item.agreement_recording_gradients[sid], ref["g_a"][si]) <= TOL
            assert max_abs(batch.joint_gradients[sid], expected_batch_gb) <= TOL

    # ---- flat shuffled layout ("拆散或重排") ----
    all_segs = [s for specs in specs_by_recording.values() for s in specs]
    rng = random.Random(99173 + len(label))
    shuffled = list(all_segs)
    rng.shuffle(shuffled)
    flat = evaluate_segments(shuffled, reduction="mean", vocabulary=vocab)
    assert abs(flat.loss - batch.loss) <= 1e-12
    assert tuple(sorted(flat.recording_losses)) == tuple(sorted(batch.recording_losses))
    for rid in batch.recording_losses:
        assert abs(flat.recording(rid).loss - batch.recording(rid).loss) <= 1e-12, rid
        assert abs(flat.recording(rid).agreement_loss
                   - batch.recording(rid).agreement_loss) <= 1e-12, rid
    for sid in batch.gradients:
        assert max_abs(flat.gradient_for(sid), batch.gradient_for(sid)) <= 1e-12

    # ---- mapping layout with permuted dict / reversed segments ----
    mapping = {rid: list(reversed(specs)) for rid, specs in specs_by_recording.items()}
    mapped = evaluate_recordings(mapping, reduction="sum", vocabulary=vocab)
    sum_batch = evaluate_recordings(recordings, reduction="sum")
    assert abs(mapped.loss - sum_batch.loss) <= 1e-12
    for rid in sum_batch.recording_losses:
        assert abs(mapped.recording(rid).loss - sum_batch.recording(rid).loss) <= 1e-12, rid
    for sid in sum_batch.gradients:
        assert max_abs(mapped.gradient_for(sid), sum_batch.gradient_for(sid)) <= 1e-12

    # ---- plain dict segment list through evaluate_recordings auto-flat ----
    dict_flat = evaluate_recordings([dict(s) for s in shuffled], reduction="mean",
                                   vocabulary=vocab)
    assert abs(dict_flat.loss - batch.loss) <= 1e-12
    for rid in batch.recording_losses:
        assert abs(dict_flat.recording(rid).loss - batch.recording(rid).loss) <= 1e-12, rid
    for sid in batch.gradients:
        assert max_abs(dict_flat.gradient_for(sid), batch.gradient_for(sid)) <= 1e-12

    # ---- alias modules / top-level names ----
    from cuelattice import overlap as overlap_mod
    from cuelattice import recordings as recordings_mod
    from cuelattice import joint as joint_mod
    assert overlap_mod.evaluate_recordings is cl.evaluate_recordings
    assert recordings_mod.evaluate_segments is cl.evaluate_segments
    assert joint_mod.analyze_recording is cl.analyze_recording

    return batch


def finite_difference_check(label, specs_by_recording, vocab_names, blank=0):
    vocab = Vocabulary(tuple(vocab_names), blank=blank)
    recordings = [Recording(rid, to_dataclasses(specs, vocab))
                  for rid, specs in specs_by_recording.items()]
    result = evaluate_recordings(recordings, reduction="mean")
    r_count = len(recordings)
    h = 1e-6
    worst = 0.0
    for rid, specs in specs_by_recording.items():
        for si, spec in enumerate(specs):
            sid = spec["id"]
            grad = result.gradient_for(sid)
            base_scores = [list(row) for row in spec["scores"]]
            for i in range(len(base_scores)):
                for c in range(len(vocab_names)):
                    perturbed = [list(row) for row in base_scores]
                    perturbed[i][c] += h
                    plus_specs = {r: [dict(s) for s in ss] for r, ss in specs_by_recording.items()}
                    plus_specs[rid][si]["scores"] = tuple(tuple(row) for row in perturbed)
                    recs_plus = [Recording(r, to_dataclasses(ss, vocab)) for r, ss in plus_specs.items()]
                    loss_plus = evaluate_recordings(recs_plus, reduction="mean").loss
                    perturbed = [list(row) for row in base_scores]
                    perturbed[i][c] -= h
                    minus_specs = {r: [dict(s) for s in ss] for r, ss in specs_by_recording.items()}
                    minus_specs[rid][si]["scores"] = tuple(tuple(row) for row in perturbed)
                    recs_minus = [Recording(r, to_dataclasses(ss, vocab)) for r, ss in minus_specs.items()]
                    loss_minus = evaluate_recordings(recs_minus, reduction="mean").loss
                    fd = (loss_plus - loss_minus) / (2 * h)
                    worst = max(worst, abs(fd - grad[i][c]))
    assert worst < 2e-7, (label, "finite difference worst", worst)
    return worst


def test_random_small_cases():
    rng = random.Random(20261210)
    total = 0
    for case in range(60):
        width = rng.choice([2, 3, 3, 4])
        names = [f"c{i}" for i in range(width)]
        blank = 0 if case % 5 else rng.randrange(width)
        if blank != 0:
            names = [f"c{i}" for i in range(width)]
        r_count = rng.randint(1, 3)
        batch = {}
        for ri in range(r_count):
            rid = f"rec{case}-{ri}"
            k = rng.randint(2, 4) if case % 3 else rng.randint(3, 5)
            batch[rid] = build_recording_case(rng, rid, k, names, blank,
                                               force_triple=(k >= 3 and case % 2 == 0))
        check_case_against_reference(batch, names, blank=blank, label=f"random-{case}")
        total += 1
    print(f"[ok] {total} randomized differential cases")


def test_disjoint_segments_zero_loss():
    names = ("blank", "松", "岩")
    vocab = Vocabulary(names)
    specs = {
        "r-disjoint": [
            make_segment(random.Random(1), "a", "r-disjoint", names, 0, (1,), 0, 3),
            make_segment(random.Random(2), "b", "r-disjoint", names, 0, (2,), 5, 2),
            make_segment(random.Random(3), "c", "r-disjoint", names, 0, (1, 2), 8, 4),
        ]
    }
    batch = check_case_against_reference(specs, names, label="disjoint")
    item = batch.recording("r-disjoint")
    # Vacuous overlap: the conditional agreement penalty is exactly zero and
    # its gradient vanishes.
    assert abs(item.agreement_loss) < 1e-12, item.agreement_loss
    for sid, grad in batch.agreement_gradients.items():
        assert max(abs(v) for row in grad for v in row) < 1e-12, sid
    # The primary joint CTC loss factorizes into the ordinary per-segment losses.
    analysis = analyze_recording(
        Recording("r-disjoint", to_dataclasses(specs["r-disjoint"], vocab)))
    assert abs(batch.loss - math.fsum(analysis.segment_losses.values())) < 1e-12
    assert abs(item.loss - math.fsum(sg.segment_loss for sg in item.segments)) < 1e-12
    print("[ok] disjoint intervals: agreement loss/grad zero; primary loss decomposes")


def test_contradiction_names_recording():
    names = ("blank", "A", "B")
    vocab = Vocabulary(names)
    # s1: target (1,1), exactly 3 frames -> category sequence forced [A, blank, A].
    s1 = RecordingSegment("s1", "bad-rec", vocab,
                         ((0.0, 3.0, -3.0),) * 3, (1, 1), 0, 3)
    # s2: one frame target B placed at source frame 0 -> forces B on s1's A frame.
    s2 = RecordingSegment("s2", "bad-rec", vocab,
                          ((0.0, -3.0, 3.0),), (2,), 0, 1)
    good = RecordingSegment("good", "good-rec", vocab,
                            ((0.0, 1.0, -1.0), (1.0, 0.0, -1.0)), (1,), 10, 12)
    # The good recording alone is finite; the mixed batch must fail atomically
    # and name the bad recording.
    good_result = evaluate_recordings([Recording("good-rec", (good,))], reduction="mean")
    assert math.isfinite(good_result.loss)
    try:
        evaluate_recordings([Recording("good-rec", (good,)),
                             Recording("bad-rec", (s1, s2))], reduction="mean")
    except NoCommonExplanation as exc:
        assert exc.recording_id == "bad-rec"
        assert "bad-rec" in str(exc)
    else:
        raise AssertionError("expected NoCommonExplanation naming bad-rec")
    ana = analyze_recording(Recording("good-rec", (good,)))
    assert math.isfinite(ana.loss)
    print("[ok] contradiction raises NoCommonExplanation with recording id")


def test_three_way_contradiction():
    names = ("blank", "A", "B", "C")
    vocab = Vocabulary(names)
    segs = [
        RecordingSegment("x", "tri", vocab, ((0.0, 5.0, 0.0, 0.0),), (1,), 0, 1),
        RecordingSegment("y", "tri", vocab, ((0.0, 0.0, 5.0, 0.0),), (2,), 0, 1),
        RecordingSegment("z", "tri", vocab, ((0.0, 0.0, 0.0, 5.0),), (3,), 0, 1),
    ]
    try:
        analyze_recording(Recording("tri", tuple(segs)))
    except NoCommonExplanation as exc:
        assert exc.recording_id == "tri"
    else:
        raise AssertionError("three-way forced contradiction must be reported")
    print("[ok] three-way overlap contradiction names recording")


def test_windows_and_repeated_labels():
    names = ("静音", "松", "岩")
    vocab = Vocabulary(names)
    # w1: repeated target (松,松) with hard per-position windows forces its
    # frames 0..3 toward sequences such as [松, 空白, 空白, 松].
    # w2: single 松 target with window [1, 3); placed at source 2 so its local
    # frames 0,1 meet w1's local frames 2,3.  The shared pair
    # (空白, 松) == (w1 f2,f3) for w1 sequence [松,空白,空白,松] and
    # w2 sequence [空白,松,空白] gives a concrete common explanation.
    specs = {
        "win-rec": [
            {"id": "w1", "rid": "win-rec",
             "scores": ((0, 2, -1), (2, 0, -1), (0, 2, -1), (1, 1, -1)),
             "target": (1, 1), "start": 0, "stop": 4,
             "windows": ((0, 0, 1), (1, 2, 4))},
            {"id": "w2", "rid": "win-rec",
             "scores": ((0.5, -0.5, 1.0), (1.0, 0.2, -0.8), (-0.3, 0.9, 0.1)),
             "target": (1,), "start": 2, "stop": 5,
             "windows": ((0, 1, 3),)},
        ]
    }
    batch = check_case_against_reference(specs, names, label="windows-repeated")
    assert batch.recording("win-rec").loss > 0.0  # overlap constraint is active
    worst_fd = finite_difference_check("windows-repeated", specs, names)
    assert worst_fd < 2e-7
    print("[ok] windows + repeated labels match reference and finite differences")


def test_nonzero_blank_and_dict_api():
    names = ("x", "blank", "y")  # blank index 1
    vocab = Vocabulary(tuple(names), blank=1)
    specs = {"nb": [
        {"id": "n1", "rid": "nb",
         "scores": ((0.2, -1.0, 0.5), (0.1, 0.3, -0.2), (0.4, -0.5, 0.0)),
         "target": (0,), "start": 0, "stop": 3, "windows": ()},
        {"id": "n2", "rid": "nb",
         "scores": ((-0.3, 0.2, 0.8), (0.5, 0.1, -0.4), (-0.2, 0.6, 0.1)),
         "target": (0,), "start": 1, "stop": 4, "windows": ()},
    ]}
    check_case_against_reference(specs, names, blank=1, label="nonzero-blank")
    # mapping batch API: {recording_id: Recording}
    recs = {rid: Recording(rid, to_dataclasses(ss, vocab)) for rid, ss in specs.items()}
    res = evaluate_recordings(recs)
    assert res.class_count == 3
    # mapping batch API: {recording_id: [segment mappings]} with explicit vocab
    res2 = evaluate_recordings({rid: ss for rid, ss in specs.items()}, vocabulary=vocab)
    assert abs(res2.loss - res.loss) <= 1e-12
    print("[ok] nonzero blank index and mapping batch API")


def test_inputs_not_mutated_and_shapes():
    names = ("b", "a")
    vocab = Vocabulary(names)
    scores = ((0.1, -0.2), (0.3, 0.4), (-0.5, 0.6))
    s1 = RecordingSegment("keep1", "r", vocab, scores, (1,), 0, 3)
    s2 = RecordingSegment("keep2", "r", vocab, ((0.2, 0.2), (0.9, -0.1)), (1,), 1, 3)
    before = [list(row) for row in scores]
    res = evaluate_segments([s2, s1])
    after = s1.scores
    assert tuple(tuple(row) for row in before) == after
    g1 = res.gradient_for("keep1")
    assert len(g1) == 3 and all(len(row) == 2 for row in g1)
    g2 = res.gradient_for("keep2")
    assert len(g2) == 2
    # Accessors expose the attributed array; different segments own distinct arrays.
    assert g1 is res.recording("r").segment("keep1").gradient
    assert g1 is not g2
    assert all(isinstance(value, float) for row in g1 for value in row)
    print("[ok] scores untouched; gradient shapes and identities correct")


def test_reduction_sum_and_mean_scaling():
    names = ("b", "a")
    vocab = Vocabulary(names)
    rng = random.Random(11)
    specs = {}
    attempt = 0
    while len(specs) < 3:
        rid = f"r{attempt}"
        candidate = build_recording_case(rng, rid, 2, names)
        attempt += 1
        ref = reference_recording(rid, candidate, len(names), 0)
        if ref["impossible"]:
            continue
        specs[rid] = candidate
    records = [Recording(rid, to_dataclasses(ss, vocab)) for rid, ss in specs.items()]
    mean = evaluate_recordings(records, reduction="mean")
    total = evaluate_recordings(records, reduction="sum")
    assert abs(total.loss - 3 * mean.loss) < 1e-12
    assert mean.scale == 1.0 / 3 and total.scale == 1.0
    for sid in mean.gradients:
        scaled_mean = [[3.0 * value for value in row] for row in mean.gradient_for(sid)]
        assert max_abs(total.gradient_for(sid), scaled_mean) <= 1e-12
    print("[ok] mean/sum scaling follows recording count")


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"\nALL {len(tests)} CHECK GROUPS PASSED")


if __name__ == "__main__":
    main()

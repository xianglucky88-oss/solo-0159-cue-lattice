#!/usr/bin/env python3
"""Independent acceptance checks for cuelattice.duet.

Runs with the standard library only:  python3 -B scripts/verify_duet.py
Also collects under pytest if it is ever installed (functions named test_*).
"""
import os
import random
import sys
import time
from dataclasses import replace
from math import exp, fsum, isclose, log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cuelattice import (  # noqa: E402
    ClockSegment,
    InputError,
    Vocabulary,
    WorkerEnd,
    TimeWindow,
    evaluate_duet_batch,
    evaluate_duet_pair,
    joint_start_distribution,
    plan_duet_batch,
)
from cuelattice.duet.reference import brute_joint_cells, brute_time_distribution  # noqa: E402
from cuelattice.duet.clock import frame_allowed_by_time  # noqa: E402

CHECKS = []


def check(name):
    def decorator(fn):
        CHECKS.append((name, fn))
        return fn
    return decorator


def make_end(rec, version, voc, times, scores, target, *, windows=(), seg=None,
             length=None, role="", seed=0):
    if seg is None:
        seg = ClockSegment(times[0] if times else 0,
                           (times[-1] + 10_000_000) if times else 10_000_000)
    return WorkerEnd(rec, version, voc, tuple(tuple(r) for r in scores),
                     tuple(times), tuple(target), seg, tuple(windows),
                     length=length, role=role)


def random_scores(n, v, seed, lo=-3.0, hi=3.0):
    rng = random.Random(seed)
    return tuple(tuple(round(rng.uniform(lo, hi), 5) for _ in range(v)) for _ in range(n))


def frame_band_window(position, times, lo_frame, hi_frame_inclusive):
    return TimeWindow(position, times[lo_frame], times[hi_frame_inclusive + 1])


def assert_close_dict(got, ref, tol=1e-12):
    assert set(got) == set(ref), (set(got) ^ set(ref))
    for key in ref:
        assert isclose(got[key], ref[key], rel_tol=tol, abs_tol=tol), (
            key, got[key], ref[key], abs(got[key] - ref[key]))


@check("dp joint cells match brute force across grids/labels/order")
def _():
    voc = Vocabulary(("blank", "松", "岩", "竹"))
    width = 4
    configs = [
        # same grid, distinct adjacent labels, no windows
        dict(t_times=tuple(i * 10_000_000 for i in range(6)),
             s_times=tuple(i * 10_000_000 for i in range(6)),
             target=(1, 2), positions=(0, 1), windows=()),
        # repeated labels require a separator
        dict(t_times=tuple(i * 10_000_000 for i in range(7)),
             s_times=tuple(i * 10_000_000 for i in range(7)),
             target=(1, 1), positions=(0, 1),
             windows=(TimeWindow(0, 0, 20_000_000), TimeWindow(1, 30_000_000, 70_000_000))),
        # different frame rates, aligned ticks
        dict(t_times=tuple(i * 20_000_000 for i in range(4)),
             s_times=tuple(i * 10_000_000 for i in range(8)),
             target=(1, 2), positions=(0, 1), windows=()),
        # reversed requested axis order with a third target position
        dict(t_times=tuple(i * 10_000_000 for i in range(5)),
             s_times=tuple(i * 10_000_000 for i in range(5)),
             target=(1, 2, 3), positions=(2, 0),
             windows=(TimeWindow(0, 0, 30_000_000), TimeWindow(2, 20_000_000, 50_000_000))),
    ]
    for ci, cfg in enumerate(configs):
        seg = ClockSegment(min(cfg["t_times"][0], cfg["s_times"][0]),
                           max(cfg["t_times"][-1], cfg["s_times"][-1]) + 10_000_000)
        T = make_end("r", "v", voc, cfg["t_times"],
                      random_scores(len(cfg["t_times"]), width, 100 + ci),
                      cfg["target"], windows=cfg["windows"], seg=seg)
        S = make_end("r", "v", voc, cfg["s_times"],
                      random_scores(len(cfg["s_times"]), width, 200 + ci),
                      cfg["target"], windows=cfg["windows"], seg=seg)
        for end, pos in ((T, cfg["positions"]), (S, cfg["positions"])):
            dist = joint_start_distribution(end, *pos)
            cells, log_z = brute_joint_cells(end, pos)
            got = {c.time_key: c.probability for c in dist.cells}
            ref = brute_time_distribution(end, pos)
            assert_close_dict(got, ref, tol=1e-11)
            assert isclose(dist.probability_mass, 1.0, abs_tol=1e-12)
            # canonical cell probabilities vs brute
            canonical = {}
            first, second = pos
            p, q = sorted(pos)
            for c in dist.cells:
                # recover canonical frames from orientation
                if (first, second) == (p, q):
                    canonical[(c.frame_a, c.frame_b)] = c.probability
                else:
                    canonical[(c.frame_b, c.frame_a)] = c.probability
            for cell, mass in cells.items():
                assert isclose(canonical[cell], exp(mass - log_z), abs_tol=1e-12)


@check("integer ns boundary tie and common segment coverage")
def _():
    w = {0: TimeWindow(0, 20_000_000, 40_000_000)}
    assert frame_allowed_by_time(1, 20_000_000, w) is True   # exact lower boundary -> right
    assert frame_allowed_by_time(1, 19_999_999, w) is False
    assert frame_allowed_by_time(1, 40_000_000, w) is False   # half-open upper
    assert frame_allowed_by_time(0, 20_000_000, w) is True    # blank state always free
    times = (0, 10_000_000, 20_000_000)
    voc = Vocabulary(("b", "a"))
    ok = WorkerEnd("r", "v", voc, ((0, 0),) * 3, times, (1,),
                   ClockSegment(0, 30_000_000))
    assert ok.frames == 3
    for bad_seg in (ClockSegment(0, 20_000_000), ClockSegment(5_000_000, 40_000_000)):
        try:
            WorkerEnd("r", "v", voc, ((0, 0),) * 3, times, (1,), bad_seg)
        except InputError:
            pass
        else:
            raise AssertionError("segment coverage must reject out-of-range left times")
    try:
        WorkerEnd("r", "v", voc, ((0, 0),) * 3, times, (1,),
                  ClockSegment(0, 30_000_000), windows=(TimeWindow(0, 0.0, 10_000_000),))
    except InputError:
        pass
    else:
        raise AssertionError("non-integer window bounds must be rejected")
    try:
        WorkerEnd("r", "v", voc, ((0, 0),) * 3, times, (1,),
                  ClockSegment(0, 30_000_000),
                  windows=(TimeWindow(0, 0, 10_000_000), TimeWindow(0, 20_000_000, 30_000_000)))
    except InputError:
        pass
    else:
        raise AssertionError("duplicate position windows must be rejected")


@check("KL matches brute reference and analytic gradient matches finite differences")
def _():
    voc = Vocabulary(("blank", "松", "岩"))
    seg = ClockSegment(0, 80_000_000)
    t_times = tuple(i * 20_000_000 for i in range(4))   # teacher coarse
    s_times = tuple(i * 10_000_000 for i in range(8))   # student fine, ticks supersets
    T = make_end("r", "v", voc, t_times, random_scores(4, 3, 7), (1, 2), seg=seg, role="teacher")
    S = make_end("r", "v", voc, s_times, random_scores(8, 3, 8), (1, 2), seg=seg, role="student")
    res = evaluate_duet_pair(T, S, (0, 1))
    assert res.status == "ready", res.status
    rt = brute_time_distribution(T, (0, 1))
    rs = brute_time_distribution(S, (0, 1))
    ref_kl = fsum(pt * log(pt / rs[k]) for k, pt in rt.items() if rs[k] > 0)
    assert isclose(res.kl, ref_kl, rel_tol=1e-12, abs_tol=1e-10), (res.kl, ref_kl)

    def kl_of(scores):
        return evaluate_duet_pair(T, replace(S, scores=scores), (0, 1),
                                  compute_gradient=False).kl

    step = 1e-4
    max_err = 0.0
    for f in range(8):
        for v in range(3):
            row = S.scores[f]
            val = row[v]
            up = S.scores[:f] + (row[:v] + (val + step,) + row[v + 1:],) + S.scores[f + 1:]
            dn = S.scores[:f] + (row[:v] + (val - step,) + row[v + 1:],) + S.scores[f + 1:]
            fd = (kl_of(up) - kl_of(dn)) / (2 * step)
            err = abs(fd - res.gradient[f][v])
            max_err = max(max_err, err)
            assert isclose(fsum(res.gradient[f]), 0.0, abs_tol=1e-12)
    assert max_err < 1e-7, f"gradient FD mismatch {max_err}"
    # padded gradient restores original shape and is zero on padding rows
    Sp = make_end("r", "v", voc, s_times,
                  random_scores(8, 3, 9) + ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)),
                  (1, 2), seg=seg, length=8, role="student")
    rp = evaluate_duet_pair(T, Sp, (0, 1))
    assert rp.status == "ready"
    assert len(rp.padded_gradient) == 10
    assert rp.padded_gradient[8] == (0.0, 0.0, 0.0)
    assert rp.padded_gradient[9] == (0.0, 0.0, 0.0)


@check("batch pairing, equal recording weight, reorder and split invariance")
def _():
    voc = Vocabulary(("blank", "松", "岩", "竹"))
    positions = (0, 2)
    targets = (1, 2, 3)
    seg = ClockSegment(0, 140_000_000)
    recordings = []
    for rid, n_t, n_s, seed in (("r1", 6, 12, 11), ("r2", 5, 10, 22), ("r3", 7, 14, 33)):
        t_times = tuple(i * 20_000_000 for i in range(n_t))
        s_times = tuple(i * 10_000_000 for i in range(n_s))
        T = make_end(rid, "v7", voc, t_times, random_scores(n_t, 4, seed),
                     targets, seg=seg, role="teacher")
        S = make_end(rid, "v7", voc, s_times, random_scores(n_s, 4, seed + 1),
                     targets, seg=seg, role="student")
        recordings.append((T, S))

    teachers = [T for T, _ in recordings]
    students = [S for _, S in recordings]
    plan = plan_duet_batch(teachers, students, positions)
    assert plan.progress.complete and plan.progress.paired == 3
    assert [k.recording_id for k in plan.order] == ["r1", "r2", "r3"]

    result = evaluate_duet_batch(teachers, students, positions, reduction="mean")
    assert result.trainable and result.loss is not None and result.gradient is not None
    pair_kl = {T.key.recording_id: evaluate_duet_pair(T, S, positions).kl
               for T, S in recordings}
    assert isclose(result.loss, fsum(pair_kl.values()) / 3, abs_tol=1e-12)
    for item in result.items:
        assert isclose(item.loss, pair_kl[item.key.recording_id], abs_tol=1e-12)
        pair_grad = result.pair_for(item.key).gradient
        scaled_ref = tuple(tuple(g * (1.0 / 3.0) for g in row) for row in pair_grad)
        for got_row, ref_row in zip(item.gradient, scaled_ref, strict=True):
            for got, ref in zip(got_row, ref_row, strict=True):
                assert isclose(got, ref, rel_tol=1e-14, abs_tol=1e-14)
        assert len(item.padded_gradient) == len(result.pair_for(item.key).padded_gradient)

    # Independently shuffle both ends' orders.
    rng = random.Random(5)
    t_shuf = teachers[:]
    s_shuf = students[:]
    rng.shuffle(t_shuf)
    rng.shuffle(s_shuf)
    shuffled = evaluate_duet_batch(t_shuf, s_shuf, positions)
    assert isclose(shuffled.loss, result.loss, abs_tol=1e-12)
    for key, pr in result.by_key.items():
        other = shuffled.by_key[key]
        assert isclose(other.kl, pr.kl, abs_tol=1e-12)
        assert other.gradient == pr.gradient

    # Split into different-length batches; each split matches its own reference.
    for split in ((1, 2), (2, 1), (1, 1, 1)):
        index = 0
        split_losses = []
        for size in split:
            chunk_t = teachers[index:index + size]
            chunk_s = students[index:index + size]
            sub = evaluate_duet_batch(chunk_t, chunk_s, positions)
            assert sub.trainable
            kls = [pair_kl[T.recording_id] for T in chunk_t]
            assert isclose(sub.loss, fsum(kls) / size, abs_tol=1e-12)
            for item in sub.items:
                rid = item.key.recording_id
                full_pair_grad = result.pair_for(item.key).gradient
                scaled_ref = tuple(tuple(g * (1.0 / size) for g in row)
                                   for row in full_pair_grad)
                for got_row, ref_row in zip(item.gradient, scaled_ref, strict=True):
                    for got, ref in zip(got_row, ref_row, strict=True):
                        assert isclose(got, ref, rel_tol=1e-14, abs_tol=1e-14)
            split_losses.append(sub.loss * size)  # undo mean to recover mass
            index += size
        assert isclose(fsum(split_losses), fsum(pair_kl.values()), abs_tol=1e-10)

    # sum reduction scales gradients by 1
    summed = evaluate_duet_batch(teachers, students, positions, reduction="sum")
    assert isclose(summed.loss, fsum(pair_kl.values()), abs_tol=1e-12)
    assert summed.items[0].gradient == result.pair_for(summed.items[0].key).gradient


@check("missing pairs stay viewable and block publishing")
def _():
    voc = Vocabulary(("b", "a"))
    seg = ClockSegment(0, 60_000_000)
    times = (0, 10_000_000, 20_000_000)
    T1 = make_end("r1", "v", voc, times, random_scores(3, 2, 1), (1,), seg=seg)
    T2 = make_end("r2", "v", voc, times, random_scores(3, 2, 2), (1,), seg=seg)
    S1 = make_end("r1", "v", voc, times, random_scores(3, 2, 3), (1,), seg=seg)
    S3 = make_end("r3", "v", voc, times, random_scores(3, 2, 4), (1,), seg=seg)
    # two positions need target length >= 2; rebuild with a three-class vocab.
    voc2 = Vocabulary(("b", "a", "c"))
    T1 = make_end("r1", "v", voc2, times, random_scores(3, 3, 1), (1, 2), seg=seg)
    T2 = make_end("r2", "v", voc2, times, random_scores(3, 3, 2), (1, 2), seg=seg)
    S1 = make_end("r1", "v", voc2, times, random_scores(3, 3, 3), (1, 2), seg=seg)
    S3 = make_end("r3", "v", voc2, times, random_scores(3, 3, 4), (1, 2), seg=seg)
    plan = plan_duet_batch([T1, T2], [S1, S3], (0, 1))
    assert plan.progress.total == 3 and plan.progress.paired == 1
    assert [k.recording_id for k in plan.progress.missing_student] == ["r2"]
    assert [k.recording_id for k in plan.progress.missing_teacher] == ["r3"]
    result = evaluate_duet_batch([T1, T2], [S1, S3], (0, 1))
    assert not result.trainable and result.loss is None and result.gradient is None
    kinds = {type(b).__name__ for b in result.blockers}
    assert "MissingPairBlocker" in kinds
    # Builder exposes progress before evaluation.
    from cuelattice import DuetBatchBuilder
    builder = DuetBatchBuilder((0, 1))
    builder.add_teacher(T1)
    builder.add_student(S1)
    assert builder.progress.paired == 1 and builder.progress.complete
    builder.add_teacher(T2)
    builder.add_student(S3)
    assert not builder.progress.complete


@check("unaligned end is named and blocks the batch")
def _():
    voc = Vocabulary(("blank", "松"))
    seg = ClockSegment(0, 60_000_000)
    times = tuple(i * 10_000_000 for i in range(4))
    good_T = make_end("r", "v", voc, times, random_scores(4, 2, 1), (1, 1), seg=seg)
    # repeated labels need a blank separator; window excludes every target frame
    bad_window = (TimeWindow(0, 100_000_000, 200_000_000),
                 TimeWindow(1, 100_000_000, 200_000_000))
    bad_T = make_end("r", "v", voc, times, random_scores(4, 2, 2), (1, 1),
                     seg=seg, windows=bad_window)
    good_S = make_end("r", "v", voc, times, random_scores(4, 2, 3), (1, 1), seg=seg)
    res = evaluate_duet_pair(bad_T, good_S, (0, 1))
    assert res.status == "teacher_unaligned" and res.teacher_error
    batch = evaluate_duet_batch([bad_T], [good_S], (0, 1))
    assert not batch.trainable and batch.loss is None and batch.gradient is None
    blocker = batch.blockers[0]
    assert type(blocker).__name__ == "AlignmentBlocker" and blocker.end == "teacher"
    # symmetric student failure
    bad_S = make_end("r", "v", voc, times, random_scores(4, 2, 4), (1, 1),
                     seg=seg, windows=bad_window)
    batch2 = evaluate_duet_batch([good_T], [bad_S], (0, 1))
    assert type(batch2.blockers[0]).__name__ == "AlignmentBlocker"
    assert batch2.blockers[0].end == "student"


@check("teacher-only time cells are reported with recording and cells")
def _():
    voc = Vocabulary(("blank", "松", "岩"))
    seg = ClockSegment(0, 100_000_000)
    t_times = tuple(i * 10_000_000 for i in range(8))
    s_times = tuple(i * 20_000_000 for i in range(4))
    T = make_end("rcell", "v9", voc, t_times, random_scores(8, 3, 5), (1, 2), seg=seg)
    S = make_end("rcell", "v9", voc, s_times, random_scores(4, 3, 6), (1, 2), seg=seg)
    res = evaluate_duet_pair(T, S, (0, 1))
    assert res.status == "unsupported_cells" and res.unsupported
    for cell in res.unsupported:
        assert cell.recording_id == "rcell"
        assert cell.time_cell[0] in t_times and cell.time_cell[1] in t_times
        assert cell.teacher_log_probability < 0
    batch = evaluate_duet_batch([T], [S], (0, 1))
    assert not batch.trainable and batch.loss is None and batch.gradient is None
    support = [b for b in batch.blockers if type(b).__name__ == "SupportBlocker"][0]
    assert len(support.cells) == len(res.unsupported)
    assert batch.pairs[0].status == "unsupported_cells"


@check("long recording uses DP and stays fast with tight windows")
def _():
    voc = Vocabulary(("blank", "松", "岩", "竹", "梅", "兰", "菊"))
    n = 1500
    period = 10_000_000
    times = tuple(i * period for i in range(n))
    seg = ClockSegment(0, n * period)
    target = (1, 2, 3, 4, 5, 6)
    positions = (1, 4)
    windows = (frame_band_window(1, times, 300, 330),
               frame_band_window(4, times, 900, 940))
    T = make_end("long", "v", voc, times, random_scores(n, 7, 31), target,
                 seg=seg, windows=windows, role="teacher")
    S = make_end("long", "v", voc, times, random_scores(n, 7, 32), target,
                 seg=seg, windows=windows, role="student")
    start = time.perf_counter()
    res = evaluate_duet_pair(T, S, positions)
    elapsed = time.perf_counter() - start
    assert res.status == "ready", res.status
    assert res.kl >= 0 and isclose(fsum(fsum(r) for r in res.gradient), 0.0, abs_tol=1e-9)
    assert len(res.gradient) == n and len(res.gradient[0]) == 7
    print(f"    long pair elapsed={elapsed:.2f}s cells="
          f"{len(res.teacher.cells)}/{len(res.student.cells)} kl={res.kl:.4f}")
    assert elapsed < 60.0
    # FD spot check on two coordinates (each FD re-runs the long DP).
    step = 1e-4
    for f, v in ((310, 2), (920, 5)):
        row = S.scores[f]
        val = row[v]
        up = S.scores[:f] + (row[:v] + (val + step,) + row[v + 1:],) + S.scores[f + 1:]
        dn = S.scores[:f] + (row[:v] + (val - step,) + row[v + 1:],) + S.scores[f + 1:]
        kl_up = evaluate_duet_pair(T, replace(S, scores=up), positions,
                                    compute_gradient=False).kl
        kl_dn = evaluate_duet_pair(T, replace(S, scores=dn), positions,
                                   compute_gradient=False).kl
        fd = (kl_up - kl_dn) / (2 * step)
        err = abs(fd - res.gradient[f][v])
        assert err < 1e-6, (f, v, err, fd, res.gradient[f][v])


@check("moderate unwindowed grid stays quadratic-cell but path-list free")
def _():
    voc = Vocabulary(("blank", "松", "岩"))
    n = 250
    times = tuple(i * 10_000_000 for i in range(n))
    seg = ClockSegment(0, n * 10_000_000)
    T = make_end("med", "v", voc, times, random_scores(n, 3, 41), (1, 2), seg=seg)
    S = make_end("med", "v", voc, times, random_scores(n, 3, 42), (1, 2), seg=seg)
    start = time.perf_counter()
    d = joint_start_distribution(S, 0, 1)
    elapsed = time.perf_counter() - start
    assert isclose(d.probability_mass, 1.0, abs_tol=1e-10)
    assert len(d.cells) > 10_000
    print(f"    medium n={n} cells={len(d.cells)} elapsed={elapsed:.2f}s")
    assert elapsed < 30.0


def main():
    failures = 0
    for name, fn in CHECKS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

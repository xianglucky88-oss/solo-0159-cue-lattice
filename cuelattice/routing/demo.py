"""Bounded demonstration of multi-channel route-compliant training.

Runs the production DP on a small recording with distinct dropout segments and
cross-checks loss / channel posteriors / gradients against the explicit route
oracle plus a central finite difference of the batch loss.
"""
from __future__ import annotations

from math import isclose

from .. import Vocabulary, Window
from .batch import analyze_routing, evaluate_routing_batch
from .oracle import routing_oracle
from .recording import RouteRecording, build_recording


def _demo_recording() -> RouteRecording:
    vocabulary = Vocabulary(("空白", "松", "岩"))
    scores = {
        # mic-A tracks the target labels; it drops during frame 1 only.
        "mic-a": (
            (0.0, 4.0, -1.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 4.0),
            (0.0, 4.0, -1.0),
        ),
        # mic-B is strong on blank and covers the frame-1 outage.
        "mic-b": (
            (4.0, 0.0, -1.0),
            (4.0, 0.0, -1.0),
            (0.0, 4.0, -1.0),
            (4.0, 0.0, -1.0),
        ),
        # mic-C has a later outage (frames 2-3) and noisy scores.
        "mic-c": (
            (1.0, 1.0, 1.0),
            (0.0, 3.0, 0.0),
            (2.0, -2.0, 2.0),
            (2.0, -2.0, 2.0),
        ),
    }
    availability = (
        ("mic-a", "mic-b", "mic-c"),
        ("mic-b", "mic-c"),          # mic-a dropout segment
        ("mic-a", "mic-b"),           # mic-c dropout segment begins
        ("mic-a", "mic-b"),           # mic-c stays down
    )
    return build_recording(
        "多路录音示例", vocabulary, scores,
        availability=availability, max_switches=2,
        target=(1, 2), windows=(Window(0, 0, 2), Window(1, 2, 4)),
        stations={"mic-a": "端点-甲", "mic-b": "端点-乙", "mic-c": "端点-甲"},
        versions={"mic-a": "v1", "mic-b": "v1", "mic-c": "v2"},
    )


def routing_demo() -> dict:
    recording = _demo_recording()
    analysis = analyze_routing(recording)
    oracle = routing_oracle(recording)

    assert isclose(analysis.loss, oracle.loss, abs_tol=1e-12)
    assert analysis.route_count == oracle.route_count
    post_error = max(
        abs(analysis.channel_posteriors[t][c] - oracle.channel_posteriors[t][c])
        for t in range(recording.frames) for c in range(len(recording.channel_ids))
    )
    grad_error = max(
        abs(analysis.gradient[c][t][k] - oracle.gradient[c][t][k])
        for c in range(len(recording.channel_ids))
        for t in range(recording.frames)
        for k in range(recording.vocabulary.size)
    )
    assert post_error < 1e-12 and grad_error < 1e-10

    batch = evaluate_routing_batch((recording,), reduction="mean")
    item = batch.items[0]
    # Central difference on a live slot and an exact-zero dropout slot.
    def batch_loss_at(channel: str, frame: int, klass: int, delta: float) -> float:
        c = recording.channel_ids.index(channel)
        rows = [list(row) for row in recording.bundles[c].scores]
        rows[frame][klass] = float(rows[frame][klass]) + delta
        from dataclasses import replace
        new_bundle = replace(recording.bundles[c], scores=tuple(tuple(r) for r in rows))
        new_recording = replace(
            recording,
            bundles=tuple(new_bundle if i == c else bundle
                          for i, bundle in enumerate(recording.bundles)),
        )
        return evaluate_routing_batch((new_recording,)).loss

    step = 1e-3
    fd_live = ((batch_loss_at("mic-a", 0, 1, step) - batch_loss_at("mic-a", 0, 1, -step))
               / (2 * step))
    analytic_live = item.gradient[0][0][1]
    fd_zero = ((batch_loss_at("mic-a", 1, 1, step) - batch_loss_at("mic-a", 1, 1, -step))
              / (2 * step))
    assert abs(fd_live - analytic_live) < 1e-6, (fd_live, analytic_live)
    assert item.gradient[0][1] == (0.0, 0.0, 0.0) and fd_zero == 0.0

    attribution = {station.station: [
        {"recording": slot.recording, "channel": slot.channel, "version": slot.version,
         "gradient": [list(row) for row in slot.gradient]}
        for slot in station.slots]
        for station in batch.station_gradients
    }
    return {
        "录音": recording.key,
        "通道": list(recording.channel_ids),
        "换路上限": recording.max_switches,
        "合规选路数": analysis.route_count,
        "负对数合规概率": analysis.loss,
        "对数合规概率": analysis.log_compliance_probability,
        "逐帧通道后验": [list(row) for row in analysis.channel_posteriors],
        "后验最大对照差": post_error,
        "梯度最大对照差": grad_error,
        "有限差分梯度": fd_live,
        "解析梯度": analytic_live,
        "掉线槽梯度精确为零": True,
        "端点归属": {name: [slot["channel"] for slot in slots]
                    for name, slots in attribution.items()},
    }

"""Deterministic bounded demonstration for speaker-excluded prior correction."""

from math import fsum

from .speaker_prior import (
    SpeakerRecording,
    evaluate_speaker_prior_batch,
)
from .vocabulary import Vocabulary
from .windows import Window


def _scores(seed: int, frames: int, classes: int = 4) -> tuple[tuple[float, ...], ...]:
    state = seed
    rows = []
    for _ in range(frames):
        row = []
        for _ in range(classes):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            row.append((state / 0x7FFFFFFF - 0.5) * 1.6)
        rows.append(tuple(row))
    return tuple(rows)


def _make_records(*, padded: bool = False) -> tuple[SpeakerRecording, ...]:
    vocabulary = Vocabulary(("blank", "松", "岩", "语"))
    specs = (
        ("a1", "说话人甲", "站A", (1, 2), (Window(0, 0, 2),), _scores(101, 3), 1),
        ("a2", "说话人甲", "站B", (3,), (), _scores(202, 2), 0),
        ("b1", "说话人乙", "站A", (1, 3), (Window(1, 2, 4),), _scores(303, 4), 2),
        ("b2", "说话人乙", "站C", (2,), (), _scores(404, 1), 0),
        ("c1", "说话人丙", "站B", (2, 3), (), _scores(505, 2), 1),
    )
    records = []
    for recording_id, speaker, station, target, windows, scores, padding in specs:
        rows = list(scores)
        valid_frames = len(rows)
        if padded:
            rows.extend(
                tuple(1000.0 + c for c in range(vocabulary.size))
                for _ in range(padding)
            )
            station = {"a1": "北站", "a2": "南站", "b1": "西站",
                       "b2": "西站", "c1": "东站"}[recording_id]
        records.append(SpeakerRecording(
            recording_id=recording_id,
            speaker_id=speaker,
            station_id=station,
            vocabulary=vocabulary,
            scores=tuple(rows),
            target=target,
            windows=windows,
            score_version="v1",
            valid_frames=valid_frames,
        ))
    if padded:
        records = tuple(reversed(records))
    return records


def _max_gradient_difference(left, right) -> float:
    worst = 0.0
    right_items = {item.recording_id: item for item in right.items}
    for left_item in left.items:
        right_item = right_items[left_item.recording_id]
        for left_row, right_row in zip(left_item.batch_gradient, right_item.batch_gradient, strict=True):
            for a, b in zip(left_row, right_row, strict=True):
                worst = max(worst, abs(a - b))
    return worst


def run_demo() -> dict[str, object]:
    canonical = evaluate_speaker_prior_batch(_make_records(padded=False))
    regrouped = evaluate_speaker_prior_batch(_make_records(padded=True))

    invariance_gradient = _max_gradient_difference(canonical, regrouped)
    invariance_loss = max(
        abs(canonical.item(rid).loss - regrouped.item(rid).loss)
        for rid in canonical.recording_losses
    )
    row_sum_error = max(
        abs(fsum(row))
        for item in canonical.items
        for row in item.batch_gradient
    )

    # A small central-difference check of the fully coupled submitted gradient.
    records = list(_make_records(padded=False))
    item = canonical.item("b1")
    frame, label = 1, 2
    epsilon = 1e-6

    def perturbed(delta: float):
        changed = []
        for recording in records:
            rows = [list(row) for row in recording.scores]
            if recording.recording_id == "b1":
                rows[frame][label] += delta
            changed.append(SpeakerRecording(
                recording.recording_id, recording.speaker_id, recording.station_id,
                recording.vocabulary, tuple(tuple(row) for row in rows),
                recording.target, recording.windows, recording.score_version,
                recording.effective_frames,
            ))
        return evaluate_speaker_prior_batch(changed).batch_loss

    finite_difference = (perturbed(epsilon) - perturbed(-epsilon)) / (2 * epsilon)
    finite_difference_error = abs(finite_difference - item.batch_gradient[frame][label])

    return {
        "逻辑批损失": canonical.batch_loss,
        "逐录音损失": canonical.recording_losses,
        "参照有效帧数": dict(canonical.reference_counts),
        "参照先验": {speaker: list(prior) for speaker, prior in canonical.reference_priors.items()},
        "布局重排最大损失差": invariance_loss,
        "布局重排最大梯度差": invariance_gradient,
        "梯度行和最大误差": row_sum_error,
        "有限差分最大误差": finite_difference_error,
        "填充帧检查": all(
            value == 0.0
            for item in regrouped.items
            for row in item.padded_batch_gradient[item.valid_frames:]
            for value in row
        ),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_demo(), ensure_ascii=False, allow_nan=False, indent=2))

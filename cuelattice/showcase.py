"""Run bounded demonstrations through the same public APIs used by callers."""
import argparse
import json
from dataclasses import asdict, replace
from math import fsum, isclose, isfinite, log

from . import (
    Budget, BudgetExceeded, InputError, NoAlignment, NoCommonExplanation, PaddedSample,
    Recording, RecordingSegment, Utterance, Vocabulary, Window, align, analyze,
    analyze_recording, collapse, compare_windows, enumerate_paths, evaluate_batch,
    evaluate_padded, evaluate_recordings, evaluate_segments, finite_difference,
    occurrence_evidence, plan_batch, score,
)

from .packed import analyze_packed, plan_packed_batch, run_packed_batch
from .timing import timing_distribution

VOCAB = Vocabulary(("静音", "松", "岩"))
SAMPLE = Utterance("松松", VOCAB, ((0, 2, -1), (2, 0, -1), (0, 2, -1), (1, 1, -1)),
                   (1, 1), (Window(0, 0, 1), Window(1, 2, 4)))
SHORT = Utterance("岩", VOCAB, ((0, 0, 2),), (2,))


def expected_exception(kind, operation):
    try:
        operation()
    except kind as error:
        return str(error)
    raise AssertionError(f"expected {kind.__name__}")


def likelihood():
    actual = score(SAMPLE)
    oracle = enumerate_paths(SAMPLE)
    assert isclose(actual, -oracle.log_probability, abs_tol=1e-13)
    assert isclose(log(3), score(replace(SHORT, scores=((0, 0, 0),))), abs_tol=1e-13)
    return {"损失": actual, "合法路径数": oracle.path_count}


def best_alignment():
    result = align(SAMPLE)
    assert collapse(result.frame_labels, VOCAB.blank) == SAMPLE.target
    assert tuple(span.position for span in result.segments) == (0, 1)
    assert result.segments[0].stop < result.segments[1].start
    assert isclose(result.log_probability, enumerate_paths(SAMPLE).best_log_probability)
    return asdict(result)


def window_comparison():
    valid = compare_windows(SAMPLE)
    conflicting = compare_windows(replace(SAMPLE, windows=(Window(0, 1, 2), Window(1, 2, 3))))
    assert 0 < valid.retained_fraction < 1
    assert conflicting.retained_fraction == 0 and conflicting.restricted_loss is None
    return {"有效": asdict(valid), "冲突": asdict(conflicting)}


def occurrence_audit():
    result = occurrence_evidence(SAMPLE)
    assert result[0].centroid == 0 and 2 <= result[1].centroid < 4
    assert result[0].label == result[1].label and result[0].position != result[1].position
    return [asdict(item) for item in result]


def posterior_gradient():
    result = analyze(SAMPLE)
    for distribution, derivative in zip(result.state_marginals, result.gradient, strict=True):
        assert isclose(fsum(distribution), 1.0, abs_tol=1e-13)
        assert isclose(fsum(derivative), 0.0, abs_tol=1e-13)
    residuals = [abs(value - finite_difference(SAMPLE, frame, label))
                 for frame, row in enumerate(result.gradient) for label, value in enumerate(row)]
    assert max(residuals) < 1e-8
    return {"最大梯度差": max(residuals), "第一帧状态后验": result.state_marginals[0]}


def empty_target():
    empty = Utterance("无帧", VOCAB, (), ())
    blanks = Utterance("全空白", VOCAB, ((0, 0, 0),) * 3, ())
    assert score(empty) == 0 and not analyze(empty).gradient and not align(empty).segments
    assert isclose(score(blanks), 3 * log(3)) and align(blanks).frame_labels == (0, 0, 0)
    return {"无帧损失": score(empty), "全空白损失": score(blanks)}


def padded_batch():
    invalid_padding = ((float("nan"),),)
    padded = (PaddedSample(SAMPLE.key, SAMPLE.scores + invalid_padding, 4, SAMPLE.target, SAMPLE.windows),
              PaddedSample(SHORT.key, SHORT.scores + invalid_padding, 1, SHORT.target))
    plan = plan_batch((SAMPLE, SHORT))
    result = evaluate_padded(padded, VOCAB)
    assert plan.groups == ((1,), (0,)) and tuple(item.key for item in result.items) == plan.keys
    assert result == evaluate_batch((SAMPLE, SHORT))
    gradients = result.padded_gradients((5, 2))
    assert gradients[0][-1] == gradients[1][-1] == (0.0, 0.0, 0.0)
    return {"计算组": plan.groups, "发布顺序": plan.keys, "损失": result.loss}


def batch_reduction():
    mean = evaluate_batch((SAMPLE, SHORT))
    total = evaluate_batch((SAMPLE, SHORT), reduction="sum")
    assert total.loss == 2 * mean.loss
    for a, b in zip(total.items, mean.items, strict=True):
        assert a.loss == b.loss
        assert a.gradient == tuple(tuple(2 * value for value in row) for row in b.gradient)
    error = expected_exception(InputError, lambda: evaluate_batch((SAMPLE, SAMPLE)))
    return {"平均损失": mean.loss, "总损失": total.loss, "重复标识拒绝": error}


def limits():
    cost = plan_batch((SAMPLE, SHORT)).cells
    assert plan_batch((SAMPLE, SHORT), budget=Budget(batch_cells=cost)).cells == cost
    batch = expected_exception(BudgetExceeded, lambda: evaluate_batch((SAMPLE, SHORT), budget=Budget(batch_cells=cost - 1)))
    dense = expected_exception(BudgetExceeded, lambda: score(SAMPLE, budget=Budget(sample_cells=31)))
    oracle = expected_exception(BudgetExceeded, lambda: enumerate_paths(SAMPLE, budget=Budget(oracle_paths=80)))
    scatter = expected_exception(BudgetExceeded, lambda: evaluate_batch((SHORT,)).padded_gradients((1000,), budget=Budget(batch_cells=100)))
    return {"精准预算": cost, "批次拒绝": batch, "样本拒绝": dense, "穷举拒绝": oracle, "填充拒绝": scatter}


def unreachable():
    insufficient = replace(SAMPLE, scores=SAMPLE.scores[:2], windows=())
    message = expected_exception(NoAlignment, lambda: evaluate_batch((SHORT, insufficient)))
    invalid = replace(SHORT, scores=((float("nan"), 0, 1),))
    bad_score = expected_exception(InputError, lambda: score(invalid))
    assert message.startswith(SAMPLE.key + ":")
    return {"路径拒绝": message, "非法分数": bad_score}


def tiny_probability():
    sample = replace(SAMPLE, scores=((0, 0, 0), (-1000, 1000, 0), (0, 0, 0)),
                     windows=(Window(0, 0, 1), Window(1, 2, 3)))
    result = analyze(sample)
    assert isfinite(result.loss) and result.loss > 2000
    assert isclose(result.loss, -enumerate_paths(sample).log_probability)
    assert result.gradient[1][0] == -1
    return {"有限损失": result.loss, "低概率空白梯度": result.gradient[1][0]}


def packed_training():
    target = (1, 2) * 20
    sample = Utterance("锚定训练样本", VOCAB, ((0, 0, 0),) * 40, target,
                       tuple(Window(i, i, i + 1) for i in range(len(target))))
    plan = plan_packed_batch((sample, SHORT), budget=Budget(sample_cells=160, batch_cells=164))
    actual = run_packed_batch(plan)
    assert plan.order == (1, 0) and plan.sample_costs == ((sample.key, 160), (SHORT.key, 4))
    assert actual == evaluate_batch((sample, SHORT))
    rejected = expected_exception(BudgetExceeded, lambda: plan_packed_batch(
        (sample, SHORT), budget=Budget(sample_cells=160, batch_cells=163)))
    dense_rejected = expected_exception(BudgetExceeded, lambda: analyze(sample, budget=Budget(sample_cells=160)))
    return {"稀疏预算": plan.work_cells, "执行顺序": plan.order, "损失": actual.loss,
            "超批预算": rejected, "稠密预算不足": dense_rejected}


def packed_reachability():
    packed = analyze_packed(SAMPLE)
    dense = analyze(SAMPLE)
    for sparse, marginals, gradient in zip(packed.rows, dense.state_marginals, dense.gradient, strict=True):
        assert sparse.states == tuple(state for state, value in enumerate(marginals) if value)
        assert all(isclose(value, marginals[state], abs_tol=1e-14)
                   for state, value in zip(sparse.states, sparse.probabilities, strict=True))
        assert all(isclose(left, right, abs_tol=1e-14)
                   for left, right in zip(sparse.gradient, gradient, strict=True))
    assert analyze_packed(SAMPLE, probe_limit=packed.probes) == packed
    limited = expected_exception(BudgetExceeded, lambda: analyze_packed(SAMPLE, probe_limit=packed.probes - 1))
    conflict = replace(SAMPLE, windows=(Window(0, 1, 2), Window(1, 2, 3)))
    impossible = expected_exception(NoAlignment, lambda: analyze_packed(conflict))
    return {"活跃状态": tuple(row.states for row in packed.rows), "检查量": packed.probes,
            "规划预算不足": limited, "结构无解": impossible}


def joint_timing():
    distribution = timing_distribution(SAMPLE, 1)
    marginal = analyze(SAMPLE).state_marginals
    expected = fsum(row[3] for row in marginal)
    measured = fsum((span.stop - span.start) * span.probability for span in distribution.intervals)
    assert isclose(measured, expected, abs_tol=1e-14)
    assert isclose(distribution.probability(), 1.0, abs_tol=1e-14)
    assert distribution.probability(start=range(3, 4), duration=range(2, 3)) == 0.0
    assert distribution.probability(start=range(3, 4)) > 0 and distribution.probability(duration=range(2, 3)) > 0
    capped = expected_exception(BudgetExceeded, lambda: timing_distribution(SAMPLE, 1, interval_limit=2))
    extreme = replace(SHORT, scores=((-1000, 0, 1000),) * 2)
    tiny = timing_distribution(extreme, 0).log_probability(start=range(1, 2))
    assert isfinite(tiny) and tiny < -1000.0
    assert timing_distribution(extreme, 0).log_probability(start=range(2, 3)) == float("-inf")
    return {"目标位置": distribution.position, "时段": [asdict(span) for span in distribution.intervals],
            "期望驻留": measured, "极小路径的对数概率": tiny, "区间容量拒绝": capped}


def recording_overlap():
    """Recording-identity joint loss for overlapping segments with shared categories."""
    vocab = Vocabulary(("空白", "松", "岩"))
    clip_a = RecordingSegment(
        "clip-a", "车站-01", vocab,
        ((0.0, 2.0, -1.0), (1.0, 0.5, -2.0)), (1,), 0, 2,
    )
    clip_b = RecordingSegment(
        "clip-b", "车站-01", vocab,
        ((-1.0, 0.0, 2.0), (0.5, -1.0, 1.0)), (2,), 1, 3,
    )
    clip_c = RecordingSegment(
        "clip-c", "车站-01", vocab,
        ((0.0, 1.5, -0.5), (0.2, 0.0, 1.8), (-0.8, 1.2, 0.4)),
        (1, 2), 0, 3,
    )
    recording = Recording("车站-01", (clip_a, clip_b, clip_c))
    result = evaluate_recordings([recording], reduction="mean")
    analysis = analyze_recording(recording)
    assert result.recording_losses == {"车站-01": analysis.loss}
    assert analysis.loss > 0
    assert analysis.agreement_loss > 0
    assert analysis.loss > analysis.agreement_loss  # primary adds per-segment CTC losses

    # 拆散并任意重排：平坦片段列表必须给出相同的录音损失、批损失和身份梯度。
    scattered = evaluate_segments((clip_c, clip_a, clip_b), reduction="mean")
    assert isclose(scattered.loss, result.loss, abs_tol=1e-12)
    rearrangement_error = max(
        abs(x - y)
        for sid in result.gradients
        for row_a, row_b in zip(result.gradient_for(sid), scattered.gradient_for(sid), strict=True)
        for x, y in zip(row_a, row_b, strict=True)
    )
    assert rearrangement_error < 1e-12

    # 无共同源帧的片段之间没有重叠约束：条件一致惩罚及其梯度为零；
    # 主录音损失退化为各片段独立 CTC 损失之和。
    quiet_a = RecordingSegment("quiet-a", "安静路段", vocab, ((0.0, 0.0, 0.0),) * 2, (1,), 0, 2)
    quiet_b = RecordingSegment("quiet-b", "安静路段", vocab, ((0.0, 0.0, 0.0),), (2,), 5, 6)
    quiet = evaluate_recordings([Recording("安静路段", (quiet_a, quiet_b))])
    quiet_item = quiet.recording("安静路段")
    assert quiet_item.agreement_loss == 0.0
    assert all(abs(value) < 1e-14
               for grad in quiet.agreement_gradients.values() for row in grad for value in row)
    assert isclose(quiet.loss, fsum(sg.segment_loss for sg in quiet_item.segments), abs_tol=1e-12)

    # 共同帧上被迫采用互异类别且无松弛路径：指出对应原录音。
    clash_a = RecordingSegment("clash-a", "冲突录音", vocab, ((0.0, 5.0, 0.0),), (1,), 0, 1)
    clash_b = RecordingSegment("clash-b", "冲突录音", vocab, ((0.0, 0.0, 5.0),), (2,), 0, 1)
    clash_message = expected_exception(
        NoCommonExplanation,
        lambda: evaluate_recordings([Recording("冲突录音", (clash_a, clash_b))]),
    )
    assert "冲突录音" in clash_message

    # 中心差分核对按片段身份返回的批损失梯度（单录音 mean 缩放为 1）。
    target_segment = clip_b
    sid = target_segment.segment_id
    frame, category, step = 0, 2, 1e-6
    base = [list(row) for row in target_segment.scores]

    def batch_loss_with(value):
        rows = [list(row) for row in base]
        rows[frame][category] = value
        replacement = RecordingSegment(
            sid, "车站-01", vocab, tuple(tuple(row) for row in rows),
            target_segment.target, target_segment.start, target_segment.stop,
            target_segment.windows, target_segment.frame_rate,
        )
        return evaluate_recordings([Recording("车站-01", (clip_a, replacement, clip_c))]).loss

    finite_difference = abs(
        (batch_loss_with(base[frame][category] + step)
         - batch_loss_with(base[frame][category] - step)) / (2 * step)
        - result.gradient_for(sid)[frame][category]
    )
    assert finite_difference < 2e-7

    return {
        "录音": "车站-01",
        "片段数": 3,
        "录音损失": result.loss,
        "重叠一致惩罚": analysis.agreement_loss,
        "重排最大梯度差": rearrangement_error,
        "无重叠条件惩罚": quiet_item.agreement_loss,
        "无重叠主损失": quiet.loss,
        "矛盾录音报错": clash_message,
        "有限差分最大差": finite_difference,
        "片段梯度": {
            item.segment_id: [[round(value, 12) for value in row] for row in item.gradient]
            for item in result.recordings[0].segments
        },
    }


WORKFLOWS = {work.__name__: work for work in (likelihood, best_alignment, window_comparison,
             occurrence_audit, posterior_gradient, empty_target, padded_batch, batch_reduction,
             limits, unreachable, tiny_probability, packed_training, packed_reachability, joint_timing,
             recording_overlap)}

WORKFLOW_ALIASES = {
    "recording": "recording_overlap",
    "recordings": "recording_overlap",
    "overlap": "recording_overlap",
    "overlap_recording": "recording_overlap",
    "joint_recording": "recording_overlap",
    "recording_joint": "recording_overlap",
    "joint_overlap": "recording_overlap",
    "recording_loss": "recording_overlap",
    "recording_overlap_reference": "recording_overlap",
}


def main():
    parser = argparse.ArgumentParser(description="运行窗轨对齐示例")
    parser.add_argument("workflow", choices=("all", *WORKFLOWS, *WORKFLOW_ALIASES), nargs="?", default="all")
    name = parser.parse_args().workflow
    name = WORKFLOW_ALIASES.get(name, name)
    selected = WORKFLOWS if name == "all" else {name: WORKFLOWS[name]}
    for key, run in selected.items():
        print(json.dumps({"workflow": key, "result": run()}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

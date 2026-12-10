"""Run bounded demonstrations through the same public APIs used by callers."""
import argparse
import json
import random
from dataclasses import asdict, replace
from math import fsum, isclose, isfinite, log

from . import (
    Budget, BudgetExceeded, InputError, NoAlignment, PaddedSample, Utterance,
    Vocabulary, Window, align, analyze, collapse, compare_windows, enumerate_paths,
    evaluate_batch, evaluate_padded, finite_difference, occurrence_evidence, plan_batch, score,
)

from .packed import analyze_packed, plan_packed_batch, run_packed_batch
from .timing import timing_distribution
from .duet import ClockSegment, TimeWindow, WorkerEnd, evaluate_duet_batch, evaluate_duet_pair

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


def duet_joint():
    """Teacher/student two-slot joint starts on a shared nanosecond clock."""
    duet_vocab = Vocabulary(("静音", "松", "岩"))
    target = (1, 2)
    segment = ClockSegment(0, 80_000_000)
    # Teacher runs at 20 ms frames, student at 10 ms frames; ticks align.
    teacher_times = tuple(i * 20_000_000 for i in range(4))
    student_times = tuple(i * 10_000_000 for i in range(8))
    rng = random.Random(20261210)
    teacher_scores = tuple(tuple(round(rng.uniform(-2, 2), 4) for _ in range(3))
                           for _ in teacher_times)
    student_scores = tuple(tuple(round(rng.uniform(-2, 2), 4) for _ in range(3))
                           for _ in student_times)
    teacher = WorkerEnd("双词片段", "稿件-v3", duet_vocab, teacher_scores,
                        teacher_times, target, segment, role="teacher")
    student = WorkerEnd("双词片段", "稿件-v3", duet_vocab, student_scores,
                        student_times, target, segment, role="student")
    pair = evaluate_duet_pair(teacher, student, (0, 1))
    assert pair.status == "ready" and pair.kl is not None and pair.kl >= 0
    assert all(isclose(sum(row), 0.0, abs_tol=1e-12) for row in pair.gradient)
    # A mismatched grid with unshared ticks is reported as unsupported cells.
    mismatched_student = WorkerEnd(
        "双词片段", "稿件-v3", duet_vocab,
        tuple(tuple(0.0 for _ in range(3)) for _ in range(4)),
        tuple(i * 25_000_000 for i in range(4)), target,
        ClockSegment(0, 100_000_000), role="student")
    blocked = evaluate_duet_pair(teacher, mismatched_student, (0, 1))
    assert blocked.status == "unsupported_cells" and blocked.unsupported
    batch = evaluate_duet_batch((teacher,), (student,), (0, 1))
    assert batch.trainable and isclose(batch.loss, pair.kl, abs_tol=1e-12)
    assert batch.gradient[0] == pair.gradient
    from .duet import plan_duet_batch
    plan = plan_duet_batch((teacher,), (student,), (0, 1))
    assert plan.progress.complete
    return {
        "配对": [teacher.key.recording_id, teacher.key.version],
        "教师格子": [
            {"帧对": [cell.frame_a, cell.frame_b], "纳秒格": list(cell.time_key),
             "概率": cell.probability}
            for cell in pair.teacher.cells],
        "学生格子数": len(pair.student.cells),
        "教师到学生相对熵": pair.kl,
        "梯度行和最大值": max(abs(sum(row)) for row in pair.gradient),
        "不支持格子数": len(blocked.unsupported),
        "批次损失": batch.loss,
        "批次进度": {"总数": plan.progress.total, "已配对": plan.progress.paired},
    }


WORKFLOWS = {work.__name__: work for work in (likelihood, best_alignment, window_comparison,
             occurrence_audit, posterior_gradient, empty_target, padded_batch, batch_reduction,
             limits, unreachable, tiny_probability, packed_training, packed_reachability,
             joint_timing, duet_joint)}


def main():
    parser = argparse.ArgumentParser(description="运行窗轨对齐示例")
    parser.add_argument("workflow", choices=("all", *WORKFLOWS), nargs="?", default="all")
    name = parser.parse_args().workflow
    selected = WORKFLOWS if name == "all" else {name: WORKFLOWS[name]}
    for key, run in selected.items():
        print(json.dumps({"workflow": key, "result": run()}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

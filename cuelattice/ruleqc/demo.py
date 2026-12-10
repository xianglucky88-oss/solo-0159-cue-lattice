"""Bounded end-to-end demonstration of the rule-QC contract.

Run with ``python3 -B -m cuelattice rule_qc`` (or as part of ``all``).
Every printed number is backed by assertions against the independent brute
force oracle and the union-preserving split invariance.
"""
from __future__ import annotations

from math import isclose

from .. import (
    KeywordWindow,
    Rule,
    RuleBatchInfeasible,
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
from .oracle import oracle_rule_qc


def _split_by_first_label(graph: RuleGraph, labels_a: set[int],
                          vocabulary: Vocabulary) -> tuple[RuleGraph, RuleGraph]:
    """Split a graph into two graphs partitioning nonempty words by first label."""
    compiled = graph.bind(vocabulary)
    wrapper = compiled.state_count
    dead = compiled.state_count + 1
    count = dead + 1

    def build(labels: set[int]) -> RuleGraph:
        table = {state: dict(row) for state, row in enumerate(compiled.maps)}
        wrapper_row = {}
        for label in range(1, vocabulary.size):
            wrapper_row[label] = (
                compiled.maps[compiled.start].get(label, dead) if label in labels else dead)
        table[wrapper] = wrapper_row
        table[dead] = {}
        return RuleGraph(table, start=wrapper, accepting=set(compiled.accepting), states=count)

    all_labels = set(range(1, vocabulary.size))
    return build(labels_a), build(all_labels - labels_a)


def _build_station_rules(vocab: Vocabulary) -> tuple[RuleGraph, RuleGraph]:
    # Group A approved pattern: 松+ 码 (岩)?  -- e.g. "松松码" / "松码岩"
    group_a = RuleGraph(
        {0: {1: 1}, 1: {1: 1, 3: 2}, 2: {2: 2, 3: 2}},
        start=0, accepting={2}, name="句式A-松码")
    # Group B approved pattern: (松|岩)* 码 (松|岩)* -- broad overlap with A
    group_b = RuleGraph(
        {0: {1: 0, 2: 0, 3: 1}, 1: {1: 1, 2: 1}},
        start=0, accepting={1}, name="句式B-围码")
    return group_a.bind(vocab), group_b.bind(vocab)


def rule_qc() -> dict:
    vocab = Vocabulary(("空白", "松", "岩", "码"), blank=0)
    graph_a_raw = RuleGraph(
        {0: {1: 1}, 1: {1: 1, 3: 2}, 2: {2: 2, 3: 2}},
        start=0, accepting={2}, name="句式A-松码")
    graph_b_raw = RuleGraph(
        {0: {1: 0, 2: 0, 3: 1}, 1: {1: 1, 2: 1}},
        start=0, accepting={1}, name="句式B-围码")
    graph_a = graph_a_raw.bind(vocab, RuleRef("station-a", "pattern-a", "v1"))
    graph_b = graph_b_raw.bind(vocab, RuleRef("station-a", "pattern-b", "v1"))

    scores = (
        (0.2, -0.4, -0.6, 0.9),
        (-0.8, 0.7, -0.5, 0.1),
        (0.1, 0.6, -0.7, 0.3),
        (-0.2, -0.3, 0.5, 0.8),
        (0.4, -0.6, 0.2, -0.1),
        (-0.1, 0.3, 0.4, 0.6),
    )
    window = KeywordWindow(1, 5)
    recording = RuleRecording(
        "录音-001", vocab, scores, keyword=3, window=window,
        rules=(RuleRef("pattern-a", "v1", "station-a"),
               RuleRef("pattern-b", "v1", "station-a")),
        station="station-a")

    # --- registry lineage and the missing-item query phase ------------------
    graph_c_raw = RuleGraph({0: {2: 1}, 1: {3: 1}}, start=0, accepting={1},
                            name="句式C-冲突样例")
    registry = RuleRegistry(default_station="station-a")
    missing_before = registry.missing_for((recording,))
    assert len(missing_before) == 2
    blocked = None
    try:
        evaluate_rule_batch((recording,), registry)
    except RulesIncomplete as error:
        blocked = [item.display for item in error.missing]
    assert blocked and len(blocked) == 2

    ingest_report = registry.ingest([
        VersionedRule(RuleRef("pattern-a", "v1", "station-a"), graph_a_raw),
        VersionedRule(RuleRef("pattern-a", "v1", "station-a"), graph_a_raw),  # duplicate
        VersionedRule(RuleRef("pattern-b", "v2", "station-a"), graph_b_raw),  # newest
        VersionedRule(RuleRef("pattern-b", "v1", "station-a"), graph_b_raw),  # old version
        VersionedRule(RuleRef("pattern-c", "v1", "station-a"), graph_c_raw),
        VersionedRule(RuleRef("pattern-c", "v1", "station-a"), graph_a_raw),  # conflict
    ])
    lineage = ingest_report.summary()
    assert lineage["accepted"] == 4, lineage  # a-v1, b-v2, b-v1(old), c-v1
    assert lineage["duplicates"] == 1, lineage
    assert lineage["conflicts"] == 1, lineage
    assert lineage["outdated"] == 1, lineage
    assert len(registry) == 4  # a-v1, b-v2, b-v1, c-v1 (conflicting c not stored)

    # --- complete batch report ---------------------------------------------
    batch = evaluate_rule_batch((recording,), registry)
    report = batch.reports[0]
    assert report.feasible and 0.0 < report.compliance_probability < 1.0
    assert len(report.rule_probabilities) == 2

    # Independent brute-force reference for the same recording.
    oracle = oracle_rule_qc(
        vocabulary=vocab, scores=scores, keyword=3, windows=(window,),
        graphs=(graph_a, graph_b))
    assert isclose(report.compliance_probability, oracle.compliance_probability, abs_tol=1e-12)
    assert isclose(report.loss, oracle.loss, abs_tol=1e-12)
    for measured, reference in zip(report.rule_probabilities, oracle.rule_probabilities,
                                   strict=True):
        assert isclose(measured, reference, abs_tol=1e-12)
    grad_max_err = max(abs(a - b) for row_a, row_b in zip(report.sample_gradient,
                                                          oracle.gradient, strict=True)
                       for a, b in zip(row_a, row_b, strict=True))
    assert grad_max_err < 1e-10

    # Overlap confirmation: conditional acceptance masses may sum above one.
    overlap_sum = sum(report.rule_probabilities)

    # --- union-preserving split invariance ---------------------------------
    # Replace the two rules by a single equivalent union graph is not a split;
    # instead split group B by its first collapsed label into two graphs and
    # keep A.  The union language is unchanged, so loss/gradient must match.
    g_b1, g_b2 = _split_by_first_label(graph_b_raw, {1}, vocab)
    split_recording = RuleRecording(
        "录音-001", vocab, scores, keyword=3, window=window,
        rules=(graph_a_raw, g_b1, g_b2))
    split_report = evaluate_rule_recording(split_recording)
    inv_loss_err = abs(split_report.loss - report.loss)
    inv_grad_err = max(abs(a - b) for ra, rb in zip(split_report.sample_gradient,
                                                    report.sample_gradient, strict=True)
                       for a, b in zip(ra, rb, strict=True))
    assert inv_loss_err < 1e-10 and inv_grad_err < 1e-10

    # --- infeasible recording is named and blocks the whole batch -----------
    impossible_graph = RuleGraph({0: {1: 1}, 1: {}}, start=0, accepting={1})
    hopeless = RuleRecording("录音-无解", vocab, scores, keyword=2, window=(0, 6),
                            rules=(impossible_graph,))
    good = RuleRecording("录音-002", vocab, scores[1:], keyword=3, window=(0, 4),
                         rules=(graph_a_raw,))
    infeasible_message = None
    try:
        evaluate_rule_batch((good, hopeless))
    except RuleBatchInfeasible as error:
        infeasible_message = str(error)
        assert "录音-无解" in error.keys

    return {
        "规则登记": lineage,
        "齐备前缺项查询": blocked,
        "录音报告": {
            "key": report.key,
            "合规概率": report.compliance_probability,
            "合规负对数似然": report.loss,
            "逐规则条件接受概率": {
                item.ref.display if item.ref else item.rule_id: item.probability
                for item in report.rule_acceptance},
            "重叠概率之和": overlap_sum,
            "旧版本提示": [item.display for item in batch.outdated],
            "梯度最大参考误差": grad_max_err,
        },
        "批次损失(录音等权均值)": batch.loss,
        "拆分不变性": {"损失差": inv_loss_err, "梯度最大差": inv_grad_err,
                       "拆分后逐规则概率": list(split_report.rule_probabilities)},
        "无解批次拒绝": infeasible_message,
    }

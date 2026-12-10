# 窗轨对齐 · Cue Lattice

窗轨对齐是面向序列模型训练和标注质检的 Python 3.11.2 库。输入帧级类别 logits、固定目标标签和可选的逐目标位置时间窗，可取得 CTC 训练损失、逐帧梯度、最佳对齐，以及各目标位置的后验占用。批次支持变长输入，计算顺序按有效帧数组织，返回顺序沿用调用方的样本顺序。

## 运行

Python 3.11.2 且仅使用标准库。在仓库根目录执行：

```sh
python3 --version
python3 -m compileall -q cuelattice example.py
python3 -B -m cuelattice all
```

也可用 `docker build -t cue-lattice .` 构建镜像，再用 `docker run --rm cue-lattice` 运行全部示例。离线环境需要预先准备 Dockerfile 指定的基础镜像，可用 `PYTHON_IMAGE` 构建参数指定本地同版本镜像。

## Python API

```python
from cuelattice import Utterance, Vocabulary, Window, align, analyze

vocabulary = Vocabulary(("空白", "松"))
utterance = Utterance(
    "片段-1", vocabulary, ((0, 4), (4, 0), (0, 4)),
    (1, 1), (Window(0, 0, 1), Window(1, 2, 3)),
)
print(align(utterance).segments)
print(analyze(utterance).gradient)
```

时间窗与区间为零基半开区间。重复标签通过目标序列中的位置区分，且相邻同名标签之间需要一帧空白。`evaluate_padded` 仅读取每条样本的有效前缀，`BatchResult.padded_gradients` 按指定长度补零并检查输出预算。

`enumerate_paths` 和 `finite_difference` 可用小样本核对路径质量和梯度。示例演示实际接口及代表性边界，自动化测试套件暂缓。详见 [产品规格](PROJECT_SPEC.md)。

## 稀疏训练与目标时序

```python
from cuelattice import Budget
from cuelattice.packed import analyze_packed, plan_packed_batch, run_packed_batch
from cuelattice.timing import timing_distribution

packed = analyze_packed(utterance)
print(packed.work_cells, packed.rows[0].states)
plan = plan_packed_batch((utterance,), budget=Budget(sample_cells=12))
print(run_packed_batch(plan).items[0].gradient)

timing = timing_distribution(utterance, 1)
print(timing.probability(start=range(2, 3), duration=range(1, 2)))
```

稀疏计划只计费出现在完整合法路径上的状态，仍计入有效帧的所有词表列。`probe_limit` 限制每条样本编译时检查的状态数量。`timing_distribution` 给出同一目标位置所有合法起止组合及条件对数概率，可联合查询起点、终点和驻留长度。三个查询范围均为半开区间，`interval_limit` 单独限制结果的区间数。

## 句式规则质检（ruleqc）

当录音没有逐条完整转写、只有各质检组认可的句式规则时，使用 `cuelattice.ruleqc`（也可直接 `from cuelattice import ...`，或导入兼容模块 `cuelattice.rules` / `cuelattice.rule` / `cuelattice.rule_qc` / `cuelattice.rule_graph` / `cuelattice.compliance`）。

- `RuleGraph` 是作用于 **CTC 折叠后非空白标签序列**的确定性有限状态图：`{状态: {类别: 下一状态}}`、`from_edges`、`from_matrix` 均可构造；未认识的转移进入永久拒绝态。图中标签可用类别索引或词表名（绑定时解析）。
- `KeywordWindow(start, stop)` 是原始有效帧轴上的零基半开窗。关键词由 `RuleRecording(keyword=...)` 指定为一个非空白类别（索引或名字）；关键词在原始路径上的**极大连续同类帧段** `[a,b)` 完全落在任一窗内（`start <= a` 且 `b <= stop`）才是一次见证。
- 合规事件 = 至少一张适用图接受折叠序列 **且** 至少一次见证；多张图接受或多次见证在合规质量中只计一次（按语言并集做联合 DP，不枚举句式）。
- `RuleRegistry` 按 `(station, rule_id, version)` 分站维护规则：`submit`/`ingest` 收集；同键同内容重复提交记为 `duplicate` 只收一次；同键不同内容抛 `RuleConflictError`（批量 `ingest` 收集到 `RegistryReport.conflicts`）；旧版本提交或录音钉住旧版会在 `outdated` 中指出，精确旧版本仍可解析。
- 每条录音用 `RuleRecording(..., rules=(RuleRef(...), ...))` 声明**完整**适用身份与版本。规则齐备前 `RuleRegistry.missing_for` / `query_missing` 只能查询缺项；`evaluate_rule_batch` 遇缺项抛 `RulesIncomplete(missing=...)`。
- 结果 `RuleBatchResult` 按调用顺序给出 `RuleReport`：`compliance_probability`（合规质量）、`loss`（单录音 `-log P(合规)`）、`rule_probabilities`（合规条件下各适用规则的接受概率 `P(A_r | 合规)`，重叠时之和可大于 1，用于确认多组认可重叠）、以及按原始有效帧身份排列的 `gradient`（批损失等权均值的导数；单录音 `sample_gradient` 为未缩放导数）。`padded_gradients(lengths)` 对填充位补零。
- 任一录音在规则齐备后仍无合规路径，`evaluate_rule_batch` 抛 `RuleBatchInfeasible(keys=...)` 指明全部无解录音，且不返回部分结果。
- 只要适用规则的语言并集不变，拆分/替换规则只改变逐规则报告；录音合规概率、损失与梯度保持一致（实现上合规量来自所有规则的乘积自动机并集加见证跟踪）。

```python
from cuelattice import (Vocabulary, RuleGraph, KeywordWindow, RuleRecording,
                        RuleRegistry, RuleRef, VersionedRule, evaluate_rule_batch)

vocab = Vocabulary(("空白", "松", "岩", "码"))
rule = RuleGraph({0: {1: 1}, 1: {1: 1, 3: 2}, 2: {2: 2}}, start=0, accepting={2})
registry = RuleRegistry(default_station="站A")
registry.submit(VersionedRule(RuleRef("松码句式", "v1", "站A"), rule))
recording = RuleRecording(
    "rec-1", vocab, ((0.2, -0.4, -0.6, 0.9),) * 6,
    keyword="码", window=KeywordWindow(1, 5),
    rules=(RuleRef("松码句式", "v1", "站A"),), station="站A")
result = evaluate_rule_batch((recording,), registry)  # mean 等权 NLL
print(result.loss, result.reports[0].compliance_probability,
      result.reports[0].rule_probabilities)
```

`python3 -B -m cuelattice rule_qc` 运行带独立穷举对照、有限差分、拆分不变性与登记血缘断言的端到端演示；`python3 -B tests/test_ruleqc_self.py` 运行 16 项标准库自测（随机小样本与独立枚举参考值误差约 1e-15）。

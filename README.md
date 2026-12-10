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

`timing = timing_distribution(utterance, 1)`
print(timing.probability(start=range(2, 3), duration=range(1, 2)))
```

## 原录音身份的重叠片段联合训练

同一份录音切成若干重叠片段时，各片段独立的 CTC 损失无法约束它们在共同源帧上采用同一类别。`cuelattice.recording` 以**原录音身份**归组片段：每个片段仍携带自己的帧分数、转写、（局部坐标）目标窗和零基半开源帧区间 `[start, stop)`（`stop-start` 等于该片段分数行数，所有片段同一词表、同一帧率）。在共同源帧上，覆盖该帧的任意多个片段的 CTC 类别（含空白）必须相等，支持三段及以上同时重叠。

录音损失是“各片段独立帧采样共同满足标注与重叠条件”的负对数概率，即联合受限 CTC 配分 `W` 的负对数：`L_recording = -log W`。无重叠时它退化为各片段普通 CTC 损失之和；其对片段原始 logits 的梯度为 `p_s - m_s`，其中 `m_s` 是联合一致模型下该片段的帧类别后验，梯度按片段身份原样返回到各自分数形状。另提供条件重叠一致惩罚 `agreement_loss = -log(W / ∏ Z_s)` 及其梯度 `q_s - m_s`（无重叠时为零）。

```python
from cuelattice import (
    Vocabulary, RecordingSegment, Recording,
    evaluate_recordings, evaluate_segments, analyze_recording,
    NoCommonExplanation,
)

vocab = Vocabulary(("空白", "松", "岩"))
clip_a = RecordingSegment("a", "录音-1", vocab,
                          ((0.0, 2.0, -1.0), (1.0, 0.5, -2.0)), (1,), 0, 2)
clip_b = RecordingSegment("b", "录音-1", vocab,
                          ((-1.0, 0.0, 2.0), (0.5, -1.0, 1.0)), (2,), 1, 3)
clip_c = RecordingSegment("c", "录音-1", vocab,
                          ((0.0, 1.5, -0.5), (0.2, 0.0, 1.8), (-0.8, 1.2, 0.4)),
                          (1, 2), 0, 3)

batch = evaluate_recordings([Recording("录音-1", (clip_a, clip_b, clip_c))])
print(batch.loss, batch.gradient_for("b"))          # 整批按录音等权（mean 时 scale=1/录音数）

# 拆散为平坦列表或任意重排，结果按片段身份回归，数值不变：
flat = evaluate_segments((clip_c, clip_a, clip_b))
assert flat.loss == batch.loss
assert flat.gradient_for("b") == batch.gradient_for("b")

analysis = analyze_recording(Recording("录音-1", (clip_a, clip_b, clip_c)))
print(analysis.loss, analysis.agreement_loss)       # 主损失 -log W；条件一致惩罚
```

输入也接受字典或位置元组（`evaluate_recordings` 可直接接收 `{录音id: [片段规格...]}` 映射），别名模块 `cuelattice.recordings`、`cuelattice.overlap`、`cuelattice.joint` 与 `cuelattice` 顶层导出同一套 API。若标注拓扑、时窗与多向类别相等约束不存在共同解释，抛出 `NoCommonExplanation`，其 `recording_id` 与消息都指出对应原录音，整批不返回部分结果。

`python3 -B -m cuelattice recording_overlap` 运行带独立穷举对照、重排不变量和中心差分自检的有界示例（别名 `recording`、`overlap`、`joint_recording`）。`tests/test_recording_joint.py` 用独立的逐类别序列穷举参考核对损失与两套梯度，并覆盖 60 组随机用例、120 组可行多段压力用例、三段/四段重叠、重复标签、目标窗、非零空白索引、矛盾录音与有限差分；可直接 `python3 -B tests/test_recording_joint.py` 运行。


稀疏计划只计费出现在完整合法路径上的状态，仍计入有效帧的所有词表列。`probe_limit` 限制每条样本编译时检查的状态数量。`timing_distribution` 给出同一目标位置所有合法起止组合及条件对数概率，可联合查询起点、终点和驻留长度。三个查询范围均为半开区间，`interval_limit` 单独限制结果的区间数。

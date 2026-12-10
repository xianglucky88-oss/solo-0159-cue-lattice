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

`enumerate_paths` 和 `finite_difference` 可用小样本核对路径质量和梯度。示例演示实际接口及代表性边界；说话人留一先验校正另附 `tests/test_speaker_prior.py` 数值与布局不变性检查。详见 [产品规格](PROJECT_SPEC.md)。

## 说话人留一先验校正

质检发现某些说话人的帧类别分布偏离同批其他人时，不能用包含该说话人自身帧的批平均先验。`cuelattice.speaker_prior` 以同一逻辑批中**其他说话人**的全部有效帧计算参照先验：

```python
from cuelattice import Vocabulary, SpeakerRecording, evaluate_speaker_prior_batch

vocabulary = Vocabulary(("空白", "松", "岩"))
recordings = [
    SpeakerRecording("r1", "speaker-a", "station-north", vocabulary,
                     ((0.1, -0.2, 0.3), (0.2, 0.1, -0.1)), (1,)),
    SpeakerRecording("r2", "speaker-b", "station-south", vocabulary,
                     ((-0.1, 0.4, 0.0), (0.0, -0.3, 0.2)), (2,)),
    # 同一说话人的录音可放在另一个站；padding 行通过 valid_frames 排除。
    SpeakerRecording("r3", "speaker-a", "station-east", vocabulary,
                     ((0.5, 0.0, -0.5), (9.0, 9.0, 9.0)), (1,), valid_frames=1),
]
result = evaluate_speaker_prior_batch(recordings, reduction="mean")

result.reference_frame_count("speaker-a")  # 其他说话人的有效帧数
result.reference_prior("speaker-a")        # 其他说话人有效帧的平均原预测概率
result.batch_loss                         # 录音等权的批 CTC 损失
item = result.item("r1")
item.corrected_predictions          # q[t,c]：类别等先验下的校正后帧后验
item.own_loss_gradient                    # d L_r1 / d r1 本站原帧分数
item.other_speaker_loss_gradient          # d 其他说话人损失之和 / d r1 原帧分数
item.batch_gradient                       # 等权归约后提交的两项之和
item.padded_batch_gradient                # 与输入分数同长，填充帧为零
```

校正公式为 `q[t,c] ∝ p[t,c] / π_s[c]`，其中 `p` 是原有限分数的 softmax，`π_s` 是说话人 `s` 的留一参照先验；这等价于把原预测放在参照先验下解释，再取类别等先验贝叶斯后验。CTC 仍使用原转写和时间窗。跨站拆分、重排录音、改变填充长度或加入无数据站点不会改变参照计数和有效帧结果；模块内 `tests/test_speaker_prior.py` 用独立参考、有限差分和布局变换核对了 `1e-8` 量级要求。

需要按调用方声明和站点到齐情况发布时，使用 `SpeakerBatchDeclaration`、`StationScoreBundle` 与 `SpeakerPriorBatchBuilder`；缺少声明录音或分数版本不匹配时 `publish()` 抛出 `IncompleteSpeakerBatch`。某说话人没有任何其他说话人有效帧时抛出 `SpeakerPriorNotEstimable`；某录音无合法对齐时抛出带录音标识的 `NoAlignment`，且不返回批结果。`python3 -B -m cuelattice speaker_prior` 运行有界演示和自检。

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

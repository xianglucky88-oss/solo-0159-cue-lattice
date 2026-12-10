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

## 录音-稿件配对批（共同偏差时钟）

一批录音的稿件身份丢失时，`cuelattice.pairing` 在同一逻辑批上对全部
`N! × |D|` 个完整解释（录音到稿件的一一排列 π，与调用方非空整数偏移集合 D
中的一个共同偏移 δ）做均匀先验的边缘求和。稿件按 `Manuscript.key` 区分身份；
稿件的目标标签与时间窗使用偏差时钟坐标，求值时整体平移 `δ`（正偏移向更晚帧移动），
平移后任一半开窗越出录音有效帧 `[0, T)` 或 CTC 无合法路径时，该单元记为不成立。

```python
from cuelattice import Vocabulary, Window
from cuelattice.pairing import Recording, Manuscript, evaluate_pairing, pairing_report

vocab = Vocabulary(("空白", "松", "岩"))
recordings = (
    Recording("录音-1", ((0.1, 2.0, -0.5), ...), endpoint="端-A"),  # 原始帧分数留在所属端
    Recording("录音-2", (...), endpoint="端-B"),
)
manuscripts = (
    Manuscript("稿件-A", (1, 2), (Window(0, 0, 2), Window(1, 2, 4))),
    Manuscript("稿件-B", (2,), (Window(0, 1, 3),)),
)
result = evaluate_pairing(recordings, manuscripts, offsets=(-1, 0, 1), vocabulary=vocab)

result.nll            # 整批负对数似然：log(N!|D|) - log Σ_{π,δ} exp(Σ_i ℓ_{i,π(i),δ})
result.posteriors     # 每条录音对各稿件（按 manuscript_keys 顺序）的配对后验
result.gradients      # 每条录音原始帧分数的梯度，形状与该录音有效帧一致
result.endpoint_reports  # 梯度按 Recording.endpoint 路由回所属端
result.offset_posteriors  # 共同偏移的边缘后验（诊断用）
```

- 内容与时间窗相同、仅 `key` 不同的稿件，对同一录音的后验列严格相等（按内容签名对称化）。
- 聚合使用单一对数峰值与 `math.fsum`；改变录音到达顺序、稿件列举顺序、偏移传入容器或
  端点划批，按身份对齐后损失、后验、梯度与独立暴力参考的绝对误差在 `1e-8` 以内
  （随机压力测试实测约 `1e-16`）。
- 当不存在任何完整可行的 (排列, 偏移) 组合时，`evaluate_pairing` 抛出
  `PairingInfeasible`（`NoAlignment` 子类，附每个偏移的可行排列数）；
  `pairing_report(...)` 返回 `PairingReport(solvable=False, error=...)`。
  单个单元或局部排列有解不算整批成功。
- 兼容入口：`solve_pairing`、`pair_batch`、`analyze_pairing`、`pair_recordings`，
  以及 `cuelattice.matching` / `cuelattice.assignment` 别名模块；
  `python3 -B -m cuelattice pairing` 运行自带断言与有限差分核对的演示。
  `tests/test_pairing.py` 为独立暴力参考、梯度有限差分与全部顺序/无解不变量测试
  （`python3 -m unittest discover -s tests`）。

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

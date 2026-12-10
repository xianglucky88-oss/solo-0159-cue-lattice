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

## 多路选路与换路上限

`cuelattice.routing` 在单通道 CTC 之上支持多路录音：给定完整源帧时轴、每帧可用通道、整段换路上限、原转写与时间窗，每帧恰选一路，相邻帧换通道计一次换路；全部换路合规完整选路等可能，通道切换不重置 CTC 折叠。联合 `(CTC状态 × 通道 × 已用换路数)` 对数域前后向直接给出负对数合规概率、逐帧通道后验和对各通道原始分数的批等权梯度，并按通道所属端归属。未到齐的声明通道/版本报 `ChannelsNotReady`（不得按掉线处理）；无完整选路报 `NoCompleteRoute`，有选路但转写/时间窗无解报 `TranscriptNoSolution`；批次任一失败即整体拒绝且不返回梯度。改变通道分站、上报顺序或加入空站，结果与槽位归属保持一致（1e-8）。

```python
from cuelattice import Vocabulary, Window, build_recording, analyze_routing, evaluate_routing_batch

vocabulary = Vocabulary(("空白", "松", "岩"))
recording = build_recording(
    "多路-1", vocabulary,
    scores={"mic-a": ((0, 4, -1), (0, 0, 4), (0, 4, -1)),
            "mic-b": ((4, 0, -1), (4, 0, -1), (4, 0, -1))},
    availability=(("mic-a", "mic-b"), ("mic-b",), ("mic-a", "mic-b")),
    max_switches=1, target=(1, 2), windows=(Window(0, 0, 1), Window(1, 1, 3)),
    stations={"mic-a": "端点甲", "mic-b": "端点乙"}, versions={"mic-a": "v1", "mic-b": "v1"},
)
analysis = analyze_routing(recording)
print(analysis.loss, analysis.channel_posteriors, analysis.gradient)
batch = evaluate_routing_batch((recording,))
print(batch.loss, batch.station_gradients)
```

JSON 请求/响应与端点到达模型见 [ROUTING.md](ROUTING.md)；`python3 -B -m cuelattice routing` 运行自带穷举对照与差分自检的有界示例，`python3 -B -m cuelattice.routing request.json` 提供 JSON CLI。独立核对脚本 `tools/check_routing.py` 与 `tests/test_routing.py` 覆盖随机穷举对照、有限差分、失败事务、分站/顺序/空站不变性和长录音多段停用。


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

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

## 整批空白总数约束

```python
from cuelattice.blanktotal import (
    BlankCountError, blank_total_worker, combine_messages, evaluate_blank_total,
)

# 每个工作端只导出空白计数多项式，原始帧分数留在本端。
workers = (blank_total_worker(first), blank_total_worker(second))
polynomial = combine_messages(worker.message() for worker in workers)
result = evaluate_blank_total((first, second), target_blank=3)

for item in result.items:
    item.key          # 按样本身份归因
    item.gradient     # 仅由持有该样本原始帧的工作端算出
result.padded_gradients((6, 5))  # 填充帧补零，且不计入空白总数
```

质检只保留整批有效帧中 CTC 空白的总数。损失对“满足逐条标注、时间窗且整批空白数恰好等于目标值”的全部对齐组合求和；工作端以带空白计数维的前后向 DP 产出多项式，协调端在对数域卷积合并，再把整批对数配分函数和其余身份的补集多项式交回各端求梯度。改变划批或归并顺序后，损失与按身份核对的梯度相对同一逻辑批的独立参考值绝对误差不超过 `1e-9`。局部均可对齐但整批总数无法满足时抛出 `BlankCountError`。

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

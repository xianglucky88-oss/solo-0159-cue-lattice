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

## 教师/学生双词位联合起点配对

`cuelattice.duet` 让教师端与学生端按 `(录音标识, 稿件版本)` 配对，两端使用各自的帧 logits、纳秒帧左端时间和约束窗口。帧时间为整纳秒，公共时间段为半开 `[start_ns, stop_ns)`，左端恰落窗口下边界的帧归右侧窗口。两个词位按转写位置索引区分，标签相同也分别成轴。

```python
from cuelattice import (
    Vocabulary, ClockSegment, TimeWindow, WorkerEnd,
    evaluate_duet_pair, evaluate_duet_batch, plan_duet_batch,
)

vocab = Vocabulary(("空白", "松", "岩"))
segment = ClockSegment(0, 80_000_000)                 # 公共半开时间段（ns）
teacher = WorkerEnd(
    "rec-1", "manuscript-v3", vocab, teacher_logits,  # 原始分数，不会被修改
    (0, 20_000_000, 40_000_000, 60_000_000),         # 教师 20ms 帧率的帧左端
    (1, 2), segment,
    windows=(TimeWindow(0, 0, 60_000_000),
             TimeWindow(1, 20_000_000, 80_000_000)),
    role="teacher",
)
student = WorkerEnd(
    "rec-1", "manuscript-v3", vocab, student_logits,   # 可含尾部填充行，用 length 指定有效帧
    tuple(i * 10_000_000 for i in range(8)),          # 学生 10ms 帧率，同一录音时钟
    (1, 2), segment, role="student", length=8,
)

pair = evaluate_duet_pair(teacher, student, (0, 1))
pair.teacher.cells   # 教师端 (词位0起点帧, 词位1起点帧) -> 联合条件概率
pair.student.cells   # 学生端各自帧格；time_key 是 (起点纳秒, 起点纳秒) 共享格
pair.kl              # KL(教师联合起点 || 学生联合起点)，自然对数
pair.gradient        # 对学生有效帧原始 logits 的精确梯度（伴随 DP + softmax Jacobian）
pair.padded_gradient # 还原到完整分数张量形状，填充帧为零
```

批次入口 `plan_duet_batch(teachers, students, positions)` 按键配对并返回 `BatchProgress`（已配对数、缺教师/缺学生的键），缺配对时仍可查看进度；`DuetBatchBuilder` 支持增量加入两端。`evaluate_duet_batch(..., reduction="mean")` 按录音等权归约：仅当整批录音与两端版本齐备、两端都存在合法对齐、且教师正概率格全部被学生支持时，结果才 `trainable=True` 并发布 `loss` 与 `gradient`（均值缩放，顺序与 `order` 一致，`by_key` 可按键取回）。否则 `loss`/`gradient` 为 `None`，`blockers` 精确给出 `MissingPairBlocker`、`AlignmentBlocker(end="teacher"|"student")` 或 `SupportBlocker(cells=(UnsupportedCell...))`，后者携带录音、版本与 `(t0_ns, t1_ns)` 格子。

联合分布由带起点坐标标记的前向 DP 计算，不枚举路径；`scripts/verify_duet.py` 用独立穷举与中心差分核对分布（~1e-12）、KL（~1e-12）与梯度（< 3e-10），并覆盖重排、切批、边界纳秒、缺配对、无解与不支持格。`python -B -m cuelattice duet_joint` 运行该能力的有界演示。别名导入路径包括 `cuelattice.cross`、`cuelattice.pairing`、`cuelattice.teacher_student`、`cuelattice.joint_pair`、`cuelattice.duet_batch`、`cuelattice.duet_pair` 与 `cuelattice.timing.pair`。

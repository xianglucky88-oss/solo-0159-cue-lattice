# 多路选路 · Multi-channel Route Compliance (`cuelattice.routing`)

在单通道窗轨 CTC 库之上增加的多路录音选路与训练梯度能力。它把
**通道选择（带整段换路上限）** 与 **CTC 折叠（原转写 + 逐目标时间窗）**
放进同一个对数域动态规划，不需要枚举全部选路。

## 数学契约

一条录音有：

- 完整源帧时轴，`T` 个有序有效源帧（帧坐标即零基半开时间坐标，与
  `cuelattice.Window(position, start, stop)` 一致；`axis` 可附带时间戳）；
- `C` 个已声明通道，每个通道属于一个端点（station）并带版本号；
- 每帧可用通道集合 `A_t`（掉线时段由该掩码唯一描述；某通道在某帧不可用
  不是“数据未到齐”）；
- 整段换路上限 `K`：完整选路 `r=(c_0,…,c_{T-1})` 每帧恰选一个可用通道，
  `S(r)=Σ_{t≥1} [c_t ≠ c_{t-1}] ≤ K`。相邻的是时轴上相邻的有效源帧；
- 原转写 `y=(y_0,…,y_{n-1})`（不含空白的类别索引）与每个目标位置至多一个
  `Window`；重复同名标签之间仍按 CTC 图要求分隔空白，**通道切换不会重置
  折叠**，连续帧相同非空白标签仍合并为同一次出现；
- 每个通道在每个源帧持有原始类别分数 `S_{t,c,k}`（logits，有限，绝对值
  ≤ 1e6），帧类别概率为该通道分数的 log-softmax。

记 `ℛ = {r : c_t∈A_t, S(r)≤K}` 为合规完整选路集合，`N=|ℛ|`（精确整数
计数）。对路线 `r`，用其选定帧序列 `S_{t,c_t}` 跑带窗 CTC 前向，得到转写
似然 `L_r = P(y, W | r)`（对所有满足时间窗的 CTC 状态路径求和）。

合规概率采用题设的**完整选路等可能先验**：

```
P(合规) = (1/N) * Σ_{r∈ℛ} L_r
负对数合规概率 loss = -log P(合规) = -Z + log N,   Z = log Σ_r L_r
```

`log N` 与分数无关，因此不影响梯度与通道后验。给定标注成立时的逐帧通道
后验为联合格点边际：

```
P(c_t = c | y, W) = Σ_{r∈ℛ, r_t=c} L_r / Σ_{r∈ℛ} L_r
```

对原始分数的导数（批等权损失 `L_batch = (1/B) Σ_i loss_i`）：

```
∂loss_i/∂S_{t,c,k} = p_{t,c,k} · P(c_t=c|y,W) − O_{t,c,k}
```

其中 `p` 是该通道该帧的 softmax，`O` 是联合前后向得到的、帧 `t` 选中
通道 `c` 且 CTC 状态类别为 `k` 的后验占用质量。批梯度再乘 `1/B`，并按
通道所属端点原样归属到对应槽位（`T×V`，与提交的分数矩阵同形）。

不在任何合规选路上的槽（例如该帧该通道不可用，或选它必然突破换路/窗
约束）其结构后验与梯度严格为 `0.0`。

## 两级失败与批次事务

- `NoCompleteRoute`（kind `no_complete_route`）：`ℛ` 为空——存在无可用通道
  的帧，或可用性序列所需最少换路数超过 `K`。
- `TranscriptNoSolution`（`NoAlignment` 子类，kind
  `transcript_no_solution`）：`ℛ` 非空但联合格点质量 `Z=-∞`——目标长度/
  重复分隔/时间窗在结构上不存在 CTC 解。
- `ChannelsNotReady`（kind `channels_not_ready`）：请求声明的某条录音的
  某个 `(通道, 端点, 版本)` 分数束尚未到齐或版本/端点不符；缺失清单随异常
  返回。**未到齐绝不按掉线处理。**
- `evaluate_routing_batch` 先解完所有录音，收集全部失败为
  `RoutingBatchError.failures`（每条含 `key/kind/message`）；任一失败都不
  返回 `RoutingBatchResult`，即整批没有可提交梯度。

## Python API

```python
from cuelattice import (
    Vocabulary, Window,
    RouteRecording, build_recording,
    analyze_routing, evaluate_routing_batch,
    RoutingRequest, RecordingRequest, ChannelDeclaration,
    StationReport, ChannelBundle, RoutingBatchIngest, solve_routing_request,
    NoCompleteRoute, TranscriptNoSolution, ChannelsNotReady, RoutingBatchError,
    routing_oracle, enumerate_routing_routes,
)

voc = Vocabulary(("空白", "松", "岩"))
rec = build_recording(
    "rec-1", voc,
    scores={"mic-a": ((0, 4, -1), ...), "mic-b": (...)},   # channel -> T x V
    availability=(("mic-a", "mic-b"), ("mic-b",), ...),     # 每帧可用通道 id
    max_switches=2,
    target=(1, 2),
    windows=(Window(0, 0, 2), Window(1, 2, 4)),
    stations={"mic-a": "endpoint-甲", "mic-b": "endpoint-乙"},
    versions={"mic-a": "v1", "mic-b": "v1"},
)
analysis = analyze_routing(rec)
analysis.loss                         # 负对数合规概率 (-Z + log N)
analysis.route_count                  # N，精确 int
analysis.channel_posteriors           # T x C，每行和为 1
analysis.gradient                     # C x T x V，录音损失对原始分数的导数
analysis.active_slots                 # T x C，槽是否在某条合规选路上
analysis.channel_routings[0].gradient  # 该通道的 T x V 梯度（交回所属端）

batch = evaluate_routing_batch((rec,), reduction="mean")  # 默认等权
batch.loss                            # (1/B) Σ loss_i
batch.items[0].gradient                # C x T x V，已是批损失导数（乘 1/B）
batch.station_gradients               # 按端点分组的 StationSlotGradient
batch.canonical_gradients()           # recording -> channel -> T x V
batch.gradients_by_station()          # station -> recording -> channel -> T x V
```

请求-到达模型（端点上报顺序任意，可含空站）：

```python
request = RoutingRequest((RecordingRequest(
    key="rec-1", vocabulary=voc,
    channels=(ChannelDeclaration("mic-a", "ep-a", "v1"),
              ChannelDeclaration("mic-b", "ep-b", "v1")),
    availability=..., max_switches=2, target=(1, 2), windows=...),))
ingest = RoutingBatchIngest(request)
ingest.submit(StationReport("ep-a", (ChannelBundle(
    recording="rec-1", channel="mic-a", station="ep-a", version="v1", scores=...),)))
ingest.submit_many([...])              # 顺序无关；空 StationReport 即“空站”
ingest.missing_refs()                  # 未到齐/版本不符清单
result = ingest.evaluate()             # 未齐则抛 ChannelsNotReady
```

等价的一次性入口：`solve_routing_request(request, reports, reduction="mean")`。

## JSON CLI

```sh
python3 -B -m cuelattice.routing request.json
cat request.json | python3 -B -m cuelattice.routing
```

请求支持声明+上报（`recordings[].channels` + 顶层 `reports`）或内联
`bundles` 两种形态；`vocabulary` 可为 `{"names": [...], "blank": 0}`、
名称列表或名称字符串；窗口可为 `[position, start, stop]`。成功输出
`RoutingBatchResult.to_dict()`（含 `loss`、逐项后验/梯度、端点归属）；
失败输出 `{"ok": false, "error_type": ..., "failures": [...]}` 且不含梯度，
进程退出码为 2。

## 算法与验证

- 生产求解 `cuelattice/routing/dp.py`：联合格点
  `(q∈CTC状态, c∈通道, b∈已用换路数)` 的对数域前向/后向，复杂度
  `O(T·Q·C·(K_eff+1)·fan-in)`，`K_eff=min(K,T-1)`；支持任意多段停用/恢复，
  不生成选路。前向终态质量即 `Z`；后向逐帧归一化得到通道后验与类别占用，
  再按 softmax−占用写出解析梯度；窗口掩码在前向与后向发射处一致施加。
- 独立参考 `cuelattice/routing/oracle.py`：有界枚举全部换路合规路线，逐条
  调用单通道稠密 CTC `analyze`，按 `L_r/Z` 加权得到损失/后验/梯度。
- `tools/check_routing.py`：3795 项断言，含 120 个随机小例 DP↔穷举对照
  （容差 1e-8 量级，实际 ~1e-15）、24 个批损失中心差分、C=1 与旧库逐坐标
  等价、两类失败与批事务、到齐闸门、分站/到达顺序/空站不变性（1e-12）、
  T=1500 多段停用长录音（~1.4s）与长录音差分、JSON CLI。
- `tests/test_routing.py`：`python3 -m unittest discover -s tests`（12 例）。
- 演示：`python3 -B -m cuelattice routing`（并入 `python -m cuelattice all`）。

数值约定与主库一致：纯标准库、对数域 `logsumexp`、有限分数校验、输出
Python `float`；不可行质量用 `-inf` 表示，结构上不在任何合规选路上的槽
梯度保持精确 `0.0`。

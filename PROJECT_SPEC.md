# 窗轨对齐产品规格

## 使用场景与接口

序列模型训练器输入一条序列的帧级类别 logits，以及对应目标序列。标注工具可为每个目标位置指定最多一个时间窗，并对照约束前后的路径概率。可选非零空白索引。类别名唯一，目标不含空白；有效行在类别维度上等宽，logits 为绝对值至多 1,000,000 的有限整数或浮点数。

| 入口 | 结果 |
| --- | --- |
| `score`, `analyze` | 固定目标的负对数似然；完整分析同时返回状态类别、逐帧状态后验和对 logits 的导数。 |
| `align`, `collapse` | 最大权重路径的类别、概率和半开区间；折叠先合并相邻同类，再去掉空白。 |
| `compare_windows`, `occurrence_evidence` | 无窗与有窗的损失、保留比例；各目标位置的期望占用帧数、质心与峰值。 |
| `plan_batch`, `evaluate_batch`, `evaluate_padded` | 有效帧分组及其成本，按原顺序返回样本归因、批损失与梯度。 |
| `enumerate_paths`, `finite_difference` | 有上限的独立路径遍历和单坐标差分诊断。 |

## 领域规则

- 每个目标位置分配一个非空白状态，所有空白状态共享空白类别。允许原地停留、前进一格或跳过相邻且不同目标之间的空白。相邻重复目标必须有分隔空白。
- 窗限制该位置全部占用帧。无窗为整个有效时间轴。结构上无路径时抛出 `NoAlignment`；窗对比在无窗可行而有窗不可行时返回空的约束损失及零保留比例。极小但合法的路径保留有限损失，极小比例可能舍入为零。
- 允许零有效帧和空目标。两者同时为空时损失为零，路径和梯度为空。非空帧上的空目标要求所有有效帧输出空白。
- 似然对合法路径求和，最佳对齐取最大值。并列时选序号较小的终态及前驱。状态后验以目标位置区分同名标签，梯度聚合同一类别的状态质量。
- 批次样本标识唯一、词表一致。`mean` 按样本等权，`sum` 求和；单条 `BatchItem.loss` 始终保存原值，其梯度对批次损失求导。无法对齐时整个调用报错并附失败样本标识，结果一次返回。尾部填充不参与验证、损失和梯度。输出重填充检查预算。
- 以 `max(1, 帧数) × (2 × 目标数 + 1 + 类别数)` 计单样本格点预算；批预算求和。路径穷举按候选类别序列数限制。它们是逻辑单元上限。

## 职责边界

- `vocabulary`, `utterance`, `windows`, `input_batch` 绑定类标、样本和位置语义。`normalization`, `emissions`, `logarithms` 提供对数域计算。
- `graph`, `reachability`, `problem`, `budget` 管理可用转移、结构可达性、每次计算状态与预算。`forward`, `backward`, `loss`, `posterior`, `occupancy`, `gradient`, `analysis` 负责概率与导数。
- `viterbi`, `segments`, `alignment`, `collapse` 管理路径、标签与半开区间。`comparison`, `audit` 提供标注质检结果。`oracle`, `differential` 提供可独立对照的观察。
- `buckets`, `plan`, `reduction`, `batch`, `batch_result` 将有效长度、物理调度、数值归约和输出归因分开。`errors` 定义公共失败类型。

## 执行边界

`score` 使用滚动状态保存似然，完整分析和最大路径需要稠密存储。本地 CPU 运行，样本输入由调用方完整提供。此版本支持 API 库使用，`python -m cuelattice` 提供 14 个直接调用生产接口的有界示例。暂缓独立自动化测试套件。CTC 基础定义参见 Graves 等人于 ICML 2006 发表的原始论文，DOI `10.1145/1143844.1143891`。逐位置硬时间窗是本库的扩展语义。

## 稀疏批次及区间后验

- `cuelattice.packed` 按合法终态反向筛出可完成路径的状态，再沿合法起点正向剔除不可抵达状态。`probe_limit` 按每条样本累计两轮各帧待筛状态数。证据预算耗尽抛出 `BudgetExceeded`，证实无合法路径抛出 `NoAlignment`。
- 有效轴非空时，稀疏工作单元为活跃状态格点数加帧数乘词表维度。空有效轴仍以 `1 + 词表维度` 向预算计费。预算限额按逻辑单元计，规划检查量另计。样本与整批预算在数值执行前检查。批计划绑定不可变输入与拓扑，执行按成本升序，同成本保持提交顺序。结果始终按调用方顺序返回。若分数不合法，执行阶段抛出 `InputError`，批次不返回部分结果。
- 数值执行只在已规划状态上递推。前向消息按帧保存，训练的后向消息滚动更新。空白和重复标签复用共同图契约。稀疏占用保留状态 ID，输出梯度仍覆盖原词表维度，与稠密路径的数值语义相同。
- `cuelattice.timing` 对固定目标位置给出所有合法非空区间的条件对数概率。每条完整路径对该位置恰好贡献一个 `[start, stop)`。结果按起点再按结束点升序。起点、结束点和时长的联合筛选由同一分布求和，无合法区间时对数概率为负无穷。有效但极小的概率可继续在对数域中使用。完整区间分布可随时间轴二次增长，超过独立的 `interval_limit` 时整体拒绝。此接口使用上述稀疏规划与消息，并为该目标位置累积入边、驻留和出边的概率。

## 跨端双词位联合起点（`cuelattice.duet`）

- 教师端与学生端是同一录音时钟上的两个 `WorkerEnd`，按 `(recording_id, version)` 配对；两端各有帧分数（原始整数/浮点 logits，绝对值至多 1,000,000）、严格递增的整纳秒帧左端时间、同一稿件目标序列与各自的 `TimeWindow(position, start_ns, stop_ns)`。公共半开时间段 `ClockSegment [start_ns, stop_ns)` 覆盖全部有效帧左端；越界、非整纳秒或非递增左端在构造时抛 `InputError`。窗口与时间段均为半开，左端恰落内部下边界的帧是右侧首帧，归该窗。
- 两个查询词位以转写位置索引 `positions=(i,j)` 区分，允许同标签（图中 `2*position+1` 状态各自独立），轴顺序随调用顺序；生产计算按位置升序做带标记前向 DP：以较早词位的首入帧为坐标标签，在读出较晚词位首入事件时组装全部联合格 `(a,b)` 的对数质量，再乘以后向后缀；归一化常数为合法终态总质量。不生成路径清单，时间复杂度为格点乘以存活起点坐标数，输出为稀疏 `JointCell`（含帧轴与 `(time_a_ns, time_b_ns)` 共享格键）。
- 两端分布分别在各自合法对齐条件下归一化；跨端比较把帧格投影到纳秒时间对并按精确键合并。`KL(教师||学生)=Σ p_T(k) log(p_T(k)/p_S(k))` 用自然对数与 `fsum` 归约。教师在某键有正（对数域有限）质量而学生该键缺失即 `UnsupportedCell`，报告录音、版本与时间格；此时不发布 KL 与梯度。
- 学生梯度是批损失对学生**原始有效帧分数**的精确导数：以合并格 KL 对各学生帧格对数质量的伴随种子 `p_S(c)-t_c`（`t_c=p_T(key)·p_S(c)/P_S(key)`）反向穿过后缀后向表、带标记 DP 与词位首入所用的标量前向表，再经逐帧 log-softmax Jacobian 回到 logits；同类别状态的伴随先按类别聚合。教师分数不参与求导且不被修改；`WorkerEnd.padded_gradient` 与批 `padded_gradients` 对填充行补零，形状与原分数张量一致。
- 批次以 `plan_duet_batch`/`DuetBatchBuilder` 暴露 `BatchProgress`（总数、已配对、缺教师/缺学生键），缺配对可查看进度。`evaluate_duet_batch` 默认 `mean` 按录音等权（`sum` 为求和），单条 `DuetPairResult.kl/gradient` 保存每录音原值与未缩放梯度，批 `DuetBatchItem.gradient` 按 `1/N` 缩放。仅当清单齐备、两端均可解、且教师支撑被学生覆盖时 `DuetBatchResult.trainable` 为真并给出 `loss` 与 `gradient`；任一 `MissingPairBlocker`、`AlignmentBlocker(end=...)`、`SupportBlocker` 存在时 `loss/gradient` 为 `None`，本批不可训练、无可提交批梯度。输入形状/分数非法仍抛 `InputError`，不返回部分批结果。
- 重排两端输入顺序、切分不同长度子批时，按键归因且录音等权，联合质量、批损失与梯度分别与独立穷举/差分参考在 1e-10、1e-9、1e-7 内一致；`scripts/verify_duet.py` 为该能力的独立核对脚本，`python -B -m cuelattice duet_joint` 为有界演示。兼容别名模块包括 `cuelattice.cross`、`cuelattice.pairing`、`cuelattice.teacher_student`、`cuelattice.joint_pair`、`cuelattice.duet_batch`、`cuelattice.duet_pair`、`cuelattice.cross_timing` 与 `cuelattice.timing.pair`。

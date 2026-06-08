# 2026-06-08 PVR Benchmark 设计方案

## 1. 设计目标

本方案用于为当前项目建立一套可复现、可解释、可发表的 benchmark 设计，用来回答一个核心问题：

`Planning-Validation-Recovery Layer (PVR)` 作为一个独立的 agent 运行时增强层，是否能在多个智能体框架上稳定提升 GDPVal 任务表现。

这里要验证的重点不是“哪个框架天然更强”，而是以下两件事：

1. 在同一个框架内，加入 PVR 后是否比 baseline 更好。
2. 换到不同框架后，PVR 的增益是否还能保留。

因此，本 benchmark 的最终主张应当是：

- PVR 不是某个单一框架里的 prompt trick。
- PVR 是一个可以跨 runtime 迁移的执行控制层。
- PVR 改善的不只是最终分数，还包括状态对齐、错误恢复和执行稳定性。

## 2. 设计背景

当前项目的基础形态是：

- 以 Stirrup 作为主 agent runtime
- 以 GDPVal 作为外层任务评测壳
- 在 runtime 内加入 semantic-state、planner、extractor、auditor、纠偏 notice 等组件

此前日志分析已经暴露出几类核心问题：

1. 状态层更像事后监督层，而不是动作前约束层。
2. 工具已经得到结果，但结果不能稳定落到账本里。
3. `phase_status` 与真实执行进度存在脱节。
4. `env_state` 结构已存在，但没有成为强执行记忆。
5. 失败后的恢复仍偏“提醒式”，不是“阻断并重规划式”。

因此，后续把这套能力收敛为 `PVR` 是合理的。它相当于把当前零散的增强机制重组为一个明确的 runtime augmentation layer。

## 3. 研究问题

本 benchmark 建议围绕四个研究问题展开。

### RQ1

不同 agent runtime 在不加入 PVR 时，GDPVal 表现有何差异。

这回答的是框架底座差异，而不是你的方法贡献。

### RQ2

在同一个 runtime 内，加入 PVR 后是否带来稳定的分数提升。

这回答的是 PVR 的直接有效性。

### RQ3

PVR 的提升是否只在 Stirrup 上成立，还是在 LangGraph 和 OpenAI Agents SDK 上也成立。

这回答的是 PVR 的可迁移性与框架无关性。

### RQ4

PVR 改善的是最终分数，还是同时改善了状态落账、错误重复、恢复成功率等执行机制指标。

这回答的是机制解释，而不是只看结果分。

## 4. 核心假设

建议在文档和后续报告里明确写出以下假设。

### H1

在每个 runtime 内，`runtime + PVR` 的平均 GDPVal 分数高于对应 baseline。

### H2

PVR 的增益不应只表现为偶然的单题提分，而应表现为更高的任务成功率、更低的重复错误率和更高的状态对齐率。

### H3

即使不同 runtime 的原生 orchestration 风格不同，只要工具接口和任务约束被冻结，PVR 的主要收益仍然可以复现。

### H4

PVR 的收益主要来自执行控制改进，而不是仅来自更长 prompt、更多提示词或额外后处理。

## 5. 比较对象

benchmark 应当包含 6 组实验。

| 组别 | 含义 | 目的 |
|------|------|------|
| Stirrup baseline | 仅使用 Stirrup 原生 runtime 能力，不加入 PVR | 建立 Stirrup 基线 |
| Stirrup + PVR | 在 Stirrup 上接入统一 PVR | 验证同框架增益 |
| LangGraph baseline | 仅使用 LangGraph 原生图式 agent，不加入 PVR | 建立 LangGraph 基线 |
| LangGraph + PVR | 在 LangGraph 上接入统一 PVR | 验证跨框架迁移 |
| OpenAI Agents SDK baseline | 仅使用 Agents SDK 原生 agent，不加入 PVR | 建立 Agents SDK 基线 |
| OpenAI Agents SDK + PVR | 在 Agents SDK 上接入统一 PVR | 验证跨框架迁移 |

这 6 组里，真正决定你方法是否成立的主比较不是横向比三家 baseline 谁更高，而是三组纵向比较：

- `Stirrup baseline` vs `Stirrup + PVR`
- `LangGraph baseline` vs `LangGraph + PVR`
- `Agents SDK baseline` vs `Agents SDK + PVR`

横向比较只能作为辅助信息，用来说明不同 runtime 的底座差异。

## 6. 基本原则

为了让结论站得住，benchmark 必须遵守以下原则。

### 6.1 冻结评测壳

GDPVal 的以下部分在 6 组实验中都必须保持一致：

- 任务集合
- 输入文件下载与挂载方式
- 输出目录结构
- deliverable 收集方式
- grader 模型与 grader prompt
- score 聚合方式

### 6.2 冻结模型侧变量

以下变量必须尽量相同：

- 主模型型号
- temperature
- max output tokens
- 最大 turn 上限
- 是否启用工具调用
- finish 判定协议

如果某些 provider 无法完全对齐，也必须在报告里显式记录差异，并说明不对齐的原因。

### 6.3 冻结工具能力

所有框架都应尽量暴露同一组公共工具能力，建议只保留最小公共交集：

- 本地代码执行
- Web 检索或页面访问
- finish / submit 工具

如果某个 runtime 很难实现完全等价的 Web 能力，不要为某一框架额外增加专属工具，否则比较会失真。

### 6.4 冻结任务协议

所有组都必须使用同一份任务 prompt 包装原则：

- 相同的任务原文
- 相同的输入文件可见性
- 相同的输出要求
- 相同的终止标准

baseline 允许有框架必要的最小胶水提示词，但不允许通过额外手工 prompt engineering 把 baseline 训练成另一个系统。

## 7. PVR 的抽象边界

如果你希望最后证明的是“PVR 是一个模块”，那它必须先在设计上脱离 Stirrup 私有实现。

建议把 PVR 抽象成以下六个子模块。

### 7.1 Planning

职责：

- 将自然语言任务转换为结构化计划
- 明确 deliverables、phase、关键变量、风险点
- 产出后续 validation 和 recovery 可复用的任务骨架

输出标签建议包括：

- `deliverables`
- `phases`
- `planned_variables`
- `key_rules`
- `risk_flags`
- `turn_budget`

### 7.2 Observation

职责：

- 接收 assistant 输出、tool result、文件变化、finish 结果
- 把原始轨迹转成统一事件流
- 为状态写入与指标计算提供标准输入

输入事件建议包括：

- `assistant_message`
- `tool_call`
- `tool_result`
- `tool_error`
- `workspace_scan`
- `finish_attempt`
- `finish_result`

### 7.3 Validation

职责：

- 在动作执行前检查候选动作是否违反规则
- 判断当前动作是否与 phase / deliverable 对齐
- 在必要时阻断、重写或降级动作

这是 PVR 与当前 semantic-state 体系最重要的差异之一。它必须尽量前移到“动作前”，而不是仅在动作后写 notice。

输出标签建议包括：

- `allow`
- `rewrite`
- `block`
- `needs_replan`
- `rule_violation`
- `phase_misalignment`

### 7.4 Recovery

职责：

- 在失败后给出具体修复动作
- 记录已证伪路径，避免 agent 重走同类错误
- 必要时触发局部重规划

输出标签建议包括：

- `failure_class`
- `failed_path_signature`
- `repair_action`
- `fallback_strategy`
- `retry_allowed`
- `replan_required`

### 7.5 State Grounding

职责：

- 把工具结果、文档抽取结果和中间计算结果映射为标准化变量
- 解决“答案已经出现，但变量未落账”的问题
- 维护变量依赖、stale 传播和 phase 完成判定

输出标签建议包括：

- `data_fact`
- `intermediate_result`
- `task_constraint`
- `env_state`
- `state_source`
- `confidence`
- `stale`

### 7.6 Metrics Hook

职责：

- 统一收集每个 runtime 的过程指标
- 避免不同框架各记各的日志，最后无法对齐比较

输出标签建议包括：

- `task_success`
- `finish_validated`
- `turn_count`
- `token_usage`
- `tool_failure_count`
- `repeated_error_count`
- `state_grounding_hits`
- `phase_alignment_hits`

## 8. 运行时分层设计

为了做出可迁移 benchmark，建议把系统切成三层。

### 8.1 Framework Shell

这是不同 runtime 的私有层。

每个框架只负责：

- 驱动主对话循环
- 暴露工具调用接口
- 暴露中间事件
- 接收来自 PVR 的注入结果

这一层是唯一允许因框架而异的部分。

### 8.2 PVR Core

这是方法贡献层。

它应当尽量框架无关，只吃统一事件流，只吐统一控制信号，不直接依赖某个 runtime 的内部 message 类型。

### 8.3 Evaluation Harness

这是共同评测层。

它负责：

- 加载 GDPVal 任务
- 下载 reference files
- 建立 task working directory
- 运行 agent
- 收集 deliverables
- 调用 grader
- 汇总分数和过程指标

这层必须完全共享，否则就不是同一个 benchmark。

## 9. Baseline 定义

baseline 设计必须足够强，但不能偷偷包含 PVR 的核心贡献。

### 9.1 合法的 baseline 胶水

baseline 可以包含：

- 框架必要的系统提示词
- 标准工具注册
- 输入文件挂载
- 基础 finish 提交协议
- 必要的异常捕获与日志记录

### 9.2 不应出现在 baseline 里的能力

以下能力一旦出现，就已经属于 PVR，而不是 baseline：

- 显式 phase 规划
- planned variable 跟踪
- 动作前 validation gate
- 失败路径记忆
- 自动恢复策略生成
- 状态到账映射层
- phase 对齐审计

也就是说，baseline 可以是“能跑的 agent”，但不能是“已经半个 PVR 的 agent”。

## 10. 指标体系

benchmark 不应只看最终分数，而要分成结果指标、机制指标和成本指标三类。

### 10.1 结果指标

建议至少统计以下指标：

| 指标 | 含义 |
|------|------|
| `aggregate_score` | GDPVal 总分 |
| `normalized_score` | 归一化得分，便于跨子集比较 |
| `task_success_rate` | 有效完成任务的比例 |
| `finish_validation_rate` | finish 报告的输出中，真实存在且有效的比例 |
| `deliverable_completeness` | 交付物完整率 |

### 10.2 机制指标

这些指标才真正体现 PVR 是否解决了你当前系统暴露的问题。

| 指标 | 定义 | 想回答的问题 |
|------|------|--------------|
| `state_grounding_rate` | 工具或文档中已出现的关键结果，有多少被写成标准变量 | 是否解决了“算出来但没落账” |
| `phase_state_alignment_rate` | 真实已完成步骤与 phase 完成标记的一致率 | 是否解决 phase_status 脱节 |
| `repeated_error_rate` | 已经失败过的同类错误再次发生的比例 | 是否减少重复犯错 |
| `recovery_success_rate` | 发生错误后成功切换到可行路径的比例 | recovery 是否真有用 |
| `detour_rate` | 在首次接触核心交付物前消耗的无效 turn 比例 | 是否减少前期偏航 |
| `env_memory_hit_rate` | 后续动作是否正确利用已记录环境事实 | env_state 是否变成强记忆 |
| `rule_block_precision` | validation 阻断是否准确命中真正有害动作 | validation 是否过度或不足 |

### 10.3 成本指标

| 指标 | 含义 |
|------|------|
| `avg_turn_count` | 平均轮数 |
| `avg_token_usage` | 平均 token 消耗 |
| `avg_wall_clock_time` | 平均运行时长 |
| `tool_failure_per_task` | 每任务平均工具失败数 |
| `extra_control_overhead` | 加入 PVR 后增加的额外调用开销 |

## 11. 关键指标定义建议

为了避免后期争议，建议在 benchmark 启动前就写死几个关键口径。

### 11.1 State Grounding Rate

定义：

- 先为每个任务建立关键变量清单
- 再统计这些变量是否曾在工具结果或文档抽取中出现
- 最后统计其中有多少被写入标准状态账本

计算方式：

`已写入状态的关键变量数 / 已在轨迹中出现的关键变量数`

### 11.2 Phase-State Alignment Rate

定义：

- 以人工或规则标注的“真实已完成步骤”为参照
- 比较状态系统里 phase 完成标记是否一致

计算方式：

`状态正确反映的步骤数 / 真实已完成步骤数`

### 11.3 Repeated Error Rate

定义：

- 将错误按 failure signature 聚类
- 如果同一任务中同一类错误第二次及以上再次出现，计为重复错误

计算方式：

`重复错误次数 / 总错误次数`

### 11.4 Recovery Success Rate

定义：

- 某次失败后，若系统在后续有限 turn 内成功切换到新路径并恢复主线，则记为恢复成功

计算方式：

`恢复成功次数 / 触发恢复次数`

## 12. 数据集切分策略

不建议一开始就直接拿整套数据做方法结论。建议分三层。

### 12.1 开发集

用途：

- 对齐接口
- 调试 adapter
- 修日志
- 修指标采集

建议规模：

- 10 个任务

这一层不能用于最终主结论。

### 12.2 对比集

用途：

- 做 6 组主要 benchmark
- 用于论文和报告里的主表格

建议规模：

- 30 到 50 个任务

建议按以下维度分层抽样：

- 低分任务
- 中分任务
- 高分任务
- 文档抽取密集任务
- 计算密集任务
- 多交付物任务
- 环境交互密集任务

### 12.3 全量审计集

用途：

- 验证外部有效性
- 检查 PVR 是否只在小样本上有效

建议规模：

- 全部可运行任务

如果成本过高，可以只在最强的两组上跑全量审计，例如：

- `Stirrup baseline`
- `Stirrup + PVR`

但如果资源允许，最好对 6 组都给出同分布子集结果，再额外给出 1 到 2 组的全量审计。

## 13. 重复实验策略

由于 LLM API 在实际运行中可能存在非确定性，建议不要只跑单次。

### 建议方案

- 开发集：每组 1 次
- 对比集：每组至少 3 次
- 全量审计集：每组 1 次，必要时对关键组补跑第 2 次

最终报告建议同时给出：

- mean
- std
- min / max
- 相对 baseline 的 delta

如果后续样本量足够，还可以补：

- bootstrap confidence interval
- paired task-level delta 分布

## 14. 结果解释顺序

为了避免报告写成“谁分更高”的跑分展示，建议固定解释顺序。

### 第一层

先看同框架增益：

- `Stirrup + PVR` 相对 `Stirrup baseline`
- `LangGraph + PVR` 相对 `LangGraph baseline`
- `Agents SDK + PVR` 相对 `Agents SDK baseline`

这是主结论。

### 第二层

再看跨框架迁移：

- PVR 的增益是否在三家中方向一致
- 哪家提升更大
- 哪家的 overhead 更高

这是方法泛化结论。

### 第三层

最后才看 baseline 本身谁更高。

这是底座差异，不应盖过方法贡献。

## 15. 成功判据

建议预先定义“什么算 benchmark 成功”，否则后续容易变成事后解释。

### 最低成功标准

满足以下条件即可认为 PVR 方向成立：

1. 在至少 2 个 runtime 上，`+PVR` 的平均分高于 baseline。
2. 在至少 2 个 runtime 上，`repeated_error_rate` 明显下降。
3. 在至少 2 个 runtime 上，`state_grounding_rate` 和 `phase_state_alignment_rate` 同时上升。
4. 成本指标上虽有增加，但没有出现不可接受的数量级膨胀。

### 更强成功标准

如果满足以下条件，可以更强地主张 PVR 是可迁移的增强层：

1. 三个 runtime 上全部出现正向分数增益。
2. 三个 runtime 上都出现重复错误率下降。
3. PVR 的主要收益来源可以用机制指标解释，而不只是最终分数波动。

## 16. 失败判据

为了保证方案严谨，也应预先写明失败条件。

出现以下任一情况时，应认为当前版本的 PVR 设计不成立或至少证据不足：

1. 只有 Stirrup 上提分，而另外两个 runtime 无法复现。
2. 分数提升伴随极大 token 成本或极大时延，难以实际使用。
3. `state_grounding_rate` 没有改善，但分数略升，说明方法贡献不可解释。
4. validation 经常误阻断正确动作，导致 `detour_rate` 反而升高。
5. recovery 只是重复提示，没有真实降低重复错误。

## 17. 适配实施路线

建议按以下顺序推进，而不是三条线同时开工。

### Phase 0

冻结当前 Stirrup 评测壳。

输出：

- 稳定的 GDPVal 统一评测入口
- 统一日志 schema
- 统一 task-level result schema

### Phase 1

把当前 Stirrup 内已有增强能力收敛成 `PVR core` 的概念边界。

输出：

- planning 接口
- observation 接口
- validation 接口
- recovery 接口
- state grounding 接口
- metrics 接口

### Phase 2

先完成 `Stirrup baseline` 与 `Stirrup + PVR`。

原因：

- 这是你当前最熟的底座
- 也是最容易先验证机制指标的地方

### Phase 3

实现 `LangGraph baseline` 与 `LangGraph + PVR`。

优先选择 LangGraph 的原因是：

- 图结构天然适合表达 planning、branching、recovery
- 更容易把 validation 和 recovery 设计成显式节点

### Phase 4

实现 `OpenAI Agents SDK baseline` 与 `OpenAI Agents SDK + PVR`。

这一组更像工业对照组，能证明 PVR 不只适配研究型 runtime。

### Phase 5

统一跑 6 组 benchmark，产出主表、机制指标表和 case study。

## 18. Case Study 要求

为了让 benchmark 不只是数字表，建议每组至少保留若干定性案例。

重点挑以下类型：

- baseline 重复犯路径错误，而 PVR 成功阻断
- baseline 算出答案但未落账，而 PVR 成功 grounding
- baseline finish 时报错，而 PVR 成功恢复并交付
- baseline phase 漂移，而 PVR 保持对齐

这些 case study 应当直接服务于你此前日志分析中发现的架构问题。

## 19. 最终报告结构建议

最终论文、技术报告或答辩材料建议按以下结构组织。

1. 问题定义
2. 当前 agent runtime 的架构缺陷
3. PVR 的模块化设计
4. Benchmark 设置
5. 主结果表
6. 机制指标表
7. 成本与开销表
8. 典型案例分析
9. 失败案例分析
10. 局限性与下一步工作

## 20. 本方案的关键结论

这个 benchmark 的正确主线不是：

- “Stirrup、LangGraph、Agents SDK 谁最强”

而是：

- “PVR 作为一个框架无关的 Planning-Validation-Recovery 增强层，是否能在多个 runtime 上提升 GDPVal 表现，并系统性改善长程 agent 的状态对齐、错误恢复与执行稳定性”

如果后续实现严格遵守这个设计，你最终能证明的就不是“我在 Stirrup 上做了一堆改动”，而是“我提出了一个可迁移的 agent runtime enhancement layer，并通过多框架 benchmark 证明它有效”。

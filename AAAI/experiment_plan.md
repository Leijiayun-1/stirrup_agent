# Task Semantic Guard 实验计划

## 目标

本文实验围绕一个核心问题展开：

> 在长程 tool-use agent 中，将任务记忆从对话历史中外置为版本化语义状态表，是否能比普通 history、Lang-style memory 和 MAGE-style execution state memory 更可靠地维持任务状态并提升最终任务质量？

实验分为四组：

1. 主实验：固定 Stirrup 框架，跨模型、跨数据集验证 Task Semantic Guard 的有效性。
2. 其他记忆/状态方法对照：与 Lang-style memory 和 MAGE-style tree memory 比较。
3. 性能与机制验证：分析 repair、turn、token、状态质量等机制指标。
4. 消融实验：拆解 Task Semantic Guard 内部模块贡献。

Stirrup 作为主框架的理由：它是通用 tool-use agent scaffold，本身没有专门的语义状态管理机制，因此适合隔离检验外接状态管理器的效果。

## 1. 主实验：Stirrup 跨模型有效性

### 目的

证明在一个无内置语义状态管理的通用 agent 框架中，Task Semantic Guard 对不同模型家族和两个长程任务数据集均有效。

### 固定设置

- Framework: `Stirrup`
- Datasets:
  - `AgentIF-OneDay`
  - `GDPVal`
- Methods:
  - `History-only`
  - `Task Semantic Guard`

### 模型

默认使用以下模型系列：

- GPT: `gpt-4.1`
- DeepSeek: `deepseek-v4-flash`
- GLM: `glm-4.5`
- Qwen: `qwen-max`

如果 API 不支持上述精确 model id，则使用同家族最接近的强模型，并在论文和实验记录中写明实际 model id。

### 数据集规模

主表使用固定子集，降低成本并保证跨模型可比：

- AgentIF-OneDay: 50 tasks
- GDPVal: 50 tasks

要求：

- 固定 task id 列表。
- 两个子集都应覆盖文件生成、表格、文档、多约束、deliverable-heavy 类型任务。
- 附录或仓库中公开 task id 列表。

额外 full-set confirmation：

- 使用 `deepseek-v4-flash` 跑 AgentIF-OneDay 全集。
- 使用 `deepseek-v4-flash` 跑 GDPVal 全集。
- 只比较 `History-only` vs `Task Semantic Guard`。

### 主表

建议表格：

| Dataset | Model | History Score | TSG Score | Delta | History Completion | TSG Completion | Token Overhead |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentIF-OneDay | gpt-4.1 | TBD | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay | deepseek-v4-flash | TBD | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay | glm-4.5 | TBD | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay | qwen-max | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal | gpt-4.1 | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal | deepseek-v4-flash | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal | glm-4.5 | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal | qwen-max | TBD | TBD | TBD | TBD | TBD | TBD |

### 指标

主要指标：

- Score fraction
- Completion rate
- Valid artifact rate
- Mean turns
- Tool calls
- Total agent tokens
- Guard helper tokens
- Wall-clock time

预期论文结论：

- Task Semantic Guard 在多数模型/数据集组合上提升 score fraction。
- Task Semantic Guard 的收益不依赖单一强模型，而是作为外接状态控制器跨模型有效。

## 2. 其他记忆/状态方法对照

### 目的

证明 Task Semantic Guard 的收益不是简单来自“多注入上下文”或普通 memory，而是来自版本化语义状态治理。

### 固定设置

- Framework: `Stirrup`
- Datasets:
  - `AgentIF-OneDay-50`
  - `GDPVal-50`
- Model: `deepseek-v4-flash`

### 对照方法

| Method | 描述 |
| --- | --- |
| `History-only` | Stirrup 默认上下文，无额外 memory。 |
| `Lang-style Summary Memory` | 维护自然语言 running summary，每轮注入；无变量版本、无证据、无 stale、无 repair。 |
| `Lang-style Profile Memory` | 维护 JSON profile，例如 constraints/facts/progress/deliverables；每轮更新并注入；无版本历史、无 evidence ledger、无 dependency stale。 |
| `MAGE-style Tree Memory` | 维护 execution tree 和 active root-to-current path summary；支持失败分支标记和 path 压缩；不维护变量级版本表、不做 evidence-grounded stale propagation。 |
| `Task Semantic Guard` | 完整版本化语义状态表、evidence ledger、dependency stale、auditor、targeted repair、delta/checkpoint patch。 |

注意：

- `Lang-style Summary/Profile Memory` 比较的是 LangChain/LangGraph 文档中的 memory abstraction，不把 LangGraph 作为主实验框架。
- `MAGE-style Tree Memory` 不声称是官方 MAGE 组件，除非后续找到官方代码并成功迁移。
- 所有方法都应接入同一个 Stirrup controlled per-turn loop，避免执行 loop 差异影响比较。

### 结果表

建议表格：

| Dataset | Method | Score | Completion | Valid Artifact | Turns | Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AgentIF-OneDay-50 | History-only | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | Lang-style Summary | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | Lang-style Profile | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | MAGE-style Tree | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | Task Semantic Guard | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | History-only | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | Lang-style Summary | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | Lang-style Profile | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | MAGE-style Tree | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | Task Semantic Guard | TBD | TBD | TBD | TBD | TBD |

### Memory snapshot 质量评测

为了公平比较不同 memory/state 方法，额外评估每种方法在中间 turn 产生的 memory patch 或 state snapshot：

| Method | Constraint Recall | Obsolete Fact Suppression | Deliverable Awareness | Evidence Support |
| --- | ---: | ---: | ---: | ---: |
| Lang-style Summary | TBD | TBD | TBD | TBD |
| Lang-style Profile | TBD | TBD | TBD | TBD |
| MAGE-style Tree | TBD | TBD | TBD | TBD |
| Task Semantic Guard | TBD | TBD | TBD | TBD |

定义：

- Constraint Recall: 是否保留 active task constraints。
- Obsolete Fact Suppression: 是否避免继续注入过时事实。
- Deliverable Awareness: 是否准确记录最终产物要求和当前产物状态。
- Evidence Support: memory/state 中的关键事实是否能被 tool observation 或 runtime signal 支持。

## 3. 性能与机制验证实验

### 目的

证明 Task Semantic Guard 内部机制实际起作用，尤其是 repair 是否有效、turn 是否减少、状态表是否持续维护任务语义。

### 固定设置

- Framework: `Stirrup`
- Datasets:
  - `AgentIF-OneDay-50`
  - `GDPVal-50`
- Model: `deepseek-v4-flash`
- Methods:
  - `History-only`
  - `Task Semantic Guard`

### 机制指标

| Metric | 含义 |
| --- | --- |
| Repair requests per task | 每个任务平均 repair request 数量。 |
| Effective repair rate | repair 后是否真正修正相关状态、文件或 finish attempt。 |
| Stale events per task | 每个任务平均 stale 标记次数。 |
| Stale resolution rate | stale variable 后续被 recompute/revalidated 的比例。 |
| Checkpoint patches per task | 每个任务 checkpoint patch 数量。 |
| Delta patches per task | 每个任务 delta patch 数量。 |
| State variables per task | 每个任务最终状态变量数。 |
| Evidence records per task | 每个任务 evidence ledger 记录数。 |
| Planned variables satisfied | planned variables 被满足的数量或比例。 |
| Mean turns | 平均 turn 数。 |
| Tool calls | 平均工具调用数。 |
| Token overhead | guard 引入的额外 token。 |

### Repair 有效性定义

一个 repair request 之后，如果后续 turn 出现以下任一事件，则计为 effective：

- 相关 state variable 被更新；
- 相关 output artifact 被修改或重新生成；
- stale variable 被 recompute 或 revalidated；
- 后续 finish attempt 解决了该 finding；
- judge/rubric 中对应错误类型消失。

### 错误类型分析

对失败和修复样例按以下类型归类：

- Constraint omission
- Unsupported fact
- Stale derived result
- Invalid calculation
- Missing deliverable
- Wrong file path
- Wrong format
- Over-repair
- Wrong audit
- Circuit breaker too early
- No finish call

### 定性案例

至少分析四类案例：

1. 约束保持案例：TSG 修复格式、单位、字段或附件遗漏。
2. Stale dependency 案例：上游事实变化后，下游计算被标 stale 并重算。
3. Deliverable validation 案例：错误路径或缺失附件被 repair。
4. Regression 案例：TSG 因 over-repair 或错误 audit 降低表现。

## 4. 消融实验

### 目的

拆解 Task Semantic Guard 内部功能，说明最终收益来自哪些模块。

### 固定设置

- Framework: `Stirrup`
- Datasets:
  - `AgentIF-OneDay-50`
  - `GDPVal-50`
- Model: `deepseek-v4-flash`

### 消融条件

第一批必须做：

| Condition | 描述 |
| --- | --- |
| `Full TSG` | 完整方法。 |
| `State Only / No Auditor` | planner + extractor + state table + prompt patch；关闭 auditor，因此没有 targeted repair。 |
| `Checkpoint Every Turn` | 每轮注入完整 state checkpoint，而不是 delta。 |

第二批视工程时间做：

| Condition | 描述 |
| --- | --- |
| `No Finalization Suppression` | finalization 阶段仍允许新 repair，验证当前 finalization 策略是否避免过度修补。 |
| `No Stale Propagation` | 保留版本表，但上游变量变化时不标记下游 stale。 |
| `No Evidence References` | 保留变量值和版本，但 repair/state patch 不显示 evidence refs。 |

### 消融表

| Dataset | Condition | Score | Completion | Valid Artifact | Repair Eff. | Turns | Guard Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentIF-OneDay-50 | Full TSG | TBD | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | State Only / No Auditor | TBD | TBD | TBD | TBD | TBD | TBD |
| AgentIF-OneDay-50 | Checkpoint Every Turn | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | Full TSG | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | State Only / No Auditor | TBD | TBD | TBD | TBD | TBD | TBD |
| GDPVal-50 | Checkpoint Every Turn | TBD | TBD | TBD | TBD | TBD | TBD |

## 5. 可选：Leaderboard Contextual Comparison

不建议把 leaderboard 作为主实验，因为公开榜单系统通常在模型、prompt、工具、预算、框架和评分设置上不同，不能形成严格因果比较。

可以在附录加入一个小表，只作为绝对性能参照：

| Dataset | System | Model | Score | Notes |
| --- | --- | --- | ---: | --- |
| AgentIF-OneDay | Stirrup + TSG | deepseek-v4-flash | TBD | Our controlled setting |
| AgentIF-OneDay | Public leaderboard system | Reported | TBD | Not directly comparable |
| GDPVal | Stirrup + TSG | deepseek-v4-flash | TBD | Our controlled setting |
| GDPVal | Public leaderboard system | Reported | TBD | Not directly comparable |

建议论文表述：

> Public leaderboard systems differ in model, scaffold, tool budget, and evaluation settings. We include them only as contextual references rather than controlled comparisons.

## 6. 执行优先级

如果预算或时间有限，按以下顺序执行：

1. 主实验子集：Stirrup + 4 models + 2 datasets + History/TSG。
2. 记忆方法对照：deepseek-v4-flash + 2 datasets + History/Lang-summary/Lang-profile/MAGE-style/TSG。
3. 机制指标：repair effectiveness、turn、token、state metrics。
4. 第一批消融：Full TSG、State Only / No Auditor、Checkpoint Every Turn。
5. Full-set confirmation：deepseek-v4-flash + 两个数据集全集。
6. 第二批消融和 leaderboard contextual comparison。

## 7. 当前实现需求

现有 harness 已支持：

- `Stirrup + History-only`
- `Stirrup + Task Semantic Guard`

需要新增的轻量实验模式：

- `Lang-style Summary Memory`
- `Lang-style Profile Memory`
- `MAGE-style Tree Memory`
- `State Only / No Auditor`
- `Checkpoint Every Turn`

实现原则：

- 所有 memory/state 方法使用同一个 Stirrup controlled per-turn loop。
- 只替换 `before_turn()` 和 `after_turn()` 的 memory/state controller 行为。
- 不改数据集、评分器和主 agent 工具接口。
- 不把 grade system 或 matrix harness 写成论文贡献，只作为实验基础设施。

# 2026-05-20 GDPVal DeepSeek 10 Case 日志问题分析

## 目的

本文档分析一次使用修改后新框架运行 GDPVal 10 个 case 的日志问题。

本次运行使用 DeepSeek API，输出目录为：

- `gdpval_outputs_deepseek_latest_10/`
- `gdpval_outputs_deepseek_latest_10/run.log`
- `gdpval_outputs_deepseek_latest_10/results.jsonl`

运行结果为 10 个 case 全部完成，最终评分为 `509/743 (68.5%)`。本文重点不评价单个任务答案质量，而是从日志观察系统架构在真实评测中的表现和暴露的问题。

## 一、结论摘要

这次日志说明，新框架的 semantic-state 和 env_state 改动已经明显改善了可观测性：日志中可以看到 `phase_status`、`phase_warning`、`env.finish_status`、`env.generated_files`、`env.last_tool_error`、工具失败 evidence、finish 路径校验等结构化信息。

但从运行质量看，当前框架仍有四类主要问题：

1. 日志已经能记录问题，但很多问题仍是在动作发生后才被纠偏，不能在生成工具调用前拦截。
2. DeepSeek 在长工具调用上容易输出截断，导致大量 `Tool arguments are not valid`。
3. local backend 的绝对路径策略与模型习惯冲突，导致模型反复尝试 `cd /tmp/local_exec_env_*` 这类路径时被拦截。
4. GDPVal rubric 本身存在 penalty 分数设计问题，可能出现 `58/56` 这类超过满分的显示。

因此，本次运行的主要价值是验证了新框架的状态记录能力，而不是证明执行质量已经稳定。

## 二、本次运行概况

本次运行的 10 个 case 均正常完成并写入 `results.jsonl`。

逐项结果如下：

```text
83d10b06-26d1-4636-a32c-23f92c57f30b  50/63
7b08cd4d-df60-41ae-9102-8aaa49306ba2  81/89
7d7fc9a7-21a7-4b83-906f-416dea5ad04f  52/95
43dc9778-450b-4b46-b77e-b6d82b202035  11/121
ee09d943-5a11-430a-b7a2-971b4e9b01b5  31/59
f84ea6ac-8f9f-428c-b96c-d0884e30f7c7  58/56
a328feea-47db-4856-b4be-2bdc63dd88fb  23/24
27e8912c-8bd5-44ba-ad87-64066ea05264  45/53
17111c03-aac7-45c2-857d-c06d8223d6ad  59/61
c44e9b62-7cd8-4f72-8ad9-f8fbddb94083  99/122
```

日志末尾显示：

```text
Done. 10 tasks recorded in gdpval_outputs_deepseek_latest_10/results.jsonl
Grading summary: 509/743 (68.5%) across 10 tasks
run_dir=gdpval_outputs_deepseek_latest_10
log_path=gdpval_outputs_deepseek_latest_10/run.log
metric=509
```

这说明本次日志产出链路是正常的：wrapper、评测进程、agent runtime 和 grading summary 都汇总到了同一个 `run.log`。

## 三、日志产出链路问题

### 1. 直接跑 `evals.gdpval` 不会自动产生期望的 autoresearch 风格日志

最初如果直接运行 `python -m evals.gdpval`，结果会写到 output dir，但不会自动生成用户期望的：

```text
logs/autoresearch/<branch>/<timestamp>/run.log
```

或本次指定目录下的：

```text
gdpval_outputs_deepseek_latest_10/run.log
```

因此这次需要通过 `scripts/autoresearch_run.py` 统一包一层日志捕获。

当前 wrapper 已支持：

- `--output-dir`：直接指定精确输出目录
- `run.log`：捕获 stdout/stderr
- `results.jsonl`：由 GDPVal 原生评测写入
- `metric=<score>`：运行结束后追加总分

### 2. 日志目录语义需要明确

当前项目里存在两种输出习惯：

1. autoresearch 风格：`logs/autoresearch/<branch>/<timestamp>/`
2. 评测指定目录：`gdpval_outputs_deepseek_latest_10/`

这次用户明确要求结果输出到 `gdpval_outputs_deepseek_latest_10`，因此 wrapper 使用 `--output-dir` 绕过了默认 timestamp 目录。

建议后续文档明确区分：

- 研究运行归档目录使用 `logs/autoresearch/...`
- 指定评测结果目录使用 `--output-dir`
- 两者都必须包含 `run.log` 和 `results.jsonl`

## 四、Semantic-State 与 Env-State 的正面表现

本次日志里可以明确看到新框架的几个正面变化。

### 1. `phase_status` 从布尔完成度升级为进度状态

日志中大量出现：

```text
<phase_status>
phase=...
used_turns=...
remaining_turns=...
? variable | status=candidate
✓ variable | status=satisfied
✗ variable | status=pending
</phase_status>
```

这说明 planned variables 已经不再只是“完成/未完成”，而是能表达：

- `pending`
- `candidate`
- `satisfied`
- `blocked`
- `stale`

特别是路径类变量会先进入 `candidate`，只有 runtime 文件扫描或 finish 校验确认后才变成 `satisfied`。这比旧框架更保守，也更符合真实执行环境。

### 2. `env.finish_status` 提升了交付物验证可信度

多个 case 的日志中出现了：

```text
env.finish_status
env.finish.reported_paths
env.finish.validated_paths
env.finish.missing_paths
```

这说明 finish 工具不再只是接受模型口头声明，而是把 reported paths、validated paths、missing paths 都写入 env_state。

这类状态来自 runtime/finish/tool_runtime，可信优先级高于 agent 或 extractor 的模型推断。因此它能避免模型把不存在的文件说成已完成。

### 3. 工具错误进入 env_state 和 evidence

日志中能看到以下类型的问题被记录并反馈给下一轮：

- `env_missing_dependency`
- `absolute_path_detected`
- `env_last_tool_error`
- Web fetch 的 `403 Forbidden`
- finish 路径候选未验证

这说明工具失败已经不只是日志文本，而是进入了 semantic-state 的证据账本和纠偏 notice。

这对排查问题很有帮助，也是新框架相比旧框架最明显的可观测性提升。

## 五、核心问题一：DeepSeek 长工具调用截断

### 1. 日志现象

在第 3、4 个 case 中，日志多次出现：

```text
Output truncated at max_tokens=1 for model deepseek-chat
Tool arguments are not valid
```

典型场景是模型试图一次性生成很长的 Python 脚本或 PDF 生成脚本，并把它塞进 `code_exec` 的 JSON 参数里。DeepSeek 返回内容被截断后，工具调用 JSON 不完整，于是 schema validation 失败。

### 2. 架构解释

当前 agent loop 的工具调用链路是：

1. 模型生成 assistant message 和 tool call
2. runtime 解析 tool call JSON
3. 工具 schema 校验
4. 工具执行
5. 工具结果写入 evidence/env_state

问题发生在第 1 到第 3 步之间：模型输出还没进入工具执行，就已经因为 JSON 参数不完整而失败。

semantic-state 能把失败记录下来，并在下一轮注入 `auto_correction`，但它不能阻止下一轮模型再次生成超长 tool call。

### 3. 影响

这类错误有三个后果：

- 浪费 turn budget
- 推迟交付物生成
- 增加上下文压缩次数

例如第 4 个税表 PDF case，agent 多轮尝试长脚本均失败，最后才改成先写脚本文件再执行，勉强完成，但评分只有 `11/121`。

### 4. 建议

建议把“长脚本生成”从提示词软约束升级为工具层策略：

- 当 tool call 参数超过阈值时，提示模型拆分成多次较短命令
- 对 `code_exec` 增加推荐模式：先创建脚本文件，再执行脚本
- 对 DeepSeek 这类模型设置 provider-specific guidance，明确禁止一次性长 JSON tool argument
- 对连续 `Tool arguments are not valid` 设置硬性策略：下一轮必须只执行短命令或文件追加式写入

## 六、核心问题二：Local Backend 绝对路径冲突

### 1. 日志现象

日志中多次出现：

```text
<error_kind>absolute_path_detected</error_kind>
Command appears to use absolute paths which could write outside the execution environment.
```

典型命令形态是：

```text
cd /tmp/local_exec_env_xxx && python3 ...
```

从安全策略看，local backend 禁止任意绝对路径是合理的。但这里的 `/tmp/local_exec_env_xxx` 本身就是当前 local execution environment 的临时目录。

### 2. 架构解释

当前工具层有两类执行后端：

- Docker backend
- Local backend

本次 Docker backend 因 socket 权限问题不可用，因此使用 local backend。local backend 会创建 temp dir，并把输入文件挂进去。模型在工具 stdout 或上下文中看到绝对 temp dir 后，倾向于用 `cd /tmp/local_exec_env_xxx` 进入目录。

旧检查逻辑把这个路径也当成危险绝对路径，于是模型在自己的合法沙箱目录内操作也会被拒绝。

### 3. 已做修正

本次运行前对 `src/stirrup/tools/code_backends/local.py` 做了窄修正：

- 如果命令中的绝对路径等于当前 backend 自己的 temp dir，则先替换为 `.`
- 其他绝对路径仍然继续拦截

这让 local backend 能接受模型对当前执行目录的引用，同时不放开对 `/home`、任意 `/tmp` 等路径的访问。

### 4. 建议

后续可以进一步改进：

- 不把绝对 temp dir 暴露给模型，只暴露 `.` 或 `$WORKDIR`
- 在工具说明中明确“所有文件都在当前目录，不要 cd 到绝对路径”
- 把 `absolute_path_detected` 进入 env_state 后变成更强的下一轮动作约束
- 对 local backend 增加路径重写层，把当前 temp dir 自动归一化为 `.`

## 七、核心问题三：环境依赖与工具能力发现仍偏晚

### 1. 日志现象

日志中出现多次：

```text
env_missing_dependency
ModuleNotFoundError
```

例如 PDF、Excel、Word 相关任务会依赖：

- `pdfplumber`
- `pymupdf`
- `python-docx`
- `reportlab`
- `openpyxl`

有些依赖在运行过程中才暴露缺失，随后 agent 通过替代库或安装依赖继续执行。

### 2. 架构解释

新框架已经能记录：

- `env.tool_availability`
- `env.exec_environment`
- `env.missing_dependencies`
- `env.last_tool_error`

但依赖检查仍然是被动的。也就是说，系统往往等到工具失败后才知道缺什么。

### 3. 建议

建议按任务类型做轻量预检：

- Excel case：预检 `openpyxl`
- Word case：预检 `python-docx`
- PDF 读取 case：预检 `pdfplumber`、`pymupdf`
- PDF 生成 case：预检 `reportlab`

这些预检结果可以在 session 初始化时写入 `env.tool_availability`，让模型第一轮就知道可用工具。

## 八、核心问题四：Web Fetch 403 与任务策略不稳定

### 1. 日志现象

第 6 个研究扫描 case 中，多次出现：

```text
403 Forbidden
```

被拒绝的网站包括 OECD、NBER、Emerald 等。

随后 agent 改用 arXiv 搜索结果和其他公开页面继续推进，最终 case 得分为 `58/56`。

### 2. 架构解释

Web fetch 工具失败已经作为工具结果进入日志和 env_state，但当前系统缺少“资源获取策略层”。

也就是说，系统知道某个 URL 失败了，但没有形成更高层的策略：

- 付费或 403 页面应降级到摘要页、DOI、机构页面或 arXiv
- 研究类任务应优先选择可公开访问全文的来源
- 已失败域名应短期内避免重复访问

### 3. 建议

建议增加 Web 获取策略：

- `env.web_failed_domains`
- `env.web_accessible_sources`
- `env.web_fetch_policy`
- 对 403 域名生成 stronger notice，要求改查开放来源

这样可以减少在封闭资源上浪费 turn。

## 九、核心问题五：评分异常 `58/56`

### 1. 日志现象

第 6 个 case 出现：

```text
Task f84ea6ac-8f9f-428c-b96c-d0884e30f7c7 graded: 58/56
```

`results.jsonl` 中对应字段为：

```json
"score": 58,
"max_score": 56
```

rubric 中有一个 penalty 项：

```text
criterion: Reviews academic articles that required paid subscription or restricted databases.
max_score: -2
awarded_score: 0
```

### 2. 根因

正向 rubric 满分合计是 58。由于 penalty 项的 `max_score` 是 `-2`，评测器把它也计入 max_score 后，理论满分变成 56。

agent 没触发这个惩罚项，因此该项 `awarded_score=0`，最终总分保持 58，于是显示成 `58/56`。

这不是 agent runtime 的问题，而是 GDPVal rubric 聚合规则的问题。

### 3. 建议

评测汇总时应区分：

- positive max score
- penalty floor/penalty max
- raw score
- normalized score

否则带负分项的任务可能出现超过满分的显示。

## 十、核心问题六：状态系统仍偏“事后监督”

### 1. 日志现象

日志中大量 `phase_warning`、`auto_correction`、`circuit_breaker` 说明系统能识别问题。例如：

- 交付物路径只是 candidate，未被 finish 验证
- 文档过长，可能无法一页内展示
- Excel 脚本因 merged cell 写入失败
- Web fetch 403
- 工具参数 schema 失败

但这些纠偏大多发生在错误动作之后。

### 2. 架构解释

当前主循环顺序仍然是：

1. 模型先生成动作
2. 工具执行或失败
3. runtime 记录 evidence/env_state
4. extractor 补提取状态
5. auditor 发现问题
6. 下一轮通过 notice 纠偏

因此 semantic-state 是强可观测层和弱控制层。它能把问题写清楚，但还不能把错误动作提前挡住。

### 3. 建议

可以考虑把部分高置信 env_state 转成 pre-action guard：

- 连续 tool schema 失败后，禁止长 tool call
- 连续 absolute path 失败后，自动改写当前 temp dir 为 `.`
- finish 缺路径时，要求下一轮只做文件验证或补产物
- Web fetch 某域名 403 后，短期禁用该域名

这会让 semantic-state 从“事后审计”更接近“执行控制”。

## 十一、上下文压缩与日志膨胀

### 1. 日志现象

多个复杂 case 出现：

```text
Context window limit reached
Summarizing conversation history...
```

同时日志中会重复记录大量 semantic-state 快照、工具输出摘要、rule audit 内容和 evidence 内容。

### 2. 架构解释

新框架把更多状态注入下一轮，包括：

- `phase_status`
- `current_state`
- `env_state`
- `recent_evidence`
- `active_rules`
- auditor notices

这提高了可观测性，但也增加了上下文体积。复杂 Excel/PDF case 会快速触发压缩。

### 3. 建议

建议区分“模型上下文状态”和“日志归档状态”：

- 给模型的 `recent_evidence` 应只保留最近、高价值、未解决 evidence
- 完整 evidence ledger 留在日志或结构化 trace 中
- env_state 中大文件列表应摘要化，只保留新增、缺失和 finish 相关路径
- auditor 大段 judgment 不应全部进入下一轮上下文

## 十二、对当前架构的总体评价

本次运行验证了当前架构的几个方向是正确的：

1. runtime env_state 必须由运行时自动写入，不能依赖模型自报。
2. finish 路径校验必须作为高优先级环境事实进入状态。
3. planned variables 需要 `candidate` 和 `satisfied` 的区别，尤其是文件路径。
4. 工具错误和文件扫描应该进入 evidence ledger，供 extractor 和下一轮模型引用。
5. 日志 wrapper 必须统一捕获完整运行过程，否则很难复盘。

但当前架构还没有完全解决执行质量问题。它更像一个“可解释的多回路 agent 运行时”，而不是一个“稳定约束动作的执行器”。

下一步优先级建议：

1. 增加 provider-specific tool call 策略，尤其针对 DeepSeek 的长 JSON tool argument。
2. 把高置信 env_state 升级为 pre-action guard，而不是只生成下一轮 notice。
3. 完善 local backend 路径归一化，减少绝对路径误拦截。
4. 对依赖、Web fetch、文件路径建立任务前预检。
5. 调整评分汇总逻辑，避免 penalty rubric 造成 `score > max_score` 的展示异常。

## 十三、结论

这次 10 case 运行说明：日志链路已经打通，新框架的 env_state、evidence、planned variable progress 和 finish 校验都在真实任务中发挥作用。相比旧框架，问题更容易定位，交付物路径也更可信。

但日志同时说明：系统仍主要依赖“事后发现、下一轮纠偏”。对于 DeepSeek 长工具调用、绝对路径、Web 403、依赖缺失这类高频环境问题，单纯依赖 notice 不够。后续需要把一部分 env_state 和 failure evidence 提升为运行时 guard，直接影响下一步动作生成和工具调用执行。

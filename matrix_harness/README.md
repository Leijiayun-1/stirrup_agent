# Matrix Harness

统一实验入口；论文主对比在 Stirrup 上支持 5 个 guard 条件：

```text
datasets:   agentifoneday | gdpval
framework:  stirrup
guard:      off | plan_solve | reflexion | critic | semantic
```

当前已经实现并验证：

```text
agentifoneday + stirrup + guard off/plan_solve/reflexion/critic/semantic
gdpval        + stirrup + guard off/plan_solve/reflexion/critic/semantic
```

所有方法都复现在同一个 Stirrup controlled-step loop 中。`plan_solve`、`reflexion`、`critic` 是论文 baseline 控制器；`semantic` 模式会先用 LLM planner 生成任务语义计划，每次模型调用前注入 `update/task_semantic_guard` 产生的状态 patch，每轮后把模型/tool 观察反馈给 LLM extractor/auditor，自动补状态并生成 repair request。主 agent LLM 和 guard/helper LLM 是两套接口：主 agent 使用 `--model`、`--api-key`、`--base-url`；guard helper 使用 `--guard-model`、`--guard-api-key`、`--guard-base-url`、`--guard-max-output-tokens`，默认指向 DeepSeek V4。

## 依赖

```bash
cd /home/leijiayun/Stirrup
conda activate agent

pip install -e update
pip install -e "matrix_harness[stirrup]"
```

## 运行

```bash
cd /home/leijiayun/Stirrup
conda activate agent

PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset agentifoneday \
  --framework stirrup \
  --guard semantic \
  --dataset-dir /home/leijiayun/Stirrup/evals/dataset/agentif_oneday \
  --task-ids-file matrix_harness/task_lists/agentif_task17_20.txt \
  --local \
  --output-dir matrix_outputs
```

DeepSeek V4 同时作为主 agent 和 semantic guard helper，但保留两套接口：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset gdpval \
  --framework stirrup \
  --guard semantic \
  --model deepseek-v4-pro \
  --api-key "$DEEPSEEK_API_KEY" \
  --base-url https://api.deepseek.com \
  --guard-model deepseek-v4-pro \
  --guard-api-key "$DEEPSEEK_API_KEY" \
  --guard-base-url https://api.deepseek.com \
  --dataset-dir /home/leijiayun/Stirrup/evals/dataset/gdpval \
  --local \
  --output-dir matrix_outputs
```

GDPVal smoke：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness run \
  --dataset gdpval \
  --framework stirrup \
  --guard semantic \
  --dataset-dir /home/leijiayun/Stirrup/evals/dataset/gdpval \
  --task-ids-file matrix_harness/task_lists/gdpval_smoke.txt \
  --local \
  --output-dir matrix_outputs
```

跑 Stirrup 的 Base/ReAct、Plan-and-Solve、Reflexion、CRITIC、TSM：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness sweep \
  --datasets agentifoneday,gdpval \
  --frameworks stirrup \
  --guards off,plan_solve,reflexion,critic,semantic \
  --max-tasks 1 \
  --local \
  --output-dir matrix_outputs/smoke
```

## 输出结构

```text
matrix_outputs/
  {dataset}/
    {framework}/
      guard_{off|plan_solve|reflexion|critic|semantic}/
        runs/
          {task_id}/
            reference/
            trajectory.jsonl
            semantic_state.json
            guard_metadata.json
            framework_metadata.json
            result.json
            output files...
        results.jsonl
        summary.json
```

AgentIF-OneDay 和 GDPVal 都会额外写：

```text
judge_input/
  questions.jsonl
  answers.jsonl
  Attachments/
```


## AgentIF-OneDay 官方 Judge

AgentIF-OneDay 的 `judge_input/` 可以直接交给官方 `llm_as_judge_script` 打分。`evals/tool/` 里只保留 judge 脚本，不放完整官方仓库，避免重复保存 AgentIF 数据：

```bash
git clone https://github.com/xbench-ai/AgentIF-OneDay /tmp/AgentIF-OneDay
mkdir -p /home/leijiayun/Stirrup/evals/tool
cp -a /tmp/AgentIF-OneDay/llm_as_judge_script /home/leijiayun/Stirrup/evals/tool/agentif_oneday_llm_as_judge
pip install -e "matrix_harness[grade]"
```

对某个 AgentIF combo 目录打分并聚合：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness grade-agentif \
  --combo-dir matrix_outputs/<run>/agentifoneday/stirrup/guard_off \
  --official-judge-dir /home/leijiayun/Stirrup/evals/tool/agentif_oneday_llm_as_judge \
  --judge-model openrouter/google/gemini-3-pro-preview \
  --max-concurrent 2
```

默认输出：

```text
agentif_official_judge_results.jsonl  # 官方逐 rubric judge 结果
scored_results.jsonl                  # 回填 score/max_score/rubric_results 后的 run 结果
scored_summary.json                   # 带 mean_score_fraction 的汇总
```

如果已经有官方逐项打分 JSONL，只做聚合：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness grade-agentif \
  --combo-dir matrix_outputs/<run>/agentifoneday/stirrup/guard_off \
  --skip-judge \
  --raw-score-results matrix_outputs/<run>/agentifoneday/stirrup/guard_off/agentif_official_judge_results.jsonl
```

## GDPVal Rubric Judge

GDPVal 目前没有集成公开的官方 judge 脚本；这里实现的是自建 rubric-based LLM judge。它复用 AgentIF-OneDay `llm_score` 的文件解析和 LLM 调用能力，但评分依据来自 GDPVal parquet 里的 `rubric_json`，不是官方 GDPVal evaluator。

生成阶段只给 agent：`prompt + reference_files`。`rubric_json`、`rubric_pretty` 和 `deliverable_files` 不进入 agent prompt。运行结束后，GDPVal adapter 会按 AgentIF 的结构导出：

```text
judge_input/
  questions.jsonl       # prompt + rubric_json -> score_criteria
  answers.jsonl         # agent answer text + submitted attachment filenames
  Attachments/
    Questions/          # GDPVal reference_files, e.g. taskid__Population v2.xlsx
    Reference_answer/   # GDPVal deliverable_files, e.g. taskid__Sample v2.xlsx
    {agent_name}/       # agent submitted files, also prefixed by task id
```

对某个 GDPVal combo 目录打分并聚合：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness grade-gdpval \
  --combo-dir matrix_outputs/<run>/gdpval/stirrup/guard_off \
  --llm-score-dir /home/leijiayun/Stirrup/evals/tool/agentif_oneday_llm_as_judge \
  --judge-model openrouter/google/gemini-3-pro-preview \
  --max-concurrent 2
```

默认输出：

```text
gdpval_llm_judge_results.jsonl  # 自建逐 rubric judge 结果
scored_results.jsonl            # 回填 score/max_score/rubric_results 后的 run 结果
scored_summary.json             # 带 mean_score_fraction 的汇总
```

只聚合已有逐项打分 JSONL：

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness grade-gdpval \
  --combo-dir matrix_outputs/<run>/gdpval/stirrup/guard_off \
  --skip-judge \
  --raw-score-results matrix_outputs/<run>/gdpval/stirrup/guard_off/gdpval_llm_judge_results.jsonl
```

GDPVal 附件不是简单“让 LLM 猜文件内容”。`llm_score` 会先用本地解析工具把文件转成 judge 可读内容：PDF 走 PyPDF2/pdf2image，DOCX 走 python-docx，PPTX 走 python-pptx/可选渲染，XLSX 走 pandas/openpyxl，HTML 走 html2text/Playwright，图片走 OCR/vision attachment，CSV/TXT 直接读文本。

聚合逻辑对负分 rubric 做了修正：`max_score` 只累计正分项；某个负分项被 judge 判定 `satisfied=true` 时才扣分，否则该项计 0 分。

## Adapter 边界

- `datasets/*` 只负责本地数据读取、输入附件准备、任务 prompt 构造和评测输入格式。
- `frameworks/*` 只负责调用具体 agent 框架并返回统一 `RunResult`。
- `guard/*` 只负责把 `update/task_semantic_guard` 包装成可选插件。
- `core/*` 定义统一数据结构、runner 和 summary。

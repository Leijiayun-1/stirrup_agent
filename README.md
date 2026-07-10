# AgentHarness

This repository contains a pluggable long-horizon agent experiment harness.

It has two main pieces:

- `update/`: the framework-independent `task_semantic_guard` module.
- `matrix_harness/`: the experiment runner for dataset/framework/guard comparisons.

Supported experiment modes:

```text
datasets:   agentifoneday | gdpval
framework:  stirrup
guard:      off | plan_solve | reflexion | critic | semantic
```

Runnable experiment coverage:

```text
agentifoneday + stirrup + off/plan_solve/reflexion/critic/semantic
gdpval        + stirrup + off/plan_solve/reflexion/critic/semantic
```

## Setup

Create a local `.env` from the template:

```bash
cp .env.example .env
```

Then edit `.env` with your own API key. Do not commit `.env`.

Install the local packages:

```bash
pip install -e update
pip install -e "matrix_harness[stirrup]"
```

## Datasets

Datasets are not committed to this repository. Download them separately and pass their paths with:

```bash
--agentifoneday-dir /home/leijiayun/Stirrup/evals/dataset/agentif_oneday
--gdpval-dir /home/leijiayun/Stirrup/evals/dataset/gdpval
```

The local development layout used while building this project was:

```text
Stirrup/
  evals/
    agentif_oneday/
    gdpval/
  update/
  matrix_harness/
```

## Run A Stirrup Baseline Smoke

```bash
PYTHONPATH=update:matrix_harness python -m matrix_harness sweep \
  --datasets agentifoneday,gdpval \
  --frameworks stirrup \
  --guards off,plan_solve,reflexion,critic,semantic \
  --agentifoneday-dir /home/leijiayun/Stirrup/evals/dataset/agentif_oneday \
  --gdpval-dir /home/leijiayun/Stirrup/evals/dataset/gdpval \
  --max-tasks 1 \
  --local \
  --output-dir matrix_outputs/stirrup_baseline_smoke
```

See `matrix_harness/README.md` for detailed commands and output structure.

## Notes

- `plan_solve`, `reflexion`, and `critic` reproduce baseline control methods inside the same Stirrup controlled-step loop. `semantic` mode uses `update/task_semantic_guard` as a pluggable module. It runs an LLM planner before the task, then LLM extractor/auditor helpers after turns. The main agent LLM uses `--model/--api-key/--base-url`; guard helpers use the separate `--guard-model/--guard-api-key/--guard-base-url` interface, defaulting to DeepSeek V4 settings.
- `off` mode is Base/ReAct without additional control feedback.
- Generated outputs are ignored by git.

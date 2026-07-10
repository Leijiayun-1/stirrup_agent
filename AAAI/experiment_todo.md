# AAAI Experiment TODO

## Just Completed: Baseline Method Integration

The latest completed work was integrating the paper baseline methods into the Stirrup-only experiment harness.

- [x] Fixed the final experiment scope to the same Stirrup controlled-step loop, with no LangGraph/OpenAI Agents requirement.
- [x] Added the five paper methods as runnable guard conditions: `off`, `plan_solve`, `reflexion`, `critic`, and `semantic`.
- [x] Implemented `Base/ReAct` as the no-extra-control Stirrup condition.
- [x] Implemented `Plan-and-Solve` as a static plan-first prompt injected once at task start.
- [x] Implemented `Reflexion` as within-run rolling verbal self-feedback injected into the next turn.
- [x] Implemented `CRITIC` as per-turn local critique using the current assistant output and observed tool feedback.
- [x] Kept `TSM` as the full semantic-state controller with planning, extraction, auditing, repair, and checkpoint/delta rendering.
- [x] Removed LangGraph/OpenAI Agents from the public AAAI experiment entry points and docs.
- [x] Updated the active paper model list to `GLM-5.2`, `Qwen3.7 Plus`, `DeepSeek-V4-Flash`, and `Gemini 2.5 Flash-Lite`.

This checklist tracks the remaining implementation and analysis work needed to complete the active experiments in `AnonymousSubmission2027.tex`.

## Main Results

- [ ] Add a paper-level run script for the full Stirrup matrix:
  - datasets: `agentifoneday`, `gdpval`
  - models: `GLM-5.2`, `Qwen3.7 Plus`, `DeepSeek-V4-Flash`, `Gemini 2.5 Flash-Lite`
  - methods: `off`, `plan_solve`, `reflexion`, `critic`, `semantic`
- [ ] Standardize model aliases across run configs, output directories, summaries, and paper tables.
- [ ] Add a main-results aggregator that joins scored results across datasets, models, and methods.
- [ ] Compute main-table `Completion` from valid final submissions.
- [ ] Compute main-table `Score` as average score fraction.
- [ ] Compute `Token OH (%)` relative to `Base/ReAct` under the same dataset, model, and task budget.
- [ ] Decide and document total-token accounting as agent tokens plus helper/model-manager tokens.
- [ ] Export main results as JSON and LaTeX-ready rows for Table `tab:main_results`.

## Grading And Result Inputs

- [ ] Confirm AgentIF-OneDay judge export works for every method/model combo.
- [ ] Confirm GDPVal rubric judge export works for every method/model combo.
- [ ] Add a scored-result completeness check that reports missing task IDs per combo.
- [ ] Add a no-overwrite or run-id policy for repeated full-matrix runs.
- [ ] If repeated runs are required, add repeat/run_id support to output paths and aggregation.

## Task Complexity And State Pressure

- [ ] Implement a task-complexity scorer that uses only prompt text and input metadata.
- [ ] Extract `c_i`: persistent constraints, including format rules, units, required fields, paths, naming requirements, prohibited actions, and required artifacts.
- [ ] Extract `e_i`: evidence-backed facts available from task inputs or metadata.
- [ ] Extract `d_i`: derived or intermediate values implied by the task.
- [ ] Extract `o_i`: overwrite or revision opportunities.
- [ ] Extract `r_i`: required deliverables.
- [ ] Compute normalized `q_i` within each dataset using the formula in the paper.
- [ ] Bucket tasks into low, medium, and high complexity by dataset tertiles.
- [ ] Validate `q_i` against observed diagnostics: stale events, dependency edges, repair requests, and correction events.
- [ ] Export Table `tab:state_pressure` rows comparing TSM to the strongest non-TSM baseline.
- [ ] Export Table `tab:pressure_validation` rows with Spearman correlations.

## Control Artifact Retention

- [ ] Record unified control artifacts for every method at 25%, 50%, and pre-final turns.
- [ ] Use a single `control_artifacts.jsonl` schema with dataset, model, method, task ID, turn, checkpoint kind, and artifact text.
- [ ] Write empty artifacts for `Base/ReAct` so judge inputs stay aligned.
- [ ] Normalize Plan-and-Solve plan/checklist artifacts.
- [ ] Normalize Reflexion feedback artifacts.
- [ ] Normalize CRITIC critique/validation artifacts.
- [ ] Normalize TSM semantic checkpoint/delta artifacts.
- [ ] Implement persistent-constraint extraction from initial task prompts.
- [ ] Add a blind LLM judge for constraint retention.
- [ ] Compute precision, recall, and F1 for each method and dataset.
- [ ] Export Table `tab:constraint_retention`.

## Stale-Event Recovery

- [ ] Extract TSM stale events from `semantic_state.json` mutation logs.
- [ ] Include upstream variable/path/artifact value, stale dependent, task ID, and source turn for each event.
- [ ] Record or compute file hashes for generated artifacts if stale reuse will reference artifact hashes.
- [ ] Align each TSM stale event to matching Base/ReAct and Reflexion trajectories.
- [ ] Inspect the next `k=3` turns after each event.
- [ ] Detect `Downstream Update@3`: recomputation, revalidation, or update of a dependent reference.
- [ ] Detect stale reuse in later text, tool arguments, final output, or submitted artifacts.
- [ ] Compute `Recovery@3` and latency to first downstream update.
- [ ] Export Table `tab:stale_event_recovery`.

## Repair Signal Quality

- [ ] Extract Reflexion correction signals from `reflexion_feedback.jsonl`.
- [ ] Extract CRITIC critique and validation signals from `critic_feedback.jsonl`.
- [ ] Extract TSM audit findings and targeted repair requests from `semantic_state.json`.
- [ ] Normalize repair signals into one `repair_signals.jsonl` file.
- [ ] Judge whether each signal is evidence-linked.
- [ ] Judge whether each signal names a specific target.
- [ ] Judge whether each signal is generic feedback.
- [ ] Aggregate percentages by method.
- [ ] Export Table `tab:repair_specificity`.

## Qualitative Case Studies

- [ ] Select high-complexity tasks after main experiments finish.
- [ ] Find one stale-dependency case where TSM prevents obsolete reuse that Base/ReAct continues to use.
- [ ] Find one generic-repair case where Reflexion emits broad feedback but does not repair the concrete state violation.
- [ ] Record task ID, key turns, state-changing event, baseline behavior, TSM behavior, and final deliverable effect.
- [ ] Export Table `tab:case_studies`.

## TSM Ablations

- [ ] Add an ablation mode for `w/o Evidence Ledger`.
- [ ] Add an ablation mode for `w/o Dependency Staleness Propagation`.
- [ ] Add an ablation mode for `w/o Auditor-Decision`.
- [ ] Ensure every ablation keeps the same Stirrup loop, task prompts, tools, turn budgets, output collection, and evaluator.
- [ ] Add a DeepSeek-V4-Flash ablation run script for both datasets.
- [ ] Grade all ablation outputs with the same judge pipeline as the main experiments.
- [ ] Export Table `tab:ablation`.

## Semantic-State Diagnostics

- [ ] Add a diagnostics aggregator for TSM runs.
- [ ] Compute average state variables per task.
- [ ] Compute average evidence references or evidence records per task.
- [ ] Compute average stale events per task.
- [ ] Compute stale resolution rate.
- [ ] Compute average repair requests per task.
- [ ] Compute repair resolution rate.
- [ ] Export Table `tab:semantic_state_diagnostics`.

## Cost Accounting

- [ ] Preserve agent token counts for every run.
- [ ] Preserve helper/model-manager call counts and token counts for every method with helper calls.
- [ ] Compute total token overhead relative to Base/ReAct.
- [ ] Optionally compute wall-clock deltas if runtime timestamps are added.
- [ ] Keep cost accounting separate from primary task-quality metrics unless the deployment-cost appendix is restored.

## Paper Text Cleanup

- [ ] Remove or revise remaining `prompt-budget-matched reminders` references if prompt-budget controls are not run.
- [ ] Decide whether repeated runs are part of the final protocol.
- [ ] If repeated runs are not used, revise "averaged across repeated runs" to "averaged across tasks".
- [ ] Clarify CRITIC as per-turn local critique using observed tool feedback.
- [ ] Remove obsolete commented tables if they are no longer part of the final experiment story.
- [ ] Ensure every active table has a corresponding script or aggregation command.

## Final Checks

- [ ] Confirm all active experiments are Stirrup-only.
- [ ] Confirm no active TODO depends on LangGraph or OpenAI Agents.
- [ ] Confirm all table labels in the paper have generated JSON or LaTeX-ready outputs.
- [ ] Archive exact commands, model identifiers, judge model identifiers, and output directories for reproducibility.

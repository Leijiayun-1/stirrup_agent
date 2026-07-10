from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

from matrix_harness.core.contracts import RunConfig, RunResult, TaskPackage, TokenUsageSummary
from matrix_harness.core.files import collect_output_files
from matrix_harness.guard import NoopGuardController, SemanticGuardController

from .shared_runtime import (
    add_openai_usage,
    build_answer_text,
    build_finalization_prompt,
    build_system_prompt,
    compact_openai_messages,
    content_to_text,
    execute_tool,
    make_agent_name,
    normalize_finish_payload,
    openai_tool_schemas,
    parse_tool_arguments,
    prepare_workspace,
    recover_candidate_output_files,
    write_jsonl,
)

LOGGER = logging.getLogger(__name__)


class LangGraphState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    turn: int
    done: bool
    reason: str
    saved_files: list[str]
    trajectory: list[dict[str, Any]]
    token_usage: dict[str, int]
    metadata: dict[str, Any]


class LangGraphAdapter:
    name = "langgraph"

    async def run_task(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        try:
            from langgraph.graph import END, START, StateGraph
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "LangGraph adapter requires `langgraph` and `openai`. "
                "Install the langgraph extra before running --framework langgraph."
            ) from exc

        if config.guard not in {"off", "semantic"}:
            raise RuntimeError(f"{self.__class__.__name__} supports only guard=off or guard=semantic; got {config.guard}.")

        if not config.use_local:
            raise RuntimeError("LangGraphAdapter currently supports local code execution only. Re-run with --local.")

        agent_name = make_agent_name(config, self.name)
        workspace_dir = prepare_workspace(task, task_output_dir, framework_name=self.name)
        guard = (
            await SemanticGuardController.create(
                task,
                max_turns=config.max_turns,
                model=config.guard_model,
                api_key=config.guard_api_key,
                base_url=config.guard_base_url,
                max_output_tokens=config.guard_max_output_tokens,
            )
            if config.guard == "semantic"
            else NoopGuardController()
        )
        client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        tools = openai_tool_schemas()

        async def agent_step(state: LangGraphState) -> LangGraphState:
            turn = int(state.get("turn", 0)) + 1
            messages = list(state.get("messages", []))
            trajectory = list(state.get("trajectory", []))
            metadata = dict(state.get("metadata", {}))
            usage = _usage_from_state(state)

            patch_text, patch_is_checkpoint = await guard.before_turn(turn)
            if patch_text:
                messages.append({"role": "user", "content": patch_text})
                metadata.setdefault("guard_patches", []).append(
                    {"turn": turn, "checkpoint": patch_is_checkpoint, "chars": len(patch_text)}
                )

            finalization_prompt = build_finalization_prompt(task, turn=turn, max_turns=config.max_turns)
            if finalization_prompt:
                messages.append({"role": "user", "content": finalization_prompt})

            messages, compaction_event = compact_openai_messages(messages)
            if compaction_event:
                compaction_event["turn"] = turn
                metadata.setdefault("context_compaction", []).append(compaction_event)

            request: dict[str, Any] = {
                "model": config.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0,
            }
            if config.max_output_tokens is not None:
                request["max_tokens"] = config.max_output_tokens

            response = await client.chat.completions.create(**request)
            choice = response.choices[0]
            assistant_message = choice.message
            usage = add_openai_usage(usage, response.usage)

            assistant_record = assistant_message.model_dump(exclude_none=True)
            messages.append(assistant_record)
            trajectory.append(
                {
                    "turn": turn,
                    "role": "assistant",
                    "content": assistant_record.get("content", ""),
                    "tool_calls": assistant_record.get("tool_calls", []),
                    "usage": _usage_to_dict(usage),
                }
            )

            tool_results_for_guard: list[dict[str, Any]] = []
            finish_attempt: dict[str, Any] | None = None
            done = False
            reason = str(state.get("reason") or "No finish tool called.")
            saved_files = list(state.get("saved_files", []))

            for tool_call in assistant_message.tool_calls or []:
                function = tool_call.function
                tool_name = function.name
                arguments = parse_tool_arguments(function.arguments)
                result = await execute_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    workspace_dir=workspace_dir,
                    task_output_dir=task_output_dir,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result.content,
                    }
                )
                trajectory.append(
                    {
                        "turn": turn,
                        "role": "tool",
                        "tool_name": tool_name,
                        "tool_call_id": tool_call.id,
                        "arguments": arguments,
                        "content": result.content,
                        "success": result.success,
                    }
                )
                tool_results_for_guard.append(
                    {
                        "tool_name": tool_name,
                        "content": result.content,
                        "success": result.success,
                        "metadata": result.metadata,
                    }
                )
                if result.finish_attempt:
                    finish_attempt = normalize_finish_payload(result.finish_attempt)
                    if finish_attempt and finish_attempt.get("status") == "validated":
                        done = True
                        reason = str(finish_attempt.get("reason") or "Finished.")
                        saved_files = [str(path) for path in finish_attempt.get("validated_paths", [])]
                        break

            await guard.after_turn(
                turn=turn,
                assistant_text=content_to_text(assistant_record.get("content", "")),
                tool_results=tool_results_for_guard,
                runtime_signals=[
                    {
                        "name": "env.output_dir",
                        "value": str(task_output_dir),
                        "source": self.name,
                        "reason": "experiment task output directory",
                    },
                    {
                        "name": "env.workspace_dir",
                        "value": str(workspace_dir),
                        "source": self.name,
                        "reason": "framework execution workspace",
                    },
                ],
                finish_attempt=finish_attempt,
            )
            guard.save(task_output_dir)

            return {
                "messages": messages,
                "turn": turn,
                "done": done,
                "reason": reason,
                "saved_files": saved_files,
                "trajectory": trajectory,
                "token_usage": _usage_to_dict(usage),
                "metadata": metadata,
            }

        def should_continue(state: LangGraphState) -> Literal["continue", "end"]:
            if state.get("done") or int(state.get("turn", 0)) >= config.max_turns:
                return "end"
            return "continue"

        graph = StateGraph(LangGraphState)
        graph.add_node("agent_step", agent_step)
        graph.add_edge(START, "agent_step")
        graph.add_conditional_edges("agent_step", should_continue, {"continue": "agent_step", "end": END})
        app = graph.compile(name=agent_name)

        initial_state: LangGraphState = {
            "messages": [
                {"role": "system", "content": build_system_prompt(task, framework_name=self.name, workspace_dir=workspace_dir)},
                {"role": "user", "content": task.prompt},
            ],
            "turn": 0,
            "done": False,
            "reason": "No finish tool called.",
            "saved_files": [],
            "trajectory": [],
            "token_usage": {"input": 0, "output": 0, "reasoning": 0},
            "metadata": {},
        }

        try:
            final_state = cast(
                LangGraphState,
                await app.ainvoke(initial_state, config={"recursion_limit": config.max_turns + 5}),
            )
            if not final_state.get("done"):
                recovered = recover_candidate_output_files(workspace_dir, task, task_output_dir)
                if recovered:
                    final_state["saved_files"] = recovered
                    final_state["reason"] = "Recovered candidate deliverable after max turns without finish tool."
                    final_state["done"] = True
                    final_state.setdefault("metadata", {}).setdefault("output_recovery", []).append(
                        {"reason": "no_finish_tool_called", "files": recovered}
                    )

            write_jsonl(task_output_dir / "trajectory.jsonl", list(final_state.get("trajectory", [])))
            (task_output_dir / "framework_metadata.json").write_text(
                json.dumps(final_state.get("metadata", {}), ensure_ascii=False, default=str, indent=2),
                encoding="utf-8",
            )
            output_files = collect_output_files(task_output_dir)
            reason = str(final_state.get("reason") or "No finish tool called.")
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=agent_name,
                success=bool(final_state.get("done")),
                reason=reason,
                answer_text=build_answer_text(reason=reason, output_files=output_files),
                output_files=output_files,
                attachment_filenames=output_files,
                token_usage=_usage_from_state(final_state),
                guard_metrics=guard.metrics(),
            )
        except Exception as exc:
            LOGGER.exception("LangGraph adapter failed for task %s", task.task_id)
            try:
                guard.save(task_output_dir)
            except Exception:
                pass
            output_files = collect_output_files(task_output_dir)
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=agent_name,
                success=False,
                reason="Task failed with an exception.",
                answer_text=f"Task failed with an exception: {exc}",
                output_files=output_files,
                attachment_filenames=output_files,
                token_usage=TokenUsageSummary(),
                guard_metrics=guard.metrics(),
                error=str(exc),
            )


def _usage_from_state(state: LangGraphState) -> TokenUsageSummary:
    raw = state.get("token_usage", {}) or {}
    return TokenUsageSummary(
        input=int(raw.get("input", 0) or 0),
        output=int(raw.get("output", 0) or 0),
        reasoning=int(raw.get("reasoning", 0) or 0),
    )


def _usage_to_dict(usage: TokenUsageSummary) -> dict[str, int]:
    return {"input": usage.input, "output": usage.output, "reasoning": usage.reasoning}

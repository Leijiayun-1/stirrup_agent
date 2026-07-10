from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import RunConfig, RunResult, TaskPackage, TokenUsageSummary
from matrix_harness.core.files import collect_output_files
from matrix_harness.guard import NoopGuardController, SemanticGuardController

from .shared_runtime import (
    add_agents_usage,
    build_answer_text,
    build_finalization_prompt,
    build_system_prompt,
    content_to_text,
    execute_code,
    finish_task,
    make_agent_name,
    normalize_finish_payload,
    prepare_workspace,
    recover_candidate_output_files,
    write_jsonl,
)

LOGGER = logging.getLogger(__name__)


class OpenAIAgentsAdapter:
    name = "openai_agents"

    async def run_task(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        try:
            from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, Runner, function_tool
            from agents.lifecycle import RunHooksBase
            from agents.run_config import ModelInputData
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI Agents adapter requires `openai-agents` and `openai`. "
                "Install the openai-agents extra before running --framework openai_agents."
            ) from exc

        if config.guard not in {"off", "semantic"}:
            raise RuntimeError(f"{self.__class__.__name__} supports only guard=off or guard=semantic; got {config.guard}.")

        if not config.use_local:
            raise RuntimeError("OpenAIAgentsAdapter currently supports local code execution only. Re-run with --local.")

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
        hook_state = _AgentsHookState(task=task, task_output_dir=task_output_dir, workspace_dir=workspace_dir, guard=guard)

        @function_tool(name_override="code_exec", strict_mode=False)
        async def code_exec(cmd: str) -> str:
            """Run a shell command in the task workspace."""

            result = await execute_code(cmd, workspace_dir)
            return result.content

        @function_tool(name_override="finish", strict_mode=False)
        async def finish(reason: str, paths: list[str]) -> str:
            """Submit final deliverable file paths and stop the task."""

            result = finish_task(
                reason=reason,
                paths=paths,
                workspace_dir=workspace_dir,
                task_output_dir=task_output_dir,
            )
            return result.content

        async def input_filter(data: Any) -> Any:
            hook_state.turn += 1
            turn = hook_state.turn
            input_items = list(data.model_data.input)
            patch_text, patch_is_checkpoint = await guard.before_turn(turn)
            if patch_text:
                input_items.append({"role": "user", "content": patch_text})
                hook_state.metadata.setdefault("guard_patches", []).append(
                    {"turn": turn, "checkpoint": patch_is_checkpoint, "chars": len(patch_text)}
                )
            finalization_prompt = build_finalization_prompt(task, turn=turn, max_turns=config.max_turns)
            if finalization_prompt:
                input_items.append({"role": "user", "content": finalization_prompt})
            return ModelInputData(input=input_items, instructions=data.model_data.instructions)

        class MatrixRunHooks(RunHooksBase[Any, Any]):
            async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
                hook_state.token_usage = add_agents_usage(hook_state.token_usage, getattr(response, "usage", None))
                assistant_text = _agents_response_text(response)
                hook_state.trajectory.append(
                    {
                        "turn": hook_state.turn,
                        "role": "assistant",
                        "content": assistant_text,
                        "raw_output": _model_dump(getattr(response, "output", [])),
                        "usage": {
                            "input": hook_state.token_usage.input,
                            "output": hook_state.token_usage.output,
                            "reasoning": hook_state.token_usage.reasoning,
                        },
                    }
                )
                await guard.after_turn(
                    turn=hook_state.turn,
                    assistant_text=assistant_text,
                    tool_results=[],
                    runtime_signals=_runtime_signals(task_output_dir, workspace_dir),
                    finish_attempt=None,
                )
                guard.save(task_output_dir)

            async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: object) -> None:
                tool_name = str(getattr(tool, "name", "") or getattr(context, "tool_name", "") or "unknown_tool")
                result_text = content_to_text(result)
                finish_attempt = _parse_finish_payload(result_text) if tool_name == "finish" else None
                if finish_attempt and finish_attempt.get("status") == "validated":
                    hook_state.finished = True
                    hook_state.reason = str(finish_attempt.get("reason") or "Finished.")
                    hook_state.saved_files = [str(path) for path in finish_attempt.get("validated_paths", [])]
                hook_state.trajectory.append(
                    {
                        "turn": hook_state.turn,
                        "role": "tool",
                        "tool_name": tool_name,
                        "tool_call_id": getattr(context, "tool_call_id", None),
                        "arguments": getattr(context, "tool_arguments", None),
                        "content": result_text,
                        "success": not result_text.lower().startswith("unknown tool"),
                    }
                )
                await guard.after_turn(
                    turn=hook_state.turn,
                    assistant_text="",
                    tool_results=[
                        {
                            "tool_name": tool_name,
                            "content": result_text,
                            "success": finish_attempt.get("finished") if finish_attempt else None,
                            "metadata": {
                                "tool_call_id": getattr(context, "tool_call_id", None),
                                "tool_arguments": getattr(context, "tool_arguments", None),
                            },
                        }
                    ],
                    runtime_signals=_runtime_signals(task_output_dir, workspace_dir),
                    finish_attempt=finish_attempt,
                )
                guard.save(task_output_dir)

        client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        model = OpenAIChatCompletionsModel(model=config.model, openai_client=client, strict_feature_validation=False)
        model_settings = ModelSettings(
            temperature=0,
            max_tokens=config.max_output_tokens,
            parallel_tool_calls=False,
        )
        agent = Agent(
            name=agent_name,
            instructions=build_system_prompt(task, framework_name=self.name, workspace_dir=workspace_dir),
            tools=[code_exec, finish],
            model=model,
            model_settings=model_settings,
            tool_use_behavior={"stop_at_tool_names": ["finish"]},
        )

        try:
            result = await Runner.run(
                agent,
                input=task.prompt,
                max_turns=config.max_turns,
                hooks=MatrixRunHooks(),
                run_config=__import__("agents").RunConfig(
                    tracing_disabled=True,
                    call_model_input_filter=input_filter,
                    workflow_name=agent_name,
                ),
            )
            hook_state.metadata["final_output"] = content_to_text(getattr(result, "final_output", ""))
            hook_state.metadata["new_items"] = [_model_dump(item) for item in getattr(result, "new_items", [])]
        except Exception as exc:
            is_max_turns = exc.__class__.__name__ == "MaxTurnsExceeded"
            if is_max_turns:
                LOGGER.warning("OpenAI Agents SDK reached max turns for task %s: %s", task.task_id, exc)
            else:
                LOGGER.exception("OpenAI Agents SDK run failed for task %s", task.task_id)
            hook_state.metadata["run_error"] = str(exc)
            recovered = recover_candidate_output_files(workspace_dir, task, task_output_dir)
            if recovered:
                hook_state.finished = True
                hook_state.reason = "Recovered candidate deliverable after SDK run exception."
                hook_state.saved_files = recovered
                hook_state.metadata.setdefault("output_recovery", []).append(
                    {"reason": "run_exception", "files": recovered}
                )
            elif is_max_turns:
                hook_state.reason = "No finish tool called before max turns."
            else:
                return await _failed_result(
                    task=task,
                    config=config,
                    task_output_dir=task_output_dir,
                    agent_name=agent_name,
                    hook_state=hook_state,
                    guard=guard,
                    error=exc,
                )

        if not hook_state.finished:
            recovered = recover_candidate_output_files(workspace_dir, task, task_output_dir)
            if recovered:
                hook_state.finished = True
                hook_state.reason = "Recovered candidate deliverable after max turns without finish tool."
                hook_state.saved_files = recovered
                hook_state.metadata.setdefault("output_recovery", []).append(
                    {"reason": "no_finish_tool_called", "files": recovered}
                )

        write_jsonl(task_output_dir / "trajectory.jsonl", hook_state.trajectory)
        (task_output_dir / "framework_metadata.json").write_text(
            json.dumps(hook_state.metadata, ensure_ascii=False, default=str, indent=2),
            encoding="utf-8",
        )
        output_files = collect_output_files(task_output_dir)
        reason = hook_state.reason
        return RunResult(
            task_id=task.task_id,
            dataset=task.dataset,
            framework=self.name,
            guard=config.guard,
            agent_name=agent_name,
            success=hook_state.finished,
            reason=reason,
            answer_text=build_answer_text(reason=reason, output_files=output_files),
            output_files=output_files,
            attachment_filenames=output_files,
            token_usage=hook_state.token_usage,
            guard_metrics=guard.metrics(),
        )


class _AgentsHookState:
    def __init__(self, *, task: TaskPackage, task_output_dir: Path, workspace_dir: Path, guard: Any) -> None:
        self.task = task
        self.task_output_dir = task_output_dir
        self.workspace_dir = workspace_dir
        self.guard = guard
        self.turn = 0
        self.finished = False
        self.reason = "No finish tool called."
        self.saved_files: list[str] = []
        self.trajectory: list[dict[str, Any]] = []
        self.token_usage = TokenUsageSummary()
        self.metadata: dict[str, Any] = {}


async def _failed_result(
    *,
    task: TaskPackage,
    config: RunConfig,
    task_output_dir: Path,
    agent_name: str,
    hook_state: _AgentsHookState,
    guard: Any,
    error: Exception,
) -> RunResult:
    try:
        guard.save(task_output_dir)
    except Exception:
        pass
    if hook_state.trajectory:
        write_jsonl(task_output_dir / "trajectory.jsonl", hook_state.trajectory)
    (task_output_dir / "framework_metadata.json").write_text(
        json.dumps(hook_state.metadata, ensure_ascii=False, default=str, indent=2),
        encoding="utf-8",
    )
    output_files = collect_output_files(task_output_dir)
    return RunResult(
        task_id=task.task_id,
        dataset=task.dataset,
        framework="openai_agents",
        guard=config.guard,
        agent_name=agent_name,
        success=False,
        reason="Task failed with an exception.",
        answer_text=f"Task failed with an exception: {error}",
        output_files=output_files,
        attachment_filenames=output_files,
        token_usage=hook_state.token_usage,
        guard_metrics=guard.metrics(),
        error=str(error),
    )


def _runtime_signals(task_output_dir: Path, workspace_dir: Path) -> list[dict[str, str]]:
    return [
        {
            "name": "env.output_dir",
            "value": str(task_output_dir),
            "source": "openai_agents",
            "reason": "experiment task output directory",
        },
        {
            "name": "env.workspace_dir",
            "value": str(workspace_dir),
            "source": "openai_agents",
            "reason": "framework execution workspace",
        },
    ]


def _parse_finish_payload(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
        return normalize_finish_payload(parsed) if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _agents_response_text(response: Any) -> str:
    parts: list[str] = []
    for item in getattr(response, "output", []) or []:
        content = getattr(item, "content", None)
        if content:
            parts.append(_response_content_text(content))
            continue
        text = getattr(item, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(part for part in parts if part).strip()


def _response_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(getattr(part, "text", "") or getattr(part, "content", "") or ""))
        return "\n".join(part for part in parts if part)
    return str(content)


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_model_dump(item) for item in value]
    if isinstance(value, tuple):
        return [_model_dump(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            key: _model_dump(item)
            for key, item in vars(value).items()
            if not key.startswith("_") and key not in {"agent"}
        }
    return value

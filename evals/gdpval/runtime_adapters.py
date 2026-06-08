"""Runtime adapters for executing GDPVal tasks across multiple agent frameworks."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from stirrup.core.models import TokenUsage
from stirrup.tools.code_backends.base import CodeExecToolProvider, CodeExecutionParams
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider
from stirrup.tools.web import FetchWebPageParams, WebSearchParams, WebToolProvider

from .client import EvalClient

logger = logging.getLogger(__name__)

SUPPORTED_RUNTIMES = ("stirrup", "openai_agents", "langgraph")


class GDPValFinalOutput(BaseModel):
    """Structured final output used by external baseline runtimes."""

    reason: str = Field(description="Why the task is complete or cannot proceed further.")
    paths: list[str] = Field(
        default_factory=list,
        description="Relative file paths for every created or modified deliverable. Do not include directories.",
    )


@dataclass
class RuntimeExecutionResult:
    """Common result contract returned by all runtime adapters."""

    success: bool
    reason: str
    reported_paths: list[str] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    trajectory_records: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _serialize_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        serialized: list[Any] = []
        for block in content:
            if isinstance(block, str):
                serialized.append(block)
            elif hasattr(block, "model_dump"):
                serialized.append(block.model_dump())
            else:
                serialized.append(repr(block))
        return serialized
    if hasattr(content, "model_dump"):
        return content.model_dump()
    return repr(content)


def _content_to_text(content: Any) -> str:
    serialized = _serialize_content(content)
    if isinstance(serialized, str):
        return serialized
    return json.dumps(serialized, ensure_ascii=False)


def _safe_output_path(output_dir: Path, reported_path: str) -> Path:
    candidate = Path(reported_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute output path is not allowed: {reported_path}")
    if any(part == ".." for part in candidate.parts):
        raise ValueError(f"Parent directory traversal is not allowed: {reported_path}")
    return output_dir / candidate


async def _materialize_reported_files(
    exec_provider: CodeExecToolProvider,
    output_dir: Path,
    reported_paths: list[str],
) -> tuple[list[str], list[str]]:
    validated: list[str] = []
    missing: list[str] = []
    for reported_path in reported_paths:
        try:
            if await exec_provider.is_directory(reported_path):
                missing.append(reported_path)
                continue
            if not await exec_provider.file_exists(reported_path):
                missing.append(reported_path)
                continue
            file_bytes = await exec_provider.read_file_bytes(reported_path)
            destination = _safe_output_path(output_dir, reported_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(file_bytes)
            validated.append(str(destination.relative_to(output_dir)))
        except Exception:
            logger.exception("Failed to materialize reported file %s", reported_path)
            missing.append(reported_path)
    return validated, missing


def _serialize_langchain_message(message: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": getattr(message, "type", type(message).__name__),
        "content": _serialize_content(getattr(message, "content", None)),
        "name": getattr(message, "name", None),
        "tool_calls": getattr(message, "tool_calls", None),
        "invalid_tool_calls": getattr(message, "invalid_tool_calls", None),
        "usage_metadata": getattr(message, "usage_metadata", None),
        "response_metadata": getattr(message, "response_metadata", None),
    }
    if hasattr(message, "additional_kwargs"):
        data["additional_kwargs"] = getattr(message, "additional_kwargs")
    return data


def _serialize_agents_item(item: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"type": getattr(item, "type", type(item).__name__)}
    raw_item = getattr(item, "raw_item", None)
    if raw_item is not None:
        if hasattr(raw_item, "model_dump"):
            record["raw_item"] = raw_item.model_dump()
        else:
            record["raw_item"] = repr(raw_item)
    for attr in ("agent", "name", "output", "input", "tool_name"):
        value = getattr(item, attr, None)
        if value is None:
            continue
        if hasattr(value, "model_dump"):
            record[attr] = value.model_dump()
        else:
            record[attr] = _serialize_content(value)
    return record


def _extract_langchain_token_usage(messages: list[Any]) -> TokenUsage:
    input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None) or {}
        response_meta = getattr(message, "response_metadata", None) or {}
        token_usage = response_meta.get("token_usage", {})

        input_tokens += int(
            usage.get("input_tokens")
            or token_usage.get("prompt_tokens")
            or token_usage.get("input_tokens")
            or 0
        )
        output_tokens += int(
            usage.get("output_tokens")
            or token_usage.get("completion_tokens")
            or token_usage.get("output_tokens")
            or 0
        )
        completion_details = (
            token_usage.get("completion_tokens_details")
            or token_usage.get("output_tokens_details")
            or {}
        )
        if isinstance(completion_details, dict):
            reasoning_tokens += int(completion_details.get("reasoning_tokens") or 0)

    return TokenUsage(input=input_tokens, answer=output_tokens, reasoning=reasoning_tokens)


def _extract_agents_token_usage(run_result: Any) -> TokenUsage:
    usage = getattr(getattr(run_result, "context_wrapper", None), "usage", None)
    if usage is None:
        return TokenUsage()
    details = getattr(usage, "output_tokens_details", None)
    reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
    return TokenUsage(
        input=int(getattr(usage, "input_tokens", 0) or 0),
        answer=int(getattr(usage, "output_tokens", 0) or 0),
        reasoning=reasoning_tokens,
    )


def _build_external_runtime_instructions(ref_files: list[Path]) -> str:
    file_lines = "\n".join(f"- {path.name}" for path in ref_files) if ref_files else "- none"
    return (
        "You are solving a GDPVal task using tool calling.\n"
        "Reference files have already been uploaded into your execution workspace.\n"
        "Available reference files:\n"
        f"{file_lines}\n"
        "Use relative paths only when reading or writing files.\n"
        "When you are done, return the final structured output with:\n"
        "1. reason: why the task is complete or cannot proceed further.\n"
        "2. paths: every created or modified deliverable file, as relative file paths only.\n"
        "Do not put directories into paths. Only report files that actually exist.\n"
        "Use tools whenever file inspection, calculations, or web retrieval are needed."
    )


def _get_exec_provider(use_local: bool, docker_image: str) -> CodeExecToolProvider:
    if use_local:
        return LocalCodeExecToolProvider()
    try:
        from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider
    except ImportError as exc:
        raise ImportError("Requires the docker extra. Install with: `uv pip install -e '.[docker]'`") from exc
    return DockerCodeExecToolProvider.from_image(docker_image)


async def _run_stirrup_runtime(
    *,
    prompt: str,
    ref_files: list[Path],
    task_output_dir: Path,
    model: str,
    api_key: str | None,
    base_url: str | None,
    docker_image: str,
    use_local: bool,
    visualize: bool,
    max_tokens: int | None,
) -> RuntimeExecutionResult:
    from stirrup.core.agent import Agent
    from stirrup.core.models import ChatMessage
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    flatten = base_url is not None and "deepseek" in base_url.lower()
    client_kwargs: dict[str, Any] = dict(model=model, api_key=api_key, base_url=base_url, flatten_tool_content=flatten)
    if max_tokens is not None:
        client_kwargs["max_output_tokens"] = max_tokens
    if base_url and "deepseek" in base_url.lower():
        client_kwargs.setdefault("context_window", 64_000)

    client = EvalClient(**client_kwargs)
    exec_provider = _get_exec_provider(use_local, docker_image)

    logger_for_agent = None
    if visualize:
        try:
            from visualize import WebLogger

            logger_for_agent = WebLogger()
        except Exception as exc:  # pragma: no cover - optional dependency
            logger.warning("Failed to import WebLogger for visualization: %s", exc)

    agent = Agent(
        client=client,
        name="gdpval-agent",
        tools=[exec_provider, WebToolProvider()],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=logger_for_agent,
    )

    input_files = [str(path) for path in ref_files] if ref_files else None
    async with agent.session(
        output_dir=task_output_dir,
        input_files=input_files,
        cache_on_interrupt=False,
    ) as session:
        finish_params, history, metadata = await session.run(prompt)

    trajectory_records: list[dict[str, Any]] = []
    for segment in history:
        for message in segment:
            if isinstance(message, ChatMessage):
                trajectory_records.append(message.model_dump())
            else:
                trajectory_records.append(message.model_dump())

    token_usage_list: list[TokenUsage] = metadata.get("token_usage", [])
    total_input = sum(item.input for item in token_usage_list)
    total_answer = sum(item.answer for item in token_usage_list)
    total_reasoning = sum(item.reasoning for item in token_usage_list)
    finish_reason = finish_params.reason if finish_params else "No finish tool called"
    reported_paths = finish_params.paths if finish_params else []
    return RuntimeExecutionResult(
        success=finish_params is not None,
        reason=finish_reason,
        reported_paths=reported_paths,
        token_usage=TokenUsage(input=total_input, answer=total_answer, reasoning=total_reasoning),
        trajectory_records=trajectory_records,
    )


async def _run_openai_agents_runtime(
    *,
    prompt: str,
    ref_files: list[Path],
    task_output_dir: Path,
    model: str,
    api_key: str | None,
    base_url: str | None,
    docker_image: str,
    use_local: bool,
    max_tokens: int | None,
) -> RuntimeExecutionResult:
    from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled

    exec_provider = _get_exec_provider(use_local, docker_image)
    web_provider = WebToolProvider()

    async with exec_provider as code_exec_tool, web_provider as web_tools:
        if ref_files:
            await exec_provider.upload_files(*ref_files)

        active_web_tools = {tool.name: tool for tool in web_tools}
        set_tracing_disabled(disabled=True)

        async def _call_stirrup_tool(tool_obj: Any, params: BaseModel) -> str:
            result = tool_obj.executor(params)
            if hasattr(result, "__await__"):
                result = await result
            return _content_to_text(result.content)

        @function_tool
        async def code_exec(cmd: str) -> str:
            """Execute a shell command in the task workspace using relative paths only."""
            return await _call_stirrup_tool(code_exec_tool, CodeExecutionParams(cmd=cmd))

        tools: list[Any] = [code_exec]

        if "fetch_web_page" in active_web_tools:

            @function_tool
            async def fetch_web_page(url: str) -> str:
                """Fetch and extract the main content from a web page."""
                return await _call_stirrup_tool(active_web_tools["fetch_web_page"], FetchWebPageParams(url=url))

            tools.append(fetch_web_page)

        if "web_search" in active_web_tools:

            @function_tool
            async def web_search(query: str) -> str:
                """Search the web and return the top results."""
                return await _call_stirrup_tool(active_web_tools["web_search"], WebSearchParams(query=query))

            tools.append(web_search)

        model_settings = ModelSettings(max_tokens=max_tokens, include_usage=True)
        if base_url:
            openai_client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"), base_url=base_url)
            agent_model: Any = OpenAIChatCompletionsModel(model=model, openai_client=openai_client)
        else:
            agent_model = model

        agent = Agent(
            name="gdpval-openai-agents-baseline",
            instructions=_build_external_runtime_instructions(ref_files),
            model=agent_model,
            model_settings=model_settings,
            tools=tools,
            output_type=GDPValFinalOutput,
        )

        run_result = await Runner.run(agent, prompt, max_turns=30)
        final_output = run_result.final_output
        if not isinstance(final_output, GDPValFinalOutput):
            raise ValueError("OpenAI Agents SDK run did not return the expected structured output.")

        _, missing_paths = await _materialize_reported_files(exec_provider, task_output_dir, final_output.paths)
        success = not missing_paths
        reason = final_output.reason
        if missing_paths:
            reason = f"{reason} Missing reported files: {missing_paths}"

        trajectory_records = [_serialize_agents_item(item) for item in getattr(run_result, "new_items", [])]
        return RuntimeExecutionResult(
            success=success,
            reason=reason,
            reported_paths=final_output.paths,
            token_usage=_extract_agents_token_usage(run_result),
            trajectory_records=trajectory_records,
        )


async def _run_langgraph_runtime(
    *,
    prompt: str,
    ref_files: list[Path],
    task_output_dir: Path,
    model: str,
    api_key: str | None,
    base_url: str | None,
    docker_image: str,
    use_local: bool,
    max_tokens: int | None,
) -> RuntimeExecutionResult:
    from langchain.agents import create_agent
    from langchain.tools import tool as langchain_tool
    from langchain_openai import ChatOpenAI

    exec_provider = _get_exec_provider(use_local, docker_image)
    web_provider = WebToolProvider()

    async with exec_provider as code_exec_tool, web_provider as web_tools:
        if ref_files:
            await exec_provider.upload_files(*ref_files)

        active_web_tools = {tool.name: tool for tool in web_tools}

        async def _call_stirrup_tool(tool_obj: Any, params: BaseModel) -> str:
            result = tool_obj.executor(params)
            if hasattr(result, "__await__"):
                result = await result
            return _content_to_text(result.content)

        @langchain_tool
        async def code_exec(cmd: str) -> str:
            """Execute a shell command in the task workspace using relative paths only."""
            return await _call_stirrup_tool(code_exec_tool, CodeExecutionParams(cmd=cmd))

        tools: list[Any] = [code_exec]

        if "fetch_web_page" in active_web_tools:

            @langchain_tool
            async def fetch_web_page(url: str) -> str:
                """Fetch and extract the main content from a web page."""
                return await _call_stirrup_tool(active_web_tools["fetch_web_page"], FetchWebPageParams(url=url))

            tools.append(fetch_web_page)

        if "web_search" in active_web_tools:

            @langchain_tool
            async def web_search(query: str) -> str:
                """Search the web and return the top results."""
                return await _call_stirrup_tool(active_web_tools["web_search"], WebSearchParams(query=query))

            tools.append(web_search)

        model_kwargs: dict[str, Any] = {"model": model}
        if api_key:
            model_kwargs["api_key"] = api_key
        if base_url:
            model_kwargs["base_url"] = base_url
        if max_tokens is not None:
            model_kwargs["max_tokens"] = max_tokens
        chat_model = ChatOpenAI(**model_kwargs)

        agent = create_agent(
            model=chat_model,
            tools=tools,
            system_prompt=_build_external_runtime_instructions(ref_files),
            response_format=GDPValFinalOutput,
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"recursion_limit": 120},
        )

        final_output = result.get("structured_response")
        if not isinstance(final_output, GDPValFinalOutput):
            raise ValueError("LangGraph baseline did not return the expected structured output.")

        _, missing_paths = await _materialize_reported_files(exec_provider, task_output_dir, final_output.paths)
        success = not missing_paths
        reason = final_output.reason
        if missing_paths:
            reason = f"{reason} Missing reported files: {missing_paths}"

        messages = result.get("messages", [])
        trajectory_records = [_serialize_langchain_message(message) for message in messages]
        return RuntimeExecutionResult(
            success=success,
            reason=reason,
            reported_paths=final_output.paths,
            token_usage=_extract_langchain_token_usage(messages),
            trajectory_records=trajectory_records,
        )


async def run_task_with_runtime(
    *,
    runtime: str,
    prompt: str,
    ref_files: list[Path],
    task_output_dir: Path,
    model: str,
    api_key: str | None,
    base_url: str | None,
    docker_image: str,
    use_local: bool,
    visualize: bool,
    max_tokens: int | None,
) -> RuntimeExecutionResult:
    """Dispatch a GDPVal task to the selected runtime adapter."""
    normalized_runtime = runtime.strip().lower()
    if normalized_runtime not in SUPPORTED_RUNTIMES:
        raise ValueError(f"Unsupported runtime '{runtime}'. Expected one of: {', '.join(SUPPORTED_RUNTIMES)}")

    if normalized_runtime == "stirrup":
        return await _run_stirrup_runtime(
            prompt=prompt,
            ref_files=ref_files,
            task_output_dir=task_output_dir,
            model=model,
            api_key=api_key,
            base_url=base_url,
            docker_image=docker_image,
            use_local=use_local,
            visualize=visualize,
            max_tokens=max_tokens,
        )
    if normalized_runtime == "openai_agents":
        return await _run_openai_agents_runtime(
            prompt=prompt,
            ref_files=ref_files,
            task_output_dir=task_output_dir,
            model=model,
            api_key=api_key,
            base_url=base_url,
            docker_image=docker_image,
            use_local=use_local,
            max_tokens=max_tokens,
        )
    return await _run_langgraph_runtime(
        prompt=prompt,
        ref_files=ref_files,
        task_output_dir=task_output_dir,
        model=model,
        api_key=api_key,
        base_url=base_url,
        docker_image=docker_image,
        use_local=use_local,
        max_tokens=max_tokens,
    )

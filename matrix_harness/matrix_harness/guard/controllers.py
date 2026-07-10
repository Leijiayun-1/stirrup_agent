from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Mapping

from matrix_harness.core.contracts import GuardMetrics, TaskPackage
from matrix_harness.guard.structured_llm import OpenAIJSONStructuredLLM


class GuardController:
    async def before_turn(self, turn: int) -> tuple[str, bool]:
        return "", False

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, Any]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        return None

    def save(self, output_dir: Path) -> None:
        return None

    def metrics(self) -> GuardMetrics | None:
        return None


class NoopGuardController(GuardController):
    pass


def _safe_task_metadata(task: TaskPackage) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "task_id": task.task_id,
        "dataset": task.dataset,
    }
    for key in ("question_id", "title", "attachment_filenames", "sector", "occupation"):
        if key in task.metadata:
            metadata[key] = task.metadata[key]
    return metadata


class SemanticGuardController(GuardController):
    def __init__(self, session: Any, llm: Any | None = None) -> None:
        self.session = session
        self.llm = llm
        self.checkpoint_patches = 0
        self.delta_patches = 0

    @classmethod
    async def create(
        cls,
        task: TaskPackage,
        *,
        max_turns: int,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> "SemanticGuardController":
        from task_semantic_guard import GuardPolicy, LLMAuditor, LLMExtractor, LLMPlanner, SemanticGuardSession, TaskSpec

        llm = OpenAIJSONStructuredLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_output_tokens=max_output_tokens,
        )
        session = await SemanticGuardSession.create(
            TaskSpec(
                description=task.prompt,
                uploaded_files=task.uploaded_file_names,
                max_turns=max_turns,
                metadata=_safe_task_metadata(task),
            ),
            planner=LLMPlanner(llm),
            extractor=LLMExtractor(llm),
            auditor=LLMAuditor(llm),
            policy=GuardPolicy(
                extractor_frequency="every_turn",
                auditor_frequency="on_state_change",
                injection_mode="delta",
                checkpoint_every_n_turns=8,
                finalization_turns=5,
                suppress_repairs_during_finalization=True,
                disable_auditor_during_finalization=True,
                disable_extractor_during_finalization=True,
                max_rule_retries_per_phase=3,
            ),
        )
        return cls(session, llm)

    async def before_turn(self, turn: int) -> tuple[str, bool]:
        patch = self.session.before_turn(turn)
        if patch.text:
            if patch.checkpoint:
                self.checkpoint_patches += 1
            else:
                self.delta_patches += 1
        return patch.text, patch.checkpoint

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, Any]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        from task_semantic_guard import RuntimeSignal, ToolResultEvent, TurnObservation

        observation = TurnObservation(
            turn_index=turn,
            assistant_text=assistant_text,
            tool_results=[
                ToolResultEvent(
                    tool_name=str(item.get("tool_name") or "unknown_tool"),
                    content=str(item.get("content") or ""),
                    success=item.get("success"),
                    metadata=dict(item.get("metadata") or {}),
                )
                for item in tool_results
            ],
            runtime_signals=[
                RuntimeSignal(
                    name=str(item.get("name")),
                    value=item.get("value"),
                    source=str(item.get("source", "runtime")),
                    reason=str(item.get("reason", "")),
                )
                for item in runtime_signals
            ],
            finish_attempt=finish_attempt,
        )
        await self.session.after_turn(observation)

    def save(self, output_dir: Path) -> None:
        from task_semantic_guard import save_store

        save_store(self.session.store, output_dir / "semantic_state.json")

    def metrics(self) -> GuardMetrics:
        planned = self.session.store.planned_variables
        progress_items = [progress for progress_map in planned.values() for progress in progress_map.values()]
        mutations = self.session.store.mutation_log
        return GuardMetrics(
            control_patches=self.checkpoint_patches + self.delta_patches,
            helper_calls=getattr(self.llm, "calls", 0),
            helper_input_tokens=getattr(getattr(self.llm, "token_usage", None), "input", 0),
            helper_output_tokens=getattr(getattr(self.llm, "token_usage", None), "output", 0),
            helper_reasoning_tokens=getattr(getattr(self.llm, "token_usage", None), "reasoning", 0),
            state_variables=len(self.session.store.state_dict),
            planned_total=len(progress_items),
            planned_satisfied=sum(1 for progress in progress_items if progress.status == "satisfied"),
            evidence_records=len(self.session.store.evidence_ledger),
            repair_requests=self.session.store.repair_request_count,
            stale_events=sum(1 for mutation in mutations if mutation.kind == "stale"),
            rollback_events=self.session.store.rollback_event_count,
            circuit_breaker_events=self.session.store.circuit_breaker_count,
            checkpoint_patches=self.checkpoint_patches,
            delta_patches=self.delta_patches,
        )


class _HelperGuardController(GuardController):
    artifact_filename = "baseline_control.json"

    def __init__(self, task: TaskPackage, llm: Any) -> None:
        self.task = task
        self.llm = llm
        self.control_patches = 0

    def metrics(self) -> GuardMetrics:
        usage = getattr(self.llm, "token_usage", None)
        return GuardMetrics(
            control_patches=self.control_patches,
            helper_calls=getattr(self.llm, "calls", 0),
            helper_input_tokens=getattr(usage, "input", 0),
            helper_output_tokens=getattr(usage, "output", 0),
            helper_reasoning_tokens=getattr(usage, "reasoning", 0),
        )

    @classmethod
    def _llm(
        cls,
        *,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> OpenAIJSONStructuredLLM:
        return OpenAIJSONStructuredLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_output_tokens=max_output_tokens,
        )

    def _task_header(self, *, max_turns: int) -> str:
        return (
            f"Task id: {self.task.task_id}\n"
            f"Dataset: {self.task.dataset}\n"
            f"Maximum turns: {max_turns}\n"
            f"Uploaded files: {json.dumps(self.task.uploaded_file_names, ensure_ascii=True)}\n\n"
            f"Task prompt:\n{self.task.prompt}"
        )

    def _helper_usage_dict(self) -> dict[str, int]:
        usage = getattr(self.llm, "token_usage", None)
        return {
            "calls": int(getattr(self.llm, "calls", 0) or 0),
            "input_tokens": int(getattr(usage, "input", 0) or 0),
            "output_tokens": int(getattr(usage, "output", 0) or 0),
            "reasoning_tokens": int(getattr(usage, "reasoning", 0) or 0),
        }


def _compact_tool_results(tool_results: list[dict[str, Any]], *, limit: int = 6, char_limit: int = 6000) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for item in tool_results[-limit:]:
        content = str(item.get("content") or "")
        if len(content) > char_limit:
            content = content[:char_limit] + "...<truncated>"
        compacted.append(
            {
                "tool_name": str(item.get("tool_name") or "unknown_tool"),
                "success": item.get("success"),
                "content": content,
                "metadata": dict(item.get("metadata") or {}),
            }
        )
    return compacted


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if value is None:
        return []
    return [str(value)] if str(value).strip() else []


class PlanAndSolveController(_HelperGuardController):
    artifact_filename = "plan_and_solve_plan.json"

    def __init__(self, task: TaskPackage, llm: Any, plan_payload: Mapping[str, Any]) -> None:
        super().__init__(task, llm)
        self.plan_payload = dict(plan_payload)
        self.sent = False

    @classmethod
    async def create(
        cls,
        task: TaskPackage,
        *,
        max_turns: int,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> "PlanAndSolveController":
        llm = cls._llm(model=model, api_key=api_key, base_url=base_url, max_output_tokens=max_output_tokens)
        payload = await llm.complete_json(
            system_prompt=(
                "You implement the Plan-and-Solve baseline for a long-horizon tool-using agent. "
                "Create a static plan from only the initial task. The plan is guidance, not semantic state: "
                "do not define versioned variables, evidence dependencies, stale values, or repair requests."
            ),
            user_prompt=(
                cls(task, llm, {})._task_header(max_turns=max_turns)
                + "\n\nReturn a concise plan and checklist for the agent to follow."
            ),
            schema_name="BaselinePlanArtifact",
        )
        return cls(task, llm, payload)

    async def before_turn(self, turn: int) -> tuple[str, bool]:
        if self.sent or turn != 1:
            return "", False
        self.sent = True
        self.control_patches += 1
        plan_text = str(self.plan_payload.get("plan") or self.plan_payload.get("task_plan") or "").strip()
        checklist = _string_list(self.plan_payload.get("checklist"))
        risks = _string_list(self.plan_payload.get("risks"))
        lines = ["<plan_and_solve_static_plan>"]
        if plan_text:
            lines.append(escape(plan_text))
        if checklist:
            lines.append("Checklist:")
            lines.extend(f"- {escape(item)}" for item in checklist[:12])
        if risks:
            lines.append("Risks:")
            lines.extend(f"- {escape(item)}" for item in risks[:6])
        lines.append("This plan is static guidance. Follow later tool evidence and the task prompt if they conflict with this plan.")
        lines.append("</plan_and_solve_static_plan>")
        return "\n".join(lines), True

    def save(self, output_dir: Path) -> None:
        payload = {"artifact": self.plan_payload, "helper_usage": self._helper_usage_dict()}
        (output_dir / self.artifact_filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class ReflexionController(_HelperGuardController):
    artifact_filename = "reflexion_feedback.jsonl"

    def __init__(self, task: TaskPackage, llm: Any, *, max_turns: int) -> None:
        super().__init__(task, llm)
        self.max_turns = max_turns
        self.pending_feedback = ""
        self.records: list[dict[str, Any]] = []

    @classmethod
    async def create(
        cls,
        task: TaskPackage,
        *,
        max_turns: int,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> "ReflexionController":
        return cls(
            task,
            cls._llm(model=model, api_key=api_key, base_url=base_url, max_output_tokens=max_output_tokens),
            max_turns=max_turns,
        )

    async def before_turn(self, turn: int) -> tuple[str, bool]:
        if not self.pending_feedback:
            return "", False
        feedback = self.pending_feedback
        self.pending_feedback = ""
        self.control_patches += 1
        return (
            "<reflexion_feedback>\n"
            "Use this verbal self-feedback to adjust the next action. It is trajectory-level advice, not a semantic-state table.\n"
            f"{escape(feedback)}\n"
            "</reflexion_feedback>"
        ), False

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, Any]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        if finish_attempt and finish_attempt.get("status") == "validated":
            return
        payload = await self.llm.complete_json(
            system_prompt=(
                "You implement the Reflexion baseline as within-run verbal reinforcement. "
                "Given the trajectory so far, produce concise self-feedback for the next agent turn. "
                "Do not create canonical state variables, evidence bindings, dependency graphs, or targeted semantic repairs."
            ),
            user_prompt=(
                self._task_header(max_turns=self.max_turns)
                + f"\n\nTurn: {turn}\nPrevious feedback: {self.records[-1]['feedback'] if self.records else ''}\n\n"
                + f"Assistant text:\n{assistant_text}\n\n"
                + "Tool results:\n"
                + json.dumps(_compact_tool_results(tool_results), ensure_ascii=True)
            ),
            schema_name="ReflectionArtifact",
        )
        feedback = "\n".join(
            part.strip()
            for part in [str(payload.get("reflection") or ""), str(payload.get("next_step_advice") or "")]
            if part.strip()
        )
        if feedback:
            self.pending_feedback = feedback
        self.records.append({"turn": turn, "artifact": dict(payload), "feedback": feedback})

    def save(self, output_dir: Path) -> None:
        path = output_dir / self.artifact_filename
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class CriticController(_HelperGuardController):
    artifact_filename = "critic_feedback.jsonl"

    def __init__(self, task: TaskPackage, llm: Any, *, max_turns: int) -> None:
        super().__init__(task, llm)
        self.max_turns = max_turns
        self.pending_critique = ""
        self.records: list[dict[str, Any]] = []

    @classmethod
    async def create(
        cls,
        task: TaskPackage,
        *,
        max_turns: int,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> "CriticController":
        return cls(
            task,
            cls._llm(model=model, api_key=api_key, base_url=base_url, max_output_tokens=max_output_tokens),
            max_turns=max_turns,
        )

    async def before_turn(self, turn: int) -> tuple[str, bool]:
        if not self.pending_critique:
            return "", False
        critique = self.pending_critique
        self.pending_critique = ""
        self.control_patches += 1
        return (
            "<critic_feedback>\n"
            "Use this local critique of the current output/action context before continuing. "
            "It is not persistent semantic state and does not define evidence-bound variables.\n"
            f"{escape(critique)}\n"
            "</critic_feedback>"
        ), False

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, Any]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        if finish_attempt and finish_attempt.get("status") == "validated":
            return
        payload = await self.llm.complete_json(
            system_prompt=(
                "You implement the CRITIC baseline with tool-interactive critiquing adapted to this harness. "
                "Critique the current assistant output using the already observed tool results and runtime signals. "
                "Provide local validation feedback for the current output or next action. Do not maintain semantic-state variables, "
                "dependency staleness, evidence ledgers, or checkpoint/delta constraints."
            ),
            user_prompt=(
                self._task_header(max_turns=self.max_turns)
                + f"\n\nTurn: {turn}\n\nAssistant text:\n{assistant_text}\n\n"
                + "Tool results:\n"
                + json.dumps(_compact_tool_results(tool_results), ensure_ascii=True)
                + "\n\nRuntime signals:\n"
                + json.dumps(runtime_signals[-8:], ensure_ascii=True, default=str)
                + "\n\nFinish attempt:\n"
                + json.dumps(finish_attempt, ensure_ascii=True, default=str)
            ),
            schema_name="CritiqueArtifact",
        )
        verdict = str(payload.get("verdict") or "revise").strip().lower()
        critique = "\n".join(
            part.strip()
            for part in [str(payload.get("critique") or ""), str(payload.get("repair_instruction") or "")]
            if part.strip()
        )
        if critique and verdict != "pass":
            self.pending_critique = critique
        self.records.append({"turn": turn, "artifact": dict(payload), "injected": bool(self.pending_critique)})

    def save(self, output_dir: Path) -> None:
        path = output_dir / self.artifact_filename
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

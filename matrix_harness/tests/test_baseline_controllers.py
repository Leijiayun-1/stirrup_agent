from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

from matrix_harness.core.contracts import TaskPackage, TokenUsageSummary
from matrix_harness.guard.controllers import CriticController, PlanAndSolveController, ReflexionController


class FakeLLM:
    def __init__(self, payloads: list[Mapping[str, Any]]) -> None:
        self.payloads = list(payloads)
        self.calls = 0
        self.token_usage = TokenUsageSummary(input=10, output=3)

    async def complete_json(self, *, system_prompt: str, user_prompt: str, schema_name: str) -> Mapping[str, Any]:
        self.calls += 1
        if not self.payloads:
            return {}
        return self.payloads.pop(0)


def _task() -> TaskPackage:
    return TaskPackage(
        task_id="task1",
        dataset="gdpval",
        prompt="Create final_report.xlsx from input.xlsx.",
        input_files=[Path("input.xlsx")],
    )


class BaselineControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_plan_and_solve_injects_static_plan_once_and_saves(self) -> None:
        llm = FakeLLM([])
        controller = PlanAndSolveController(
            _task(),
            llm,
            {"plan": "Inspect the workbook, compute outputs, save the report.", "checklist": ["read input", "finish"]},
        )

        first, is_checkpoint = await controller.before_turn(1)
        second, _ = await controller.before_turn(2)

        self.assertTrue(is_checkpoint)
        self.assertIn("<plan_and_solve_static_plan>", first)
        self.assertIn("Inspect the workbook", first)
        self.assertEqual(second, "")
        self.assertEqual(controller.metrics().control_patches, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            controller.save(Path(tmpdir))
            self.assertTrue((Path(tmpdir) / "plan_and_solve_plan.json").exists())

    async def test_reflexion_generates_feedback_after_turn_and_injects_next_turn(self) -> None:
        llm = FakeLLM([{"reflection": "I skipped validation.", "next_step_advice": "Check files before finish."}])
        controller = ReflexionController(_task(), llm, max_turns=5)

        before, _ = await controller.before_turn(1)
        self.assertEqual(before, "")

        await controller.after_turn(
            turn=1,
            assistant_text="I wrote a file.",
            tool_results=[{"tool_name": "code_exec", "content": "ok", "success": True}],
            runtime_signals=[],
            finish_attempt=None,
        )
        patch, _ = await controller.before_turn(2)

        self.assertIn("<reflexion_feedback>", patch)
        self.assertIn("I skipped validation", patch)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(controller.metrics().control_patches, 1)

    async def test_critic_injects_revising_local_critique_only(self) -> None:
        llm = FakeLLM([{"verdict": "revise", "critique": "The output file was not verified.", "repair_instruction": "List it before finish."}])
        controller = CriticController(_task(), llm, max_turns=5)

        await controller.after_turn(
            turn=1,
            assistant_text="Done.",
            tool_results=[],
            runtime_signals=[{"name": "env.generated_files", "value": [], "source": "runtime"}],  # type: ignore[list-item]
            finish_attempt=None,
        )
        patch, _ = await controller.before_turn(2)

        self.assertIn("<critic_feedback>", patch)
        self.assertIn("not verified", patch)
        self.assertIn("List it", patch)
        self.assertEqual(controller.metrics().helper_calls, 1)


if __name__ == "__main__":
    unittest.main()

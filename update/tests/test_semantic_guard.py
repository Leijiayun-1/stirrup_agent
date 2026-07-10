from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from task_semantic_guard import (
    DeliverableSpec,
    Finding,
    FindingArtifact,
    GuardPolicy,
    PlanArtifact,
    PlannedPhase,
    RuleSpec,
    SemanticGuardSession,
    SemanticStateStore,
    TaskSpec,
    TurnObservation,
    load_store,
    save_store,
)


class StaticAuditor:
    def __init__(self, artifact: FindingArtifact) -> None:
        self.artifact = artifact

    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        return self.artifact


class CountingAuditor:
    def __init__(self, artifact: FindingArtifact) -> None:
        self.artifact = artifact
        self.calls = 0

    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        self.calls += 1
        return self.artifact


def _plan() -> PlanArtifact:
    return PlanArtifact(
        task_understanding="Create a report.",
        phases=[
            PlannedPhase(
                name="execution",
                goal="Extract data and create output.",
                turn_budget=4,
                variables_to_extract=["unit_price", "total_cost", "final_deliverable_path"],
            )
        ],
        total_turn_budget=4,
        key_rules=[
            RuleSpec(
                rule_id="rule_currency",
                category="explicit_instruction",
                text="Use INR for final cost.",
                resolution_strategy="targeted_repair",
            )
        ],
    )


def _deliverable_plan() -> PlanArtifact:
    plan = _plan()
    plan.deliverables = [
        DeliverableSpec(
            name="final_report.xlsx",
            format="excel_workbook",
            expected_paths=["final_report.xlsx"],
            required_extensions=[".xlsx"],
        )
    ]
    return plan


class SemanticGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_overwrite_tracks_history_and_marks_dependents_stale(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "10",
                    "category": "data_fact",
                    "source": "quote.pdf",
                },
                {
                    "name": "total_cost",
                    "value": "1000",
                    "category": "intermediate_result",
                    "source": "agent",
                    "derived_from": ["unit_price"],
                },
            ],
            written_turn=1,
            confidence="agent",
        )

        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "12",
                    "category": "data_fact",
                    "source": "quote.pdf",
                    "update_mode": "overwrite",
                    "reason": "Corrected table row.",
                }
            ],
            written_turn=2,
            confidence="agent",
        )

        self.assertEqual(store.state_dict["unit_price"].value_history, ["10"])
        self.assertEqual(store.state_dict["unit_price"].value, "12")
        self.assertTrue(store.state_dict["total_cost"].stale)

    async def test_delta_prompt_does_not_repeat_current_state_or_rules(self) -> None:
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never"),
        )

        first_patch = session.before_turn(1)
        self.assertIn("<semantic_checkpoint", first_patch.text)
        self.assertIn("<active_rules>", first_patch.text)
        self.assertIn("<current_state>", first_patch.text)

        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "I found the price.\n"
                    "<state_update>"
                    '<variable name="unit_price" value="INR 10" category="data_fact" source="quote.pdf"/>'
                    "</state_update>"
                ),
            )
        )
        second_patch = session.before_turn(2)

        self.assertIn("<semantic_delta", second_patch.text)
        self.assertIn("unit_price", second_patch.text)
        self.assertNotIn("<active_rules>", second_patch.text)
        self.assertNotIn("<current_state>", second_patch.text)

    async def test_repair_request_contains_actionable_diagnosis(self) -> None:
        finding = Finding(
            finding_id="f1",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Final cost must be calculated in INR.",
            actual="total_cost was calculated in USD.",
            why_it_is_wrong="The task requires INR but total_cost used a USD unit price without conversion.",
            repair_instruction="Recompute total_cost using the INR price or an explicit exchange-rate conversion.",
            affected_variables=["total_cost"],
            evidence_refs=["turn_1.evidence_1"],
            resolution_strategy="targeted_repair",
        )
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            auditor=StaticAuditor(FindingArtifact(findings=[finding])),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="every_turn"),
        )
        session.before_turn(1)
        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "<state_update>"
                    '<variable name="total_cost" value="USD 1000" category="intermediate_result" source="agent"/>'
                    "</state_update>"
                ),
            )
        )

        patch = session.before_turn(2)
        self.assertIn("<repair_requests>", patch.text)
        self.assertIn("Final cost must be calculated in INR.", patch.text)
        self.assertIn("total_cost used a USD unit price", patch.text)
        self.assertIn("Recompute total_cost", patch.text)
        self.assertTrue(session.store.state_dict["total_cost"].stale)

    async def test_path_planned_variable_requires_finish_validation(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "saved_report_path",
                    "value": "final_report.xlsx",
                    "category": "intermediate_result",
                    "source": "agent",
                }
            ],
            written_turn=1,
            confidence="agent",
        )

        progress = store.planned_variables["execution"]["final_deliverable_path"]
        self.assertEqual(progress.status, "candidate")
        self.assertIn("not been runtime-verified", progress.reason or "")

        store.record_runtime_env_state(
            "env.generated_files",
            {"paths": ["final_report.xlsx"], "count": 1, "truncated": False},
            written_turn=1,
        )
        self.assertEqual(progress.status, "candidate")
        self.assertIn("finish has not validated", progress.reason or "")

        store.record_runtime_env_state(
            "env.finish.validated_paths",
            ["final_report.xlsx"],
            written_turn=2,
            source="finish_tool",
        )
        self.assertEqual(progress.status, "satisfied")

    async def test_legacy_finish_payload_is_normalized_for_path_validation(self) -> None:
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never"),
        )

        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "<state_update>"
                    '<variable name="saved_report_path" value="final_report.xlsx" '
                    'category="intermediate_result" source="agent"/>'
                    "</state_update>"
                ),
                finish_attempt={
                    "finished": True,
                    "reason": "Done.",
                    "saved_files": ["final_report.xlsx"],
                    "missing_files": [],
                },
            )
        )

        progress = session.store.planned_variables["execution"]["final_deliverable_path"]
        self.assertEqual(progress.status, "satisfied")
        self.assertIn("validated_paths", session.store.state_dict["env.finish_status"].value)
        self.assertEqual(session.store._env_path_list("env.finish.validated_paths"), ["final_report.xlsx"])

    async def test_repair_counter_survives_pending_prompt_clear(self) -> None:
        finding = Finding(
            finding_id="f1",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Final cost must be calculated in INR.",
            actual="total_cost was calculated in USD.",
            why_it_is_wrong="The task requires INR.",
            repair_instruction="Recompute total_cost.",
            affected_variables=["total_cost"],
            resolution_strategy="targeted_repair",
        )
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            auditor=StaticAuditor(FindingArtifact(findings=[finding])),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="every_turn"),
        )
        session.before_turn(1)
        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "<state_update>"
                    '<variable name="total_cost" value="USD 1000" category="intermediate_result" source="agent"/>'
                    "</state_update>"
                ),
            )
        )

        self.assertEqual(session.store.repair_request_count, 1)
        self.assertEqual(len(session.store.pending_repairs), 1)
        session.before_turn(2)
        self.assertEqual(session.store.repair_request_count, 1)
        self.assertEqual(len(session.store.pending_repairs), 0)

    async def test_finalization_phase_suppresses_repairs_and_auditor(self) -> None:
        finding = Finding(
            finding_id="f1",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Final cost must be calculated in INR.",
            actual="total_cost was calculated in USD.",
            why_it_is_wrong="The task requires INR.",
            repair_instruction="Recompute total_cost.",
            affected_variables=["total_cost"],
            resolution_strategy="targeted_repair",
        )
        auditor = CountingAuditor(FindingArtifact(findings=[finding]))
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=30),
            plan=_deliverable_plan(),
            auditor=auditor,
            policy=GuardPolicy(
                extractor_frequency="never",
                auditor_frequency="every_turn",
                finalization_turns=5,
            ),
        )

        session.before_turn(25)
        await session.after_turn(
            TurnObservation(
                turn_index=25,
                assistant_text=(
                    "<state_update>"
                    '<variable name="total_cost" value="USD 1000" category="intermediate_result" source="agent"/>'
                    "</state_update>"
                ),
            )
        )

        self.assertEqual(auditor.calls, 1)
        self.assertEqual(len(session.store.pending_repairs), 1)

        patch = session.before_turn(26)
        self.assertIn("<semantic_finalization_gate>", patch.text)
        self.assertIn("phase=delivery", patch.text)
        self.assertIn("repair generation is disabled", patch.text)
        self.assertNotIn("<repair_requests>", patch.text)
        self.assertEqual(len(session.store.pending_repairs), 0)

        await session.after_turn(TurnObservation(turn_index=26, assistant_text="Continuing delivery."))
        self.assertEqual(auditor.calls, 1)
        self.assertEqual(len(session.store.pending_repairs), 0)

    async def test_finalization_delivery_status_prioritizes_format_candidate(self) -> None:
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create final_report.xlsx.", max_turns=30),
            plan=_deliverable_plan(),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never", finalization_turns=5),
        )
        session.store.record_runtime_env_state(
            "env.generated_files",
            {"paths": ["scratch_notes.txt", "final_report.xlsx"], "count": 2, "truncated": False},
            written_turn=25,
        )

        patch = session.before_turn(26)

        self.assertIn("<delivery_status>", patch.text)
        self.assertIn("status=candidate_needs_finish_validation", patch.text)
        self.assertIn("expected_extensions=.xlsx", patch.text)
        self.assertIn("candidate_files=final_report.xlsx", patch.text)
        self.assertIn("format_candidate_files=final_report.xlsx", patch.text)

    async def test_finalization_delivery_status_rejects_validated_wrong_extension(self) -> None:
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create final_report.xlsx.", max_turns=30),
            plan=_deliverable_plan(),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never", finalization_turns=5),
        )
        session.store.record_runtime_env_state(
            "env.finish.validated_paths",
            ["final_report.csv"],
            written_turn=25,
            source="finish_tool",
        )

        patch = session.before_turn(26)

        self.assertIn("status=finish_validated_wrong_extension", patch.text)
        self.assertIn("next_action=convert_or_rename_validated_file_to_required_extension_then_finish_again", patch.text)

    async def test_stirrup_finalization_prompt_only_last_five_turns(self) -> None:
        from matrix_harness.core.contracts import TaskPackage
        from matrix_harness.frameworks.stirrup import _build_finalization_prompt

        task = TaskPackage(
            task_id="task1",
            dataset="gdpval",
            prompt="Create final_report.xlsx.",
            expected_output_stems={"final_report"},
        )

        self.assertIsNone(_build_finalization_prompt(task, turn=25, max_turns=30))
        prompt = _build_finalization_prompt(task, turn=26, max_turns=30)
        self.assertIsNotNone(prompt)
        self.assertIn("phase=delivery", prompt or "")
        self.assertIn("Optimization phase is over", prompt or "")

    async def test_rollback_counters_are_cumulative_and_persisted(self) -> None:
        success_finding = Finding(
            finding_id="f1",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Use INR.",
            actual="Used USD.",
            why_it_is_wrong="Currency mismatch.",
            repair_instruction="Rollback and recompute.",
            rollback_turn=1,
            resolution_strategy="rollback",
        )
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            auditor=StaticAuditor(FindingArtifact(findings=[success_finding])),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="every_turn"),
        )
        session.before_turn(1)
        await session.after_turn(TurnObservation(turn_index=1, assistant_text=""))
        self.assertEqual(session.store.rollback_event_count, 1)
        self.assertEqual(session.store.rollback_failed_count, 0)

        failed_finding = Finding(
            finding_id="f2",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Use INR.",
            actual="Used USD.",
            why_it_is_wrong="Currency mismatch.",
            repair_instruction="Rollback and recompute.",
            rollback_turn=99,
            resolution_strategy="rollback",
        )
        failed_session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            auditor=StaticAuditor(FindingArtifact(findings=[failed_finding])),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="every_turn"),
        )
        await failed_session.after_turn(TurnObservation(turn_index=1, assistant_text=""))
        self.assertEqual(failed_session.store.rollback_event_count, 0)
        self.assertEqual(failed_session.store.rollback_failed_count, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            save_store(failed_session.store, path)
            restored = load_store(path)

        self.assertEqual(restored.repair_request_count, failed_session.store.repair_request_count)
        self.assertEqual(restored.rollback_failed_count, 1)

    async def test_store_persistence_roundtrip(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "INR 10",
                    "category": "data_fact",
                    "source": "quote.pdf",
                }
            ],
            written_turn=1,
            confidence="agent",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            save_store(store, path)
            restored = load_store(path)

        self.assertEqual(restored.version, store.version)
        self.assertEqual(restored.state_dict["unit_price"].value, "INR 10")
        self.assertEqual(restored.plan.task_understanding, "Create a report.")


if __name__ == "__main__":
    unittest.main()

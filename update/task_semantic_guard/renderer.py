from __future__ import annotations

import json
from dataclasses import asdict
from html import escape
from pathlib import Path

from .schemas import PromptPatch, RepairRequest, StateDelta, StateEntry, StateMutation
from .state_store import SemanticStateStore
from .validators import score_candidate_name


class PromptRenderer:
    """Render framework-neutral prompt patches."""

    def render_checkpoint(self, store: SemanticStateStore, *, turn_index: int) -> PromptPatch:
        phase_block = self._render_phase_status(store, turn_index=turn_index, full=True)
        rules = self._render_active_rules(store)
        state = self._render_current_state(store)
        evidence = self._render_evidence(store, since_version=-1, limit=8)
        protocol = self._render_protocol()
        notices = self._render_notices(store)
        repairs = self._render_repairs(store.pending_repairs)

        blocks = [
            f'<semantic_checkpoint version="{store.version}" turn="{turn_index}">',
            protocol,
            phase_block,
            state,
            evidence,
            rules,
            notices,
            repairs,
            "</semantic_checkpoint>",
        ]
        text = "\n".join(block for block in blocks if block)
        return PromptPatch(
            text=text,
            from_version=0,
            to_version=store.version,
            checkpoint=True,
            metadata={"turn": turn_index},
        )

    def render_delta(
        self,
        store: SemanticStateStore,
        *,
        turn_index: int,
        from_version: int,
        force_phase: bool = False,
    ) -> PromptPatch:
        delta = store.delta_since(from_version)
        has_changes = bool(
            delta.mutations
            or delta.evidence
            or delta.progress_updates
            or delta.repair_requests
            or store.pending_notices
            or force_phase
        )
        if not has_changes:
            return PromptPatch(
                text="",
                from_version=from_version,
                to_version=store.version,
                checkpoint=False,
                metadata={"turn": turn_index, "empty": True},
            )

        blocks = [
            f'<semantic_delta from_version="{from_version}" to_version="{store.version}" turn="{turn_index}">',
            self._render_notices(store),
            self._render_phase_status(store, turn_index=turn_index, full=force_phase, delta=delta),
            self._render_state_changes(delta),
            self._render_evidence(store, since_version=from_version, limit=12),
            self._render_repairs(delta.repair_requests),
            "</semantic_delta>",
        ]
        text = "\n".join(block for block in blocks if block)
        return PromptPatch(
            text=text,
            from_version=from_version,
            to_version=store.version,
            checkpoint=False,
            metadata={"turn": turn_index, "empty": False},
        )

    def render_finalization_directive(
        self,
        store: SemanticStateStore,
        *,
        turn_index: int,
        turns_remaining: int,
    ) -> str:
        deliverable_lines = []
        for deliverable in store.plan.deliverables:
            detail_parts = [f"name={deliverable.name or 'unspecified'}", f"format={deliverable.format}"]
            if deliverable.expected_paths:
                detail_parts.append("paths=" + ", ".join(deliverable.expected_paths[:3]))
            if deliverable.required_extensions:
                detail_parts.append("extensions=" + ", ".join(deliverable.required_extensions[:4]))
            if deliverable.required_elements:
                detail_parts.append("elements=" + "; ".join(deliverable.required_elements[:6]))
            if deliverable.key_fields:
                detail_parts.append("key_fields=" + "; ".join(deliverable.key_fields[:6]))
            if deliverable.constraints:
                detail_parts.append("constraints=" + "; ".join(deliverable.constraints[:4]))
            if deliverable.negative_constraints:
                detail_parts.append("must_not=" + "; ".join(deliverable.negative_constraints[:4]))
            deliverable_lines.append(f"- {escape(' | '.join(detail_parts))}")
        if not deliverable_lines:
            deliverable_lines.append("- Use the final deliverable name, type, and constraints requested by the task prompt.")
        delivery_status = self._render_delivery_status(store)
        return "\n".join(
            [
                "<semantic_finalization_gate>",
                "phase=delivery",
                f"turn={turn_index}",
                f"turns_remaining={turns_remaining}",
                "Optimization phase is over; repair generation is disabled in this phase.",
                "Priority order: final deliverable exists, required filename/extension/format are correct, file can be opened/listed, then small quality improvements only if time remains.",
                "Do not start new content-level repair, broad refactoring, or exploratory validation.",
                "Ignore any older pending repair request unless it directly blocks creating the final deliverable file.",
                "Only do work needed to close the task: generate/export/convert the final file(s), ensure required basename and extension, verify files exist and can be opened/listed, then call finish with those exact relative paths.",
                "If a near-final candidate exists, prefer renaming/copying/converting it over rebuilding content.",
                delivery_status,
                "Expected deliverable(s):",
                *deliverable_lines,
                "</semantic_finalization_gate>",
            ]
        )

    def _render_delivery_status(self, store: SemanticStateStore) -> str:
        generated_paths = self._env_list(store, "env.generated_files")
        validated_paths = self._env_list(store, "env.finish.validated_paths")
        missing_paths = self._env_list(store, "env.finish.missing_paths")
        uploaded_names = {Path(path).name for path in self._env_list(store, "env.uploaded_files")}
        expected_stems: list[str] = []
        for deliverable in store.plan.deliverables:
            expected_stems.extend([deliverable.name, *deliverable.expected_paths])
        expected_extensions = self._expected_extensions(store)

        candidates: list[tuple[int, str]] = []
        for path_text in generated_paths:
            score = score_candidate_name(
                path_text,
                input_names=uploaded_names,
                expected_stems=expected_stems,
                deliverables=store.plan.deliverables,
            )
            if score is not None:
                candidates.append((score, path_text))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        format_candidates = [
            path_text
            for _score, path_text in candidates
            if not expected_extensions or Path(path_text).suffix.lower() in expected_extensions
        ]
        validated_format_paths = [
            path_text
            for path_text in validated_paths
            if not expected_extensions or Path(path_text).suffix.lower() in expected_extensions
        ]
        if validated_paths and not validated_format_paths:
            status = "finish_validated_wrong_extension"
            next_action = "convert_or_rename_validated_file_to_required_extension_then_finish_again"
        elif validated_paths:
            status = "finish_validated"
            next_action = "call_finish_or_stop_if_already_done"
        elif not generated_paths:
            status = "no_generated_files"
            next_action = "create_or_export_the_required_final_deliverable_file"
        elif not candidates:
            status = "no_ranked_deliverable_candidate"
            next_action = "rename_or_export_a_final_file_matching_the_requested_deliverable"
        elif expected_extensions and not format_candidates:
            status = "candidate_wrong_extension"
            next_action = "convert_or_export_candidate_to_required_extension_before_finish"
        else:
            status = "candidate_needs_finish_validation"
            next_action = "verify_candidate_exists_and_is_openable_then_call_finish"

        candidate_text = ", ".join(path for _score, path in candidates[:5]) or "none"
        format_candidate_text = ", ".join(format_candidates[:5]) or "none"
        expected_extension_text = ", ".join(expected_extensions) or "unspecified"
        validated_text = ", ".join(validated_paths[:5]) or "none"
        missing_text = ", ".join(missing_paths[:5]) or "none"
        return "\n".join(
            [
                "<delivery_status>",
                f"status={escape(status)}",
                f"generated_files_count={len(generated_paths)}",
                f"expected_extensions={escape(expected_extension_text)}",
                f"candidate_files={escape(candidate_text)}",
                f"format_candidate_files={escape(format_candidate_text)}",
                f"validated_paths={escape(validated_text)}",
                f"missing_paths={escape(missing_text)}",
                f"next_action={escape(next_action)}",
                "</delivery_status>",
            ]
        )

    def _env_list(self, store: SemanticStateStore, name: str) -> list[str]:
        entry = store.state_dict.get(name)
        if entry is None or entry.category != "env_state":
            return []
        try:
            parsed = json.loads(entry.value)
        except json.JSONDecodeError:
            parsed = entry.value
        if isinstance(parsed, dict) and isinstance(parsed.get("paths"), list):
            return [str(path) for path in parsed["paths"]]
        if isinstance(parsed, list):
            return [str(path) for path in parsed]
        if isinstance(parsed, str) and parsed.strip():
            return [parsed]
        return []

    def _expected_extensions(self, store: SemanticStateStore) -> list[str]:
        format_extensions = {
            "archive": [".zip"],
            "audio": [".wav", ".mp3"],
            "csv": [".csv"],
            "document": [".docx"],
            "excel": [".xlsx"],
            "excel_workbook": [".xlsx"],
            "image": [".png", ".jpg", ".jpeg"],
            "pdf": [".pdf"],
            "presentation": [".pptx"],
            "slides": [".pptx"],
            "spreadsheet": [".xlsx"],
            "word": [".docx"],
            "word_document": [".docx"],
            "workbook": [".xlsx"],
        }
        extensions: set[str] = set()
        for deliverable in store.plan.deliverables:
            for value in deliverable.required_extensions:
                extension = str(value).strip().lower()
                if extension:
                    extensions.add(extension if extension.startswith(".") else f".{extension}")
            for value in [deliverable.name, *deliverable.expected_paths, deliverable.format]:
                raw = str(value).strip().lower()
                if not raw:
                    continue
                suffix = Path(raw).suffix.lower()
                if suffix:
                    extensions.add(suffix)
                elif raw in format_extensions:
                    extensions.update(format_extensions[raw])
        return sorted(extensions)

    def _render_protocol(self) -> str:
        return "\n".join(
            [
                "<semantic_state_protocol>",
                "Maintain stable task facts through <state_update> blocks.",
                "Use update_mode=\"overwrite\" with reason when revising a stored value.",
                "Do not silently contradict active semantic state; stale values must be recomputed before use.",
                "When a repair_request is present, fix the diagnosed issue before proceeding.",
                "You may dispute a correction with <dispute rule_id=\"...\" reason=\"...\"/> when you have better evidence.",
                "</semantic_state_protocol>",
            ]
        )

    def _render_phase_status(
        self,
        store: SemanticStateStore,
        *,
        turn_index: int,
        full: bool,
        delta: StateDelta | None = None,
    ) -> str:
        phase, used, remaining = store.get_phase_for_turn(turn_index)
        lines = [
            "<phase_status>",
            f"phase={escape(phase.name)}",
            f"used_turns={used}",
            f"remaining_turns={remaining}",
        ]
        progress_items = list(store.planned_variables.get(phase.name, {}).values()) if full else list(delta.progress_updates if delta else [])
        if not progress_items and not full:
            lines.append("progress_changes=none")
        else:
            for progress in progress_items:
                symbol = {
                    "satisfied": "OK",
                    "candidate": "CANDIDATE",
                    "blocked": "BLOCKED",
                    "stale": "STALE",
                }.get(progress.status, "PENDING")
                line = (
                    f"{symbol} {escape(progress.spec.canonical_name)} | status={escape(progress.status)} "
                    f"| policy={escape(progress.spec.completion_policy)}"
                )
                if progress.bound_state_variables:
                    line += f" | bound={escape(','.join(progress.bound_state_variables))}"
                if progress.reason:
                    line += f" | reason={escape(progress.reason)}"
                lines.append(line)
        lines.append("</phase_status>")
        return "\n".join(lines)

    def _render_current_state(self, store: SemanticStateStore) -> str:
        lines = ["<current_state>"]
        env_lines = ["<env_state>"]
        stale_lines: list[str] = []
        for entry in store.state_dict.values():
            line = self._entry_line(entry)
            if entry.stale:
                stale_lines.append(f"STALE {line}")
            elif entry.category == "env_state":
                env_lines.append(line)
            else:
                lines.append(line)
        if len(env_lines) > 1:
            env_lines.append("</env_state>")
            lines.extend(env_lines)
        lines.extend(stale_lines)
        lines.append("</current_state>")
        return "\n".join(lines)

    def _render_state_changes(self, delta: StateDelta) -> str:
        if not delta.mutations:
            return ""
        lines = ["<state_changes>"]
        for mutation in delta.mutations:
            if mutation.kind == "evidence":
                continue
            lines.append(self._mutation_line(mutation))
        lines.append("</state_changes>")
        return "\n".join(lines) if len(lines) > 2 else ""

    def _render_evidence(self, store: SemanticStateStore, *, since_version: int, limit: int) -> str:
        records = [record for record in store.evidence_ledger if record.version > since_version]
        if limit:
            records = records[-limit:]
        if not records:
            return ""
        lines = ["<recent_evidence_delta>"]
        for record in records:
            success = "" if record.success is None else f" | success={record.success}"
            lines.append(
                f"{escape(record.evidence_id)} | turn={record.turn} | source={escape(record.source)} "
                f"| kind={escape(record.kind)}{success} | content={escape(record.content_excerpt)}"
            )
        lines.append("</recent_evidence_delta>")
        return "\n".join(lines)

    def _render_active_rules(self, store: SemanticStateStore) -> str:
        lines = ["<active_rules>"]
        for rule in store.active_rules:
            lines.append(
                f"{escape(rule.rule_id)} | category={escape(rule.category)} "
                f"| strategy={escape(rule.resolution_strategy)} | text={escape(rule.text)}"
            )
        lines.append("</active_rules>")
        return "\n".join(lines)

    def _render_notices(self, store: SemanticStateStore) -> str:
        if not store.pending_notices:
            return ""
        return "\n".join(["<semantic_notices>", *store.pending_notices, "</semantic_notices>"])

    def _render_repairs(self, repairs: list[RepairRequest]) -> str:
        if not repairs:
            return ""
        lines = ["<repair_requests>"]
        for repair in repairs:
            refs = ",".join(repair.evidence_refs)
            affected = ",".join(repair.affected_variables)
            stale = ",".join(repair.stale_dependents)
            rollback = "" if repair.rollback_turn is None else f' rollback_turn="{repair.rollback_turn}"'
            lines.extend(
                [
                    f'<repair_request id="{escape(repair.repair_id)}" rule_id="{escape(repair.rule_id)}" '
                    f'problem_type="{escape(repair.problem_type)}" severity="{escape(repair.severity)}"{rollback}>',
                    f"<expected>{escape(repair.expected)}</expected>",
                    f"<actual>{escape(repair.actual)}</actual>",
                    f"<diagnosis>{escape(repair.diagnosis)}</diagnosis>",
                    f"<repair_instruction>{escape(repair.repair_instruction)}</repair_instruction>",
                    f"<evidence_refs>{escape(refs)}</evidence_refs>",
                    f"<affected_variables>{escape(affected)}</affected_variables>",
                    f"<stale_dependents>{escape(stale)}</stale_dependents>",
                    f"<dispute_allowed>{str(repair.dispute_allowed).lower()}</dispute_allowed>",
                    "</repair_request>",
                ]
            )
        lines.append("</repair_requests>")
        return "\n".join(lines)

    def _entry_line(self, entry: StateEntry) -> str:
        line = (
            f"{escape(entry.name)} = {escape(entry.value)} | category={escape(entry.category)} "
            f"| source={escape(entry.source)} | confidence={escape(entry.confidence)} "
            f"| written_turn={entry.written_turn} | version={entry.version}"
        )
        if entry.value_history:
            line += f" | overwritten={len(entry.value_history)}"
        if entry.evidence_refs:
            line += f" | evidence_refs={escape(','.join(entry.evidence_refs[:5]))}"
        if entry.derived_from:
            line += f" | derived_from={escape(','.join(entry.derived_from))}"
        return line

    def _mutation_line(self, mutation: StateMutation) -> str:
        after = mutation.after or {}
        before = mutation.before or {}
        value = after.get("value", before.get("value", ""))
        category = after.get("category", before.get("category", "unknown"))
        source = after.get("source", before.get("source", "unknown"))
        stale = after.get("stale", False)
        reason = mutation.reason or after.get("reason") or ""
        return (
            f"{escape(mutation.kind)} {escape(mutation.name)} = {escape(str(value))} "
            f"| category={escape(str(category))} | source={escape(str(source))} "
            f"| stale={str(stale).lower()} | version={mutation.version} "
            f"| reason={escape(str(reason))}"
        )

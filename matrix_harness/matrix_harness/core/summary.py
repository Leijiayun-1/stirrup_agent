from __future__ import annotations

from typing import Any

from .contracts import RunResult


def summarize_results(results: list[RunResult]) -> dict[str, Any]:
    groups: dict[str, list[RunResult]] = {}
    for result in results:
        key = f"{result.dataset}/{result.framework}/guard_{result.guard}"
        groups.setdefault(key, []).append(result)

    summary: dict[str, Any] = {}
    for key, items in groups.items():
        scored = [item for item in items if item.score is not None and item.max_score is not None]
        summary[key] = {
            "num_tasks": len(items),
            "success_rate": sum(1 for item in items if item.success) / len(items) if items else 0,
            "score": sum(item.score or 0 for item in scored),
            "max_score": sum(item.max_score or 0 for item in scored),
            "mean_score_fraction": (
                sum((item.score or 0) / (item.max_score or 1) for item in scored) / len(scored)
                if scored
                else None
            ),
            "avg_input_tokens": sum(item.token_usage.input for item in items) / len(items) if items else 0,
            "avg_output_tokens": sum(item.token_usage.output for item in items) / len(items) if items else 0,
            "avg_output_files": sum(len(item.output_files) for item in items) / len(items) if items else 0,
            "avg_control_patches": (
                sum((item.guard_metrics.control_patches if item.guard_metrics else 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_helper_calls": (
                sum((item.guard_metrics.helper_calls if item.guard_metrics else 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_helper_input_tokens": (
                sum((item.guard_metrics.helper_input_tokens if item.guard_metrics else 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_helper_output_tokens": (
                sum((item.guard_metrics.helper_output_tokens if item.guard_metrics else 0) for item in items) / len(items)
                if items
                else 0
            ),
        }
    return summary


def compare_guard_delta(results: list[RunResult]) -> dict[str, Any]:
    by_combo: dict[tuple[str, str], dict[str, list[RunResult]]] = {}
    for result in results:
        by_combo.setdefault((result.dataset, result.framework), {}).setdefault(result.guard, []).append(result)

    deltas: dict[str, Any] = {}
    for (dataset, framework), groups in by_combo.items():
        off = groups.get("off", [])
        if not off:
            continue
        key = f"{dataset}/{framework}"
        off_success = sum(1 for item in off if item.success) / len(off)
        deltas[key] = {}
        for guard, items in sorted(groups.items()):
            if guard == "off" or not items:
                continue
            guard_success = sum(1 for item in items if item.success) / len(items)
            deltas[key][f"{guard}_minus_off_success_rate"] = guard_success - off_success
    return {key: value for key, value in deltas.items() if value}

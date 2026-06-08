from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from evals.agentif_oneday.loader import (
    AgentIFTask,
    build_attachment_index,
    load_question_ids_file,
    load_tasks,
    parse_question_ids,
    resolve_input_files,
    resolve_suite_paths,
)


def _load_autoresearch_run_module() -> object:
    root = Path(__file__).resolve().parents[1]
    module_path = root / "scripts" / "autoresearch_run.py"
    spec = importlib.util.spec_from_file_location("autoresearch_run_for_tests", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_question_ids_and_file(tmp_path: Path) -> None:
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("# comment\nq1, q2\nq3\n", encoding="utf-8")

    assert parse_question_ids("q1, q2 q3") == ["q1", "q2", "q3"]
    assert load_question_ids_file(ids_path) == ["q1", "q2", "q3"]


def test_load_tasks_and_resolve_inputs(tmp_path: Path) -> None:
    task_jsonl = tmp_path / "data.jsonl"
    task_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "question_id": "taskif_1",
                        "title": "Title 1",
                        "description": "Use attachment.xlsx",
                        "attachment_filenames": ["attachment.xlsx"],
                        "score_criteria": [{"content": "Create output.xlsx", "score": 5}],
                    }
                ),
                json.dumps(
                    {
                        "question_id": "taskif_2",
                        "title": "Title 2",
                        "description": "Use fallback.pdf",
                        "attachment_filenames": ["fallback.pdf"],
                        "score_criteria": [],
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    attachment_dir = tmp_path / "Attachments" / "Questions"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / "attachment.xlsx").write_bytes(b"placeholder")

    fallback_root = tmp_path / "nested"
    fallback_root.mkdir()
    (fallback_root / "fallback.pdf").write_bytes(b"%PDF-1.4")

    tasks = load_tasks(task_jsonl)
    assert [task.question_id for task in tasks] == ["taskif_1", "taskif_2"]

    direct_files = resolve_input_files(tasks[0], attachment_dir, build_attachment_index(tmp_path))
    assert direct_files == [(attachment_dir / "attachment.xlsx").resolve()]

    fallback_files = resolve_input_files(tasks[1], attachment_dir, build_attachment_index(tmp_path))
    assert fallback_files == [(fallback_root / "fallback.pdf").resolve()]


def test_resolve_suite_paths_uses_data_root(tmp_path: Path) -> None:
    task_jsonl, attachment_dir, search_root = resolve_suite_paths("excel", data_root=tmp_path)

    assert task_jsonl == (tmp_path / "ifoneday_excel/excel.jsonl").resolve()
    assert attachment_dir == (tmp_path / "ifoneday_excel/Questions/Questions").resolve()
    assert search_root == tmp_path.resolve()


def test_compute_metric_supports_multiple_benchmarks(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    results_path.write_text(
        "\n".join(
            [
                json.dumps({"score": 3, "success": True}),
                json.dumps({"score": 2, "success": False}),
                json.dumps({"status": "completed", "success": True}),
                json.dumps({"status": "error", "success": False}),
            ]
        ),
        encoding="utf-8",
    )

    module = _load_autoresearch_run_module()
    assert module.compute_metric(results_path, "gdpval") == 5
    assert module.compute_metric(results_path, "agentif_oneday") == 2


def test_missing_attachment_raises(tmp_path: Path) -> None:
    task = AgentIFTask(
        question_id="taskif_missing",
        title="Missing",
        description="Missing attachment",
        attachment_filenames=["missing.xlsx"],
        score_criteria=[],
    )

    try:
        resolve_input_files(task, tmp_path, {})
    except FileNotFoundError as exc:
        assert "missing.xlsx" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from evals.gdpval.loader import load_gdpval_tasks
from evals.gdpval.runtime_adapters import SUPPORTED_RUNTIMES, run_task_with_runtime

logger = logging.getLogger(__name__)


def _load_task_ids(task_ids: list[str] | None, task_ids_file: str | None) -> list[str] | None:
    resolved = list(task_ids or [])
    if task_ids_file:
        file_ids = Path(task_ids_file).read_text(encoding="utf-8").splitlines()
        resolved.extend(line.strip() for line in file_ids if line.strip() and not line.startswith("#"))
    return resolved or None


async def _run_one(
    task: dict[str, Any],
    *,
    output_dir: Path,
    runtime: str,
    model: str,
    api_key: str | None,
    base_url: str | None,
    docker_image: str,
    use_local: bool,
    max_tokens: int | None,
) -> dict[str, Any]:
    from evals.gdpval.grader import grade_task
    from evals.gdpval.loader import download_deliverable_files, download_reference_files

    task_id = task.get("task_id", "unknown")
    task_output_dir = output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = task_output_dir / "reference"
    ref_files = await download_reference_files(task, ref_dir)
    runtime_result = await run_task_with_runtime(
        runtime=runtime,
        prompt=task.get("prompt", ""),
        ref_files=ref_files,
        task_output_dir=task_output_dir,
        model=model,
        api_key=api_key,
        base_url=base_url,
        docker_image=docker_image,
        use_local=use_local,
        visualize=False,
        max_tokens=max_tokens,
    )

    trajectory_path = task_output_dir / "trajectory.jsonl"
    with trajectory_path.open("w", encoding="utf-8") as handle:
        for record in runtime_result.trajectory_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    deliverable_dir = task_output_dir / "deliverables"
    try:
        await download_deliverable_files(task, deliverable_dir)
    except Exception as exc:
        logger.warning("Task %s: failed to download deliverable files: %s", task_id, exc)

    grade_result = None
    try:
        grade_result = await grade_task(
            task=task,
            output_dir=task_output_dir,
            model=model,
            api_key=api_key,
            base_url=base_url,
            deliverable_dir=deliverable_dir,
        )
    except Exception as exc:
        logger.exception("Task %s: grading failed: %s", task_id, exc)

    output_files = [
        str(path.relative_to(task_output_dir))
        for path in task_output_dir.rglob("*")
        if path.is_file() and not path.is_relative_to(ref_dir) and path.name != "trajectory.jsonl"
    ]

    return {
        "task_id": task_id,
        "sector": task.get("sector", ""),
        "occupation": task.get("occupation", ""),
        "runtime": runtime,
        "success": runtime_result.success,
        "reason": runtime_result.reason,
        "reported_paths": runtime_result.reported_paths,
        "output_files": output_files,
        "token_usage": {
            "input": runtime_result.token_usage.input,
            "answer": runtime_result.token_usage.answer,
            "reasoning": runtime_result.token_usage.reasoning,
        },
        "error": runtime_result.error,
        "score": grade_result.score if grade_result else None,
        "max_score": grade_result.max_score if grade_result else None,
        "rubric_results": [r.model_dump() for r in grade_result.rubric_results] if grade_result else None,
        "grading_token_usage": grade_result.grading_token_usage if grade_result else None,
    }


async def _run_all(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    if results_path.exists() and not args.resume:
        results_path.unlink()

    task_ids = _load_task_ids(args.task_ids, args.task_ids_file)
    tasks = load_gdpval_tasks(split=args.split, task_ids=task_ids, max_tasks=args.max_tasks)
    logger.info("Loaded %d tasks for runtime=%s", len(tasks), args.runtime)

    if not tasks:
        logger.warning("No tasks selected")
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()

    async def _wrapped(task: dict[str, Any]) -> None:
        async with semaphore:
            task_id = task.get("task_id", "unknown")
            logger.info("Starting %s", task_id)
            try:
                result = await _run_one(
                    task,
                    output_dir=output_dir,
                    runtime=args.runtime,
                    model=args.model,
                    api_key=args.api_key,
                    base_url=args.base_url,
                    docker_image=args.docker_image,
                    use_local=args.local,
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                logger.exception("Task %s failed", task_id)
                result = {
                    "task_id": task_id,
                    "sector": task.get("sector", ""),
                    "occupation": task.get("occupation", ""),
                    "runtime": args.runtime,
                    "success": False,
                    "reason": "Task failed with an exception.",
                    "reported_paths": [],
                    "output_files": [],
                    "token_usage": {"input": 0, "answer": 0, "reasoning": 0},
                    "error": str(exc),
                    "score": None,
                    "max_score": None,
                    "rubric_results": None,
                    "grading_token_usage": None,
                }
            async with write_lock:
                with results_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            status = "OK" if result.get("success") else "FAIL"
            logger.info("Finished %s [%s]", task_id, status)

    await asyncio.gather(*(_wrapped(task) for task in tasks))

    total_score = 0
    total_max = 0
    completed = 0
    with results_path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("score") is not None:
                total_score += int(record["score"])
                total_max += int(record["max_score"])
                completed += 1
    logger.info(
        "Done. runtime=%s scored=%s/%s tasks=%s results=%s",
        args.runtime,
        total_score,
        total_max,
        completed,
        results_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GDPVal baseline for a selected runtime adapter")
    parser.add_argument("--runtime", choices=SUPPORTED_RUNTIMES, required=True)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--task-ids-file", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--docker-image", default="python:3.12-slim")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if not args.api_key:
        logger.warning("No API key provided. Set OPENAI_API_KEY or use --api-key.")

    asyncio.run(_run_all(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

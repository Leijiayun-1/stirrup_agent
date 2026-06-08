from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def _build_run_dir(output_root: Path) -> Path:
    branch = os.environ.get("AUTORESEARCH_BRANCH", "detached").replace("/", "_")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / branch / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def compute_metric(results_path: Path, benchmark: str) -> int:
    total = 0
    with results_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if benchmark == "gdpval":
                score = record.get("score")
                if score is not None:
                    total += int(score)
            elif record.get("success") or record.get("status") == "completed":
                total += 1
    return total


def _build_command(args: argparse.Namespace, run_dir: Path) -> list[str]:
    if args.benchmark == "gdpval":
        command = [
            sys.executable,
            "-m",
            "evals.gdpval",
            "--grade",
            "--output-dir",
            str(run_dir),
            "--concurrency",
            str(args.concurrency),
            "--model",
            args.model,
            "--grading-model",
            args.grading_model,
        ]
        if args.task_ids_file:
            command.extend(["--task-ids-file", args.task_ids_file])
        if args.max_tasks is not None:
            command.extend(["--max-tasks", str(args.max_tasks)])
        if args.max_tokens is not None:
            command.extend(["--max-tokens", str(args.max_tokens)])
        if args.split:
            command.extend(["--split", args.split])
        if args.local:
            command.append("--local")
        if args.base_url:
            command.extend(["--base-url", args.base_url])
        if args.api_key:
            command.extend(["--api-key", args.api_key])
        if args.grading_base_url:
            command.extend(["--grading-base-url", args.grading_base_url])
        if args.grading_api_key:
            command.extend(["--grading-api-key", args.grading_api_key])
        return command

    command = [
        sys.executable,
        "-m",
        "evals.agentif_oneday",
        "--output-dir",
        str(run_dir),
        "--concurrency",
        str(args.concurrency),
        "--model",
        args.model,
        "--suite",
        args.suite,
        "--env-file",
        args.env_file,
        "--client-timeout-seconds",
        str(args.client_timeout_seconds),
        "--web-timeout-seconds",
        str(args.web_timeout_seconds),
    ]
    if args.task_ids_file:
        command.extend(["--question-ids-file", args.task_ids_file])
    if args.max_tasks is not None:
        command.extend(["--max-tasks", str(args.max_tasks)])
    if args.data_root:
        command.extend(["--data-root", args.data_root])
    if args.task_jsonl:
        command.extend(["--task-jsonl", args.task_jsonl])
    if args.attachment_dir:
        command.extend(["--attachment-dir", args.attachment_dir])
    if args.attachment_search_root:
        command.extend(["--attachment-search-root", args.attachment_search_root])
    if args.max_turns is not None:
        command.extend(["--max-turns", str(args.max_turns)])
    if args.base_url:
        command.extend(["--base-url", args.base_url])
    if args.api_key:
        command.extend(["--api-key", args.api_key])
    if args.brave_api_key:
        command.extend(["--brave-api-key", args.brave_api_key])
    if args.browser_headless is not None:
        command.extend(["--browser-headless", args.browser_headless])
    if args.browser_executable_path:
        command.extend(["--browser-executable-path", args.browser_executable_path])
    if args.browser_cdp_url:
        command.extend(["--browser-cdp-url", args.browser_cdp_url])
    if args.browser_profile_dir:
        command.extend(["--browser-profile-dir", args.browser_profile_dir])
    if args.browser_user_agent:
        command.extend(["--browser-user-agent", args.browser_user_agent])
    if args.browser_timezone:
        command.extend(["--browser-timezone", args.browser_timezone])
    if args.cf_retry_attempts is not None:
        command.extend(["--cf-retry-attempts", str(args.cf_retry_attempts)])
    if args.cf_retry_wait_seconds is not None:
        command.extend(["--cf-retry-wait-seconds", str(args.cf_retry_wait_seconds)])
    if args.include_score_criteria:
        command.append("--include-score-criteria")
    if args.system_prompt_file:
        command.extend(["--system-prompt-file", args.system_prompt_file])
    if args.no_system_prompt:
        command.append("--no-system-prompt")
    if args.overwrite:
        command.append("--overwrite")
    if args.dry_run:
        command.append("--dry-run")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description="Thin autoresearch wrapper around Stirrup evaluation entrypoints")
    parser.add_argument("--benchmark", choices=["gdpval", "agentif_oneday"], default="gdpval")
    parser.add_argument("--task-ids-file", default=None, help="Task/question ID file, depending on benchmark")
    parser.add_argument("--output-root", default="logs/autoresearch")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Exact run output directory; bypasses output-root/branch/timestamp layout",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--grading-model", default=os.environ.get("OPENAI_MODEL", "gpt-4o"))
    parser.add_argument("--grading-base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--grading-api-key", default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--suite", default="all")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--task-jsonl", default=None)
    parser.add_argument("--attachment-dir", default=None)
    parser.add_argument("--attachment-search-root", default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--client-timeout-seconds", type=int, default=1800)
    parser.add_argument("--web-timeout-seconds", type=int, default=180)
    parser.add_argument("--brave-api-key", default=None)
    parser.add_argument("--browser-headless", default=None)
    parser.add_argument("--browser-executable-path", default=None)
    parser.add_argument("--browser-cdp-url", default=None)
    parser.add_argument("--browser-profile-dir", default=None)
    parser.add_argument("--browser-user-agent", default=None)
    parser.add_argument("--browser-timezone", default=None)
    parser.add_argument("--cf-retry-attempts", type=int, default=None)
    parser.add_argument("--cf-retry-wait-seconds", type=int, default=None)
    parser.add_argument("--include-score-criteria", action="store_true")
    parser.add_argument("--system-prompt-file", default=None)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.output_dir:
        run_dir = Path(args.output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_root = Path(args.output_root)
        run_dir = _build_run_dir(output_root)
    results_path = run_dir / "results.jsonl"
    if results_path.exists():
        results_path.unlink()

    command = _build_command(args, run_dir)

    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.run(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    if process.returncode != 0:
        print(f"adapter_failed_returncode={process.returncode}", file=sys.stderr)
        return process.returncode

    if not results_path.exists():
        print("adapter_missing_results_jsonl", file=sys.stderr)
        return 2

    metric = compute_metric(results_path, args.benchmark)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"run_dir={run_dir}\n")
        log_file.write(f"log_path={log_path}\n")
        log_file.write(f"metric={metric}\n")
    print(f"run_dir={run_dir}")
    print(f"log_path={log_path}")
    print(f"metric={metric}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

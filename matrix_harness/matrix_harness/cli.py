from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from .core.files import read_ids_file
from .core.runner import run_combo, run_sweep
from .env import load_env_file
from .grade.agentif import grade_agentif_combo
from .grade.gdpval import grade_gdpval_combo


DEFAULT_AGENTIF_DIR = Path("/home/leijiayun/Stirrup/evals/dataset/agentif_oneday")
DEFAULT_GDPVAL_DIR = Path("/home/leijiayun/Stirrup/evals/dataset/gdpval")
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_GUARD_MODEL = "deepseek-v4-pro"
DEFAULT_GUARD_BASE_URL = "https://api.deepseek.com"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run dataset/framework/guard matrix experiments.")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run one dataset/framework/guard combination.")
    _add_common_args(run_parser)
    run_parser.add_argument("--dataset", choices=["agentifoneday", "gdpval"], required=True)
    run_parser.add_argument("--framework", choices=["stirrup"], required=True)
    run_parser.add_argument("--guard", choices=["off", "plan_solve", "reflexion", "critic", "semantic"], required=True)
    run_parser.add_argument("--dataset-dir", default=None)

    sweep_parser = subparsers.add_parser("sweep", help="Run multiple combinations.")
    _add_common_args(sweep_parser)
    sweep_parser.add_argument("--datasets", default="agentifoneday,gdpval")
    sweep_parser.add_argument("--frameworks", default="stirrup")
    sweep_parser.add_argument("--guards", default="off,semantic")
    sweep_parser.add_argument("--agentifoneday-dir", default=str(DEFAULT_AGENTIF_DIR))
    sweep_parser.add_argument("--gdpval-dir", default=str(DEFAULT_GDPVAL_DIR))

    grade_agentif_parser = subparsers.add_parser(
        "grade-agentif",
        help="Run the official AgentIF-OneDay LLM judge and aggregate scores for one combo directory.",
    )
    grade_agentif_parser.add_argument(
        "--combo-dir",
        required=True,
        help="Combo output dir containing results.jsonl and judge_input/.",
    )
    grade_agentif_parser.add_argument(
        "--official-judge-dir",
        default=None,
        help="Path to AgentIF-OneDay/llm_as_judge_script or a checkout containing it.",
    )
    grade_agentif_parser.add_argument("--judge-model", default=os.environ.get("AGENTIF_JUDGE_MODEL"))
    grade_agentif_parser.add_argument("--max-concurrent", type=int, default=None)
    grade_agentif_parser.add_argument("--max-retries", type=int, default=None)
    grade_agentif_parser.add_argument("--question-ids", nargs="*", default=None)
    grade_agentif_parser.add_argument("--question-ids-file", default=None)
    grade_agentif_parser.add_argument("--agent-names", nargs="*", default=None)
    grade_agentif_parser.add_argument("--raw-score-results", default=None)
    grade_agentif_parser.add_argument("--scored-results", default=None)
    grade_agentif_parser.add_argument("--scored-summary", default=None)
    grade_agentif_parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Do not call the official judge; aggregate an existing --raw-score-results JSONL instead.",
    )
    grade_agentif_parser.add_argument(
        "--no-overwrite-raw-scores",
        action="store_true",
        help="Fail if the raw official judge output path already exists.",
    )
    grade_agentif_parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Also overwrite combo results.jsonl with score/max_score/rubric_results.",
    )
    grade_agentif_parser.add_argument("--verbose", action="store_true")

    grade_gdpval_parser = subparsers.add_parser(
        "grade-gdpval",
        help="Run the self-built GDPVal rubric LLM judge and aggregate scores for one combo directory.",
    )
    grade_gdpval_parser.add_argument(
        "--combo-dir",
        required=True,
        help="Combo output dir containing results.jsonl and judge_input/.",
    )
    grade_gdpval_parser.add_argument(
        "--llm-score-dir",
        default=None,
        help="Path to AgentIF-OneDay/llm_as_judge_script or a checkout containing it.",
    )
    grade_gdpval_parser.add_argument(
        "--judge-model",
        default=os.environ.get("GDPVAL_JUDGE_MODEL") or os.environ.get("AGENTIF_JUDGE_MODEL"),
    )
    grade_gdpval_parser.add_argument("--max-concurrent", type=int, default=None)
    grade_gdpval_parser.add_argument("--max-retries", type=int, default=None)
    grade_gdpval_parser.add_argument("--question-ids", nargs="*", default=None)
    grade_gdpval_parser.add_argument("--question-ids-file", default=None)
    grade_gdpval_parser.add_argument("--agent-names", nargs="*", default=None)
    grade_gdpval_parser.add_argument("--raw-score-results", default=None)
    grade_gdpval_parser.add_argument("--scored-results", default=None)
    grade_gdpval_parser.add_argument("--scored-summary", default=None)
    grade_gdpval_parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Do not call the LLM judge; aggregate an existing --raw-score-results JSONL instead.",
    )
    grade_gdpval_parser.add_argument(
        "--no-overwrite-raw-scores",
        action="store_true",
        help="Fail if the raw GDPVal judge output path already exists.",
    )
    grade_gdpval_parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Also overwrite combo results.jsonl with score/max_score/rubric_results.",
    )
    grade_gdpval_parser.add_argument("--verbose", action="store_true")

    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", default="train")
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument("--task-ids-file", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--output-dir", default="matrix_outputs")
    parser.add_argument("--model", default=os.environ.get("MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--api-key", default=os.environ.get("API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--guard-model", default=os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL))
    parser.add_argument("--guard-api-key", default=os.environ.get("GUARD_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--guard-base-url", default=os.environ.get("GUARD_BASE_URL", DEFAULT_GUARD_BASE_URL))
    parser.add_argument("--guard-max-output-tokens", type=int, default=None)
    parser.add_argument("--docker-image", default="python:3.12-slim")
    parser.add_argument("--http-proxy", default=os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy"))
    parser.add_argument("--https-proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    parser.add_argument("--brave-api-key", default=os.environ.get("BRAVE_API_KEY"))
    parser.add_argument("--serper-api-key", default=os.environ.get("SERPER_API_KEY"))
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--agent-name-prefix", default="Matrix")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])


async def _main_async(args: argparse.Namespace) -> None:
    if args.command == "grade-gdpval":
        question_ids = read_ids_file(args.question_ids_file)
        if args.question_ids:
            question_ids = (question_ids or []) + args.question_ids
        summary = await grade_gdpval_combo(
            combo_dir=Path(args.combo_dir),
            llm_score_dir=Path(args.llm_score_dir) if args.llm_score_dir else None,
            model=args.judge_model,
            max_concurrent=args.max_concurrent,
            max_retries=args.max_retries,
            question_ids=question_ids,
            agent_names=args.agent_names,
            raw_score_results_path=Path(args.raw_score_results) if args.raw_score_results else None,
            scored_results_path=Path(args.scored_results) if args.scored_results else None,
            summary_path=Path(args.scored_summary) if args.scored_summary else None,
            run_judge=not args.skip_judge,
            overwrite_raw_scores=not args.no_overwrite_raw_scores,
            overwrite_results=args.overwrite_results,
            verbose=args.verbose,
        )
        print("GDPVal scored summary:")
        print(summary)
        return

    if args.command == "grade-agentif":
        question_ids = read_ids_file(args.question_ids_file)
        if args.question_ids:
            question_ids = (question_ids or []) + args.question_ids
        summary = await grade_agentif_combo(
            combo_dir=Path(args.combo_dir),
            official_judge_dir=Path(args.official_judge_dir) if args.official_judge_dir else None,
            model=args.judge_model,
            max_concurrent=args.max_concurrent,
            max_retries=args.max_retries,
            question_ids=question_ids,
            agent_names=args.agent_names,
            raw_score_results_path=Path(args.raw_score_results) if args.raw_score_results else None,
            scored_results_path=Path(args.scored_results) if args.scored_results else None,
            summary_path=Path(args.scored_summary) if args.scored_summary else None,
            run_judge=not args.skip_judge,
            overwrite_raw_scores=not args.no_overwrite_raw_scores,
            overwrite_results=args.overwrite_results,
            verbose=args.verbose,
        )
        print("AgentIF scored summary:")
        print(summary)
        return

    task_ids = read_ids_file(args.task_ids_file)
    if args.task_ids:
        task_ids = (task_ids or []) + args.task_ids

    output_root = Path(args.output_dir).expanduser().resolve()
    common: dict[str, Any] = dict(
        output_root=output_root,
        split=args.split,
        task_ids=task_ids,
        max_tasks=args.max_tasks,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
        use_local=args.local,
        docker_image=args.docker_image,
        max_turns=args.max_turns,
        max_output_tokens=args.max_output_tokens,
        guard_model=args.guard_model,
        guard_api_key=args.guard_api_key,
        guard_base_url=args.guard_base_url,
        guard_max_output_tokens=args.guard_max_output_tokens,
        agent_name_prefix=args.agent_name_prefix,
        http_proxy=args.http_proxy,
        https_proxy=args.https_proxy,
        brave_api_key=args.brave_api_key,
        serper_api_key=args.serper_api_key,
    )

    if args.command == "run":
        await run_combo(
            dataset=args.dataset,
            framework=args.framework,
            guard=args.guard,
            dataset_dir=_dataset_dir_for_run(args.dataset, args.dataset_dir),
            **common,
        )
        return

    if args.command == "sweep":
        frameworks = _split_csv(args.frameworks)
        _require_stirrup_only(frameworks)
        await run_sweep(
            datasets=_split_csv(args.datasets),
            frameworks=frameworks,
            guards=_split_csv(args.guards),
            dataset_dirs={
                "agentifoneday": Path(args.agentifoneday_dir).expanduser().resolve(),
                "gdpval": Path(args.gdpval_dir).expanduser().resolve(),
            },
            **common,
        )
        return

    raise ValueError("Choose a subcommand: run, sweep, grade-agentif, or grade-gdpval.")


def _require_stirrup_only(frameworks: list[str]) -> None:
    unsupported = [item for item in frameworks if item.strip().lower().replace("-", "_") != "stirrup"]
    if unsupported:
        raise SystemExit(
            "error: the final AAAI experiment plan is Stirrup-only; unsupported framework(s): "
            + ", ".join(unsupported)
        )


def _dataset_dir_for_run(dataset: str, value: str | None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    if dataset == "agentifoneday":
        return DEFAULT_AGENTIF_DIR
    if dataset == "gdpval":
        return DEFAULT_GDPVAL_DIR
    raise ValueError(f"No default dataset dir for {dataset}")


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    load_env_file()
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, getattr(args, "log_level", "INFO")),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(_main_async(args))

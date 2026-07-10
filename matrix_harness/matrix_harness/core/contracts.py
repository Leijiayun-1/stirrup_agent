from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol


DatasetName = Literal["agentifoneday", "gdpval"]
FrameworkName = Literal["stirrup"]
GuardMode = Literal["off", "plan_solve", "reflexion", "critic", "semantic"]


@dataclass
class TokenUsageSummary:
    input: int = 0
    output: int = 0
    reasoning: int = 0

    @property
    def total(self) -> int:
        return self.input + self.output + self.reasoning


@dataclass
class GuardMetrics:
    control_patches: int = 0
    helper_calls: int = 0
    helper_input_tokens: int = 0
    helper_output_tokens: int = 0
    helper_reasoning_tokens: int = 0
    state_variables: int = 0
    planned_total: int = 0
    planned_satisfied: int = 0
    evidence_records: int = 0
    repair_requests: int = 0
    stale_events: int = 0
    rollback_events: int = 0
    circuit_breaker_events: int = 0
    checkpoint_patches: int = 0
    delta_patches: int = 0


@dataclass
class TaskPackage:
    task_id: str
    dataset: str
    prompt: str
    input_files: list[Path] = field(default_factory=list)
    expected_output_stems: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def uploaded_file_names(self) -> list[str]:
        return [path.name for path in self.input_files]


@dataclass
class RunConfig:
    dataset: str
    framework: str
    guard: GuardMode
    model: str
    output_dir: Path
    api_key: str | None = None
    base_url: str | None = None
    docker_image: str = "python:3.12-slim"
    use_local: bool = False
    max_turns: int = 30
    max_output_tokens: int | None = None
    guard_model: str = "deepseek-v4-pro"
    guard_api_key: str | None = None
    guard_base_url: str | None = "https://api.deepseek.com"
    guard_max_output_tokens: int | None = None
    agent_name_prefix: str = "Matrix"
    http_proxy: str | None = None
    https_proxy: str | None = None
    brave_api_key: str | None = None
    serper_api_key: str | None = None


@dataclass
class RunResult:
    task_id: str
    dataset: str
    framework: str
    guard: GuardMode
    agent_name: str
    success: bool
    reason: str
    answer_text: str = ""
    output_files: list[str] = field(default_factory=list)
    attachment_filenames: list[str] = field(default_factory=list)
    token_usage: TokenUsageSummary = field(default_factory=TokenUsageSummary)
    score: float | None = None
    max_score: float | None = None
    guard_metrics: GuardMetrics | None = None
    error: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["token_usage"] = asdict(self.token_usage)
        payload["guard_metrics"] = asdict(self.guard_metrics) if self.guard_metrics else None
        return payload


@dataclass
class DatasetLoadConfig:
    dataset_dir: Path
    split: str = "train"
    task_ids: list[str] | None = None
    max_tasks: int | None = None


class DatasetAdapter(Protocol):
    name: str

    def load_tasks(self, config: DatasetLoadConfig) -> list[TaskPackage]:
        ...

    async def prepare_task(self, task: TaskPackage, task_output_dir: Path) -> TaskPackage:
        ...

    def write_post_run_artifacts(
        self,
        *,
        tasks: list[TaskPackage],
        results: list[RunResult],
        output_dir: Path,
        run_root: Path,
    ) -> None:
        ...


class FrameworkAdapter(Protocol):
    name: str

    async def run_task(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        ...

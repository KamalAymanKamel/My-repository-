from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model: str
    tier: str = "balanced"
    strengths: tuple[str, ...] = ()
    input_price_per_m: float = 0.0
    output_price_per_m: float = 0.0
    max_tokens: int | None = None
    api: str = "responses"  # OpenAI only: responses or chat

    def estimated_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_price_per_m
            + output_tokens * self.output_price_per_m
        ) / 1_000_000


@dataclass(frozen=True)
class TaskProfile:
    task_type: str
    complexity: str
    estimated_input_tokens: int
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RouteDecision:
    selected: ModelSpec
    profile: TaskProfile
    fallback_chain: list[ModelSpec]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": asdict(self.selected),
            "profile": asdict(self.profile),
            "fallback_chain": [asdict(m) for m in self.fallback_chain],
            "reason": self.reason,
        }


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    model_alias: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubTask:
    title: str
    prompt: str
    task_type: str | None = None
    complexity: str | None = None


@dataclass
class SplitResult:
    subtasks: list[SubTask]
    results: list[LLMResponse]
    synthesis: LLMResponse | None = None

    @property
    def total_cost_usd(self) -> float:
        items = list(self.results) + ([self.synthesis] if self.synthesis else [])
        return sum(r.cost_usd for r in items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtasks": [asdict(s) for s in self.subtasks],
            "results": [r.to_dict() for r in self.results],
            "synthesis": self.synthesis.to_dict() if self.synthesis else None,
            "total_cost_usd": round(self.total_cost_usd, 8),
        }


class BudgetExceededError(RuntimeError):
    pass


class AllModelsFailedError(RuntimeError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("All candidate models failed:\n- " + "\n- ".join(errors))

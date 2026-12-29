from __future__ import annotations

import hashlib
import re
from typing import Any

from .config import load_config
from .providers import AnthropicProvider, OpenAIProvider
from .types import (
    AllModelsFailedError, BudgetExceededError, LLMResponse, ModelSpec,
    RouteDecision, TaskProfile,
)

TASK_TYPES = {
    "coding", "math", "reasoning", "architecture", "writing", "translation",
    "summarization", "extraction", "classification", "simple_qa", "general",
}
TIERS = ("cheap", "balanced", "premium")

# Arabic + English signals. Matching stays 100% local: zero LLM tokens spent on routing.
_PATTERNS: dict[str, str] = {
    "coding": r"\b(code|coding|debug|bug|python|javascript|typescript|sql|api|function|class|regex|compile|git|test)\b|```|كود|برمج|ديباج|بايثون|جافاسكريبت|دالة|باگ|بغ",
    "math": r"\b(calculate|integral|derivative|equation|matrix|algebra|probability|math)\b|[∫∑√]|\d+\s*[+\-*/^]\s*\d+|رياض|معادل|تفاضل|تكامل|احسب",
    "architecture": r"\b(architecture|microservices|distributed|system design|scalability|high availability|database schema)\b|معمار|هيكلة|سكالابيليتي|أنظمة موزعة",
    "reasoning": r"\b(why|prove|trade-?off|compare and contrast|analyze|analyse|root cause|evaluate)\b|ليه|لماذا|حلل|قارن|برهن|تحليل",
    "translation": r"\b(translate|translation)\b|ترجم",
    "summarization": r"\b(summari[sz]e|summary|tl;dr|key points)\b|لخص|تلخيص|ملخص",
    "extraction": r"\b(extract|json schema|structured data|entities)\b|استخرج|استخراج|بيانات منظمة",
    "classification": r"\b(classify|label|sentiment|categorize)\b|صنف|تصنيف|تحليل مشاعر",
    "writing": r"\b(write|rewrite|draft|blog post|email|essay|story|copywriting)\b|اكتب|صياغ|إعادة صياغة|مقال|رسالة|إيميل",
    "simple_qa": r"^(what is|who is|when did|define|ما هو|ما هي|مين|امتى|عرف)\b",
}


class ModelRouter:
    def __init__(
        self, config_path: str | None = None,
        providers: dict[str, Any] | None = None,
    ):
        self.models, self.settings = load_config(config_path)
        self._providers = providers or {}

    def _provider(self, name: str):
        if name not in self._providers:
            self._providers[name] = (
                OpenAIProvider() if name == "openai" else AnthropicProvider()
            )
        return self._providers[name]

    def classify(
        self, prompt: str, task_type: str | None = None, complexity: str | None = None,
    ) -> TaskProfile:
        if task_type and task_type not in TASK_TYPES:
            raise ValueError(f"Unknown task_type '{task_type}'. Choose from {sorted(TASK_TYPES)}")
        text = prompt.strip()
        lower = text.lower()
        scores = {kind: float(len(re.findall(pat, lower, flags=re.I | re.M)) * 2)
                  for kind, pat in _PATTERNS.items()}
        # Code fences are a stronger signal than passing mentions of "code".
        if "```" in text:
            scores["coding"] += 5
        detected = task_type or max(scores, key=scores.get)
        if task_type is None and scores[detected] == 0:
            detected = "general"

        approx_tokens = max(1, int(len(text) / 3.2))
        complexity_score = 0.0
        if approx_tokens > 900:
            complexity_score += 1
        if approx_tokens > 3000:
            complexity_score += 2
        complexity_score += scores.get("reasoning", 0) * 0.35
        complexity_score += scores.get("architecture", 0) * 0.5
        if re.search(r"\b(step[- ]by[- ]step|prove|production|multi-tenant|optimize)\b|بالتفصيل|خطوة بخطوة|تجاري", lower):
            complexity_score += 2
        if len(text) < 180 and scores.get("reasoning", 0) == 0 and complexity_score == 0:
            complexity_score -= 1

        if complexity is None:
            if complexity_score <= 1:
                complexity = "simple"
            elif complexity_score <= 4:
                complexity = "medium"
            else:
                complexity = "complex"
        elif complexity not in {"simple", "medium", "complex"}:
            raise ValueError("complexity must be simple, medium, or complex")
        return TaskProfile(detected, complexity, approx_tokens, scores)

    def _desired_tier(self, profile: TaskProfile) -> str:
        if profile.task_type in {"classification", "extraction", "translation", "simple_qa"}:
            return "cheap" if profile.complexity != "complex" else "balanced"
        if profile.task_type == "summarization":
            return "cheap" if profile.complexity == "simple" else "balanced"
        if profile.task_type in {"math", "reasoning", "architecture"}:
            return "premium" if profile.complexity == "complex" else "balanced"
        if profile.task_type == "coding":
            return "cheap" if profile.complexity == "simple" and profile.estimated_input_tokens < 150 else "balanced"
        return {"simple": "cheap", "medium": "balanced", "complex": "premium"}[profile.complexity]

    def route(
        self, prompt: str, task_type: str | None = None,
        complexity: str | None = None, provider: str | None = None,
        model: str | None = None,
    ) -> RouteDecision:
        profile = self.classify(prompt, task_type, complexity)
        desired = self._desired_tier(profile)
        desired_rank = TIERS.index(desired)
        candidates = [
            m for m in self.models.values()
            if (provider is None or m.provider == provider) and (model is None or m.name == model)
        ]
        if not candidates:
            raise ValueError("No configured model matches the requested provider/model")

        def score(m: ModelSpec) -> tuple[float, int]:
            rank = TIERS.index(m.tier)
            penalty = abs(rank - desired_rank) * 3.0
            if rank < desired_rank:
                penalty += 2.5  # avoid under-powering a hard task just to save pennies
            strength_bonus = 5.0 if profile.task_type in m.strengths else (1.0 if "general" in m.strengths else 0.0)
            price_penalty = (m.input_price_per_m + m.output_price_per_m) * 0.015
            stable_jitter = int(hashlib.sha256((prompt + m.name).encode()).hexdigest()[:4], 16) / 65535 * 0.15
            return strength_bonus - penalty - price_penalty + stable_jitter, -rank

        ranked = sorted(candidates, key=score, reverse=True)
        if model:
            selected = next(m for m in ranked if m.name == model)
            ranked = [selected] + [m for m in ranked if m.name != selected]
        else:
            selected = ranked[0]
        allow_cross = bool(self.settings.get("allow_cross_tier_fallback", True))
        fallbacks = [
            m for m in ranked if m.name != selected.name
            and (allow_cross or m.tier == selected.tier)
        ]
        reason = (
            f"{profile.task_type} / {profile.complexity} -> target tier {desired}; "
            f"selected {selected.name} (strengths={', '.join(selected.strengths) or '-'})"
        )
        return RouteDecision(selected, profile, fallbacks, reason)

    def run(
        self, prompt: str, system: str | None = None,
        task_type: str | None = None, complexity: str | None = None,
        provider: str | None = None, model: str | None = None,
        max_tokens: int | None = None, max_cost_usd: float | None = None,
    ) -> LLMResponse:
        decision = self.route(prompt, task_type, complexity, provider, model)
        chain = [decision.selected] + decision.fallback_chain
        max_out = max_tokens or decision.selected.max_tokens or int(self.settings.get("max_tokens", 1200))
        if max_cost_usd is not None:
            # Worst-case output allowance + conservative input estimate.
            estimated_in = max(decision.profile.estimated_input_tokens, len(prompt) // 2)
            ceiling = chain[0].estimated_cost(estimated_in, max_out)
            if ceiling > max_cost_usd:
                raise BudgetExceededError(
                    f"Estimated worst-case cost ${ceiling:.6f} exceeds budget ${max_cost_usd:.6f}"
                )
        errors: list[str] = []
        attempts: list[str] = []
        temperature = self.settings.get("temperature")
        for spec in chain:
            spec_max = max_tokens or spec.max_tokens or int(self.settings.get("max_tokens", 1200))
            attempts.append(spec.name)
            try:
                result = self._provider(spec.provider).generate(
                    spec, prompt, system, spec_max, temperature
                )
                result.attempts = list(attempts)
                return result
            except Exception as exc:  # fallback across models/providers on API failure
                errors.append(f"{spec.name} ({spec.model}): {type(exc).__name__}: {exc}")
        raise AllModelsFailedError(errors)

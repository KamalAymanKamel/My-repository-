from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .types import ModelSpec

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")

DEFAULT_CONFIG: dict[str, Any] = {
    "settings": {
        "max_tokens": 1200,
        "temperature": None,
        "max_workers": 4,
        "allow_cross_tier_fallback": True,
        "planner_model": "openai-balanced",
        "synthesis_model": "anthropic-balanced",
    },
    "models": {
        "openai-cheap": {
            "provider": "openai", "model": "gpt-6-luna", "tier": "cheap",
            "strengths": ["classification", "extraction", "summarization", "translation", "simple_qa"],
            "input_price_per_m": 0.10, "output_price_per_m": 0.50,
        },
        "anthropic-cheap": {
            "provider": "anthropic", "model": "claude-haiku-5-5", "tier": "cheap",
            "strengths": ["classification", "extraction", "summarization", "translation", "writing"],
            "input_price_per_m": 0.10, "output_price_per_m": 0.50,
        },
        "openai-balanced": {
            "provider": "openai", "model": "gpt-6.1-terra", "tier": "balanced",
            "strengths": ["general", "writing", "coding", "summarization"],
            "input_price_per_m": 1.0, "output_price_per_m": 5.0,
        },
        "anthropic-balanced": {
            "provider": "anthropic", "model": "claude-sonnet-5-6", "tier": "balanced",
            "strengths": ["coding", "reasoning", "writing", "architecture"],
            "input_price_per_m": 2.0, "output_price_per_m": 10.0,
        },
        "openai-premium": {
            "provider": "openai", "model": "gpt-6.3-astra", "tier": "premium",
            "strengths": ["reasoning", "math", "coding", "architecture"],
            "input_price_per_m": 8.0, "output_price_per_m": 40.0,
        },
        "anthropic-premium": {
            "provider": "anthropic", "model": "claude-opus-5-6", "tier": "premium",
            "strengths": ["coding", "reasoning", "architecture", "writing"],
            "input_price_per_m": 4.0, "output_price_per_m": 20.0,
        },
    },
}


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2) or ""
            return os.getenv(var, default)
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> tuple[dict[str, ModelSpec], dict[str, Any]]:
    data: dict[str, Any] = {}
    if path:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    merged = _expand_env(_merge(DEFAULT_CONFIG, data))
    settings = merged["settings"]
    # Optional explicit env overrides are handy in CI/containers.
    env_map = {
        "openai-cheap": "OPENAI_CHEAP_MODEL",
        "anthropic-cheap": "ANTHROPIC_CHEAP_MODEL",
        "openai-balanced": "OPENAI_BALANCED_MODEL",
        "anthropic-balanced": "ANTHROPIC_BALANCED_MODEL",
        "openai-premium": "OPENAI_PREMIUM_MODEL",
        "anthropic-premium": "ANTHROPIC_PREMIUM_MODEL",
    }
    models: dict[str, ModelSpec] = {}
    for alias, raw in merged["models"].items():
        if not isinstance(raw, dict) or "provider" not in raw or "model" not in raw:
            raise ValueError(f"Model '{alias}' must define provider and model")
        provider = str(raw["provider"]).lower()
        if provider not in {"openai", "anthropic"}:
            raise ValueError(f"Unsupported provider '{provider}' for model '{alias}'")
        model_id = os.getenv(env_map.get(alias, ""), raw["model"])
        tier = raw.get("tier", "balanced")
        if tier not in {"cheap", "balanced", "premium"}:
            raise ValueError(f"Invalid tier '{tier}' for model '{alias}'")
        models[alias] = ModelSpec(
            name=alias,
            provider=provider,
            model=model_id,
            tier=tier,
            strengths=tuple(raw.get("strengths", ())),
            input_price_per_m=float(raw.get("input_price_per_m", 0)),
            output_price_per_m=float(raw.get("output_price_per_m", 0)),
            max_tokens=raw.get("max_tokens"),
            api=raw.get("api", "responses"),
        )
    return models, settings

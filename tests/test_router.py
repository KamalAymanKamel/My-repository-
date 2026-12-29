import json
from types import SimpleNamespace

import pytest

from model_router import BudgetExceededError, ModelRouter, split_task
from model_router.providers import AnthropicProvider, OpenAIProvider


class FakeProvider:
    def __init__(self, fail_models=(), planner_text=None):
        self.fail_models = set(fail_models)
        self.calls = []
        self.planner_text = planner_text

    def generate(self, spec, prompt, system, max_tokens, temperature):
        self.calls.append((spec.name, prompt))
        if spec.name in self.fail_models:
            raise RuntimeError("simulated outage")
        from model_router.types import LLMResponse
        text = self.planner_text if self.planner_text is not None else f"ok from {spec.name}"
        return LLMResponse(text, spec.model, spec.provider, spec.name, 100, 20, spec.estimated_cost(100, 20))


def test_classification_arabic_and_english():
    r = ModelRouter()
    assert r.classify("ترجم الجملة دي للإنجليزي").task_type == "translation"
    assert r.classify("Fix this Python function and debug the bug").task_type == "coding"
    assert r.classify("لخص المقال التالي").task_type == "summarization"


def test_routing_uses_cheap_for_classification_and_premium_for_hard_math():
    r = ModelRouter()
    d1 = r.route("Classify sentiment as positive or negative", task_type="classification", complexity="simple")
    assert d1.selected.tier == "cheap"
    d2 = r.route("Prove this theorem step by step and analyze edge cases", task_type="math", complexity="complex")
    assert d2.selected.tier == "premium"


def test_cross_provider_distribution_for_equal_tier_tasks():
    r = ModelRouter()
    selected = {r.route(f"Summarize customer note number {i}", task_type="summarization", complexity="simple").selected.provider for i in range(20)}
    assert selected == {"openai", "anthropic"}


def test_fallback_across_models():
    fake = FakeProvider()
    r = ModelRouter(providers={"openai": fake, "anthropic": fake})
    first = r.route("Translate hello", task_type="translation", complexity="simple").selected
    failing = FakeProvider(fail_models={first.name})
    r = ModelRouter(providers={"openai": failing, "anthropic": failing})
    out = r.run("Translate hello", task_type="translation", complexity="simple")
    assert first.name in out.attempts[0]
    assert out.attempts[-1] == out.model_alias
    assert len(out.attempts) >= 2


def test_budget_guard_blocks_before_api_call():
    fake = FakeProvider()
    r = ModelRouter(providers={"openai": fake, "anthropic": fake})
    with pytest.raises(BudgetExceededError):
        r.run("Hard proof", task_type="math", complexity="complex", max_cost_usd=0.0000001)
    assert fake.calls == []


def test_local_split_runs_in_parallel_without_planner_tokens():
    fake = FakeProvider()
    r = ModelRouter(providers={"openai": fake, "anthropic": fake})
    res = split_task(r, "1. Translate this text\n2. Summarize this note\n3. Extract emails")
    assert len(res.subtasks) == 3
    assert len(res.results) == 3
    assert all(len(call[0]) > 0 for call in fake.calls)


def test_planner_json_and_synthesis():
    plan = json.dumps([
        {"title": "A", "prompt": "Translate hello", "task_type": "translation", "complexity": "simple"},
        {"title": "B", "prompt": "Summarize world", "task_type": "summarization", "complexity": "simple"},
    ])
    fake = FakeProvider(planner_text=plan)
    r = ModelRouter(providers={"openai": fake, "anthropic": fake})
    res = split_task(r, "Do two things", use_planner=True, synthesize=True)
    assert len(res.results) == 2
    assert res.synthesis is not None
    assert res.total_cost_usd > 0


def test_openai_responses_adapter_and_cost():
    fake_client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        output_text="hello", usage=SimpleNamespace(input_tokens=1000, output_tokens=200)
    )))
    p = OpenAIProvider(client=fake_client)
    spec = ModelRouter().models["openai-cheap"]
    out = p.generate(spec, "hi", "be brief", 100, None)
    assert out.text == "hello"
    assert out.cost_usd == pytest.approx(0.0002)


def test_anthropic_adapter_joins_text_blocks():
    fake_client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="مرحبا"), SimpleNamespace(type="tool_use")],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
    )))
    p = AnthropicProvider(client=fake_client)
    spec = ModelRouter().models["anthropic-cheap"]
    out = p.generate(spec, "hi", None, 100, None)
    assert out.text == "مرحبا"
    assert out.cost_usd == pytest.approx(0.00035)

# ModelRouter

> Route every task to the right OpenAI or Anthropic model — without spending LLM tokens just to decide which LLM to use.

ModelRouter is a small Python library + CLI that classifies tasks **locally**, picks a model tier (`cheap`, `balanced`, `premium`) based on task type, complexity, model strengths, and configured token prices, and falls back automatically if a model fails.

It also supports **task splitting**: break a large goal into independent subtasks, route each subtask separately, and run them concurrently.

## Why this saves money (and when it doesn't)

- Routing is deterministic local scoring (keywords, Arabic/English patterns, code fences, length, and complexity cues): **0 routing tokens**.
- Simple classification, extraction, translation, and short summaries default to cheap models instead of flagship models.
- Each provider is pluggable and model IDs/prices live in YAML, so you can update models without touching code.
- **Honest note:** splitting a task does not magically erase its tokens. You save by avoiding an expensive model for every part and avoiding huge context repetition. Using `--planner` or `--synthesize` adds extra model calls/tokens; use them only when parallelism or quality justifies it.

## Features

- **OpenAI + Anthropic** out of the box (`OpenAI Responses API` and `Anthropic Messages API`; OpenAI Chat Completions optional per model via `api: chat`).
- Arabic + English task classification (`coding`, `math`, `reasoning`, `architecture`, `writing`, `translation`, `summarization`, `extraction`, `classification`, `simple_qa`, `general`).
- Complexity-aware routing: `simple`, `medium`, `complex`.
- Cross-provider fallback when rate limits/outages/model errors happen.
- Per-request worst-case budget guard (`max_cost_usd`).
- Parallel subtask execution (`ThreadPoolExecutor`) with optional local splitting or LLM planning.
- JSONL batch mode, dry-run explanations, and estimated USD cost/token reporting.
- GitHub Actions CI across Python 3.10–3.12.

## Quick start

Requires Python 3.10+ and API keys for whichever providers you use.

```bash
# 1. Clone and install
git clone https://github.com/KamalAymanKamel/My-repository-.git
cd model-router
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

# 2. Set keys (or copy .env.example and load it into your environment)
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# 3. Dry run: see the decision with zero API calls and zero tokens
model-router route "Classify this review as positive or negative: ..." --dry-run

# 4. Run a real task
model-router route "ترجم الجملة دي للإنجليزي: صباح الخير يا عالم" --explain
model-router route "Refactor this Python async function..." --type coding --json
```

### Use your own config

```bash
model-router init                     # creates ./model-router.yaml
model-router models --config model-router.yaml
model-router route "Summarize..." --config model-router.yaml
```

Model names in the default configuration are current examples checked on **2026-12-29** (including `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.3-astra`, `claude-haiku-5-5`, `claude-sonnet-5-6`, `claude-opus-5-6`). Model availability and pricing change: edit `models:` in YAML and verify current provider pricing. Environment variables `OPENAI_CHEAP_MODEL`, `OPENAI_BALANCED_MODEL`, `OPENAI_PREMIUM_MODEL`, `ANTHROPIC_CHEAP_MODEL`, `ANTHROPIC_BALANCED_MODEL`, and `ANTHROPIC_PREMIUM_MODEL` override model IDs without editing YAML.

For an older OpenAI model that needs Chat Completions, add `api: chat` to its YAML entry.

## Split a big task

Zero-planner-token mode: splits numbered/bulleted lines, multiline items, or separated paragraphs locally, then routes each item independently.

```bash
model-router split $'1. Translate the README to Arabic\n2. Write unit tests for parser.py\n3. Summarize the security policy' --json
```

AI planner + parallel workers + optional final merge:

```bash
# --planner spends planner tokens; --synthesize spends one extra synthesis call
model-router split "Research and write a technical launch plan for our API product" \
  --planner --synthesize --max-subtasks 4 --json
```

## JSONL batch

`tasks.jsonl`:

```json
{"prompt":"Extract invoice numbers as JSON: ...","task_type":"extraction","complexity":"simple"}
{"prompt":"Review this distributed queue design","task_type":"architecture","complexity":"complex"}
```

```bash
model-router batch tasks.jsonl --workers 4 --output results.jsonl
```

## Python API

```python
from model_router import ModelRouter, split_task

router = ModelRouter("model-router.yaml")  # omit path to use built-in defaults

decision = router.route("ترجم المقدمة دي", task_type="translation")
print(decision.selected.name, decision.reason)

response = router.run(
    "Extract dates and amounts as JSON from: ...",
    task_type="extraction",
    complexity="simple",
    max_cost_usd=0.05,
)
print(response.text)
print(response.input_tokens, response.output_tokens, response.cost_usd)
print("Fallback attempts:", response.attempts)

result = split_task(router, "1. Translate...\n2. Summarize...", synthesize=False)
print(result.total_cost_usd)
```

### Manual overrides

`router.run(prompt, provider="anthropic", model="anthropic-balanced")` forces a provider or exact model alias; if it fails, remaining configured candidates are tried according to `allow_cross_tier_fallback`.

## Budget guard semantics

`max_cost_usd` checks a conservative **pre-call ceiling**: estimated input tokens plus the full `max_tokens` output allowance, priced with the first candidate's configured rates. It can reject a request whose actual final bill would have been lower, by design. Actual costs reported in `LLMResponse` use token usage returned by the API.

## Architecture

```text
Prompt
  │
  ▼
Local classifier (regex/keywords/length) ──► task_type + complexity + est. tokens
  │
  ▼
Candidate scorer ──► tier fit + strengths + price penalty + stable cross-provider tie-break
  │
  ▼
OpenAIProvider or AnthropicProvider ──► failure? ──► next fallback candidate
```

## Development & tests

Tests use mocked providers and make **no network/API calls**:

```bash
pip install -e ".[dev]"
pytest -q
```

## Security notes

- Never commit `.env` or real API keys (already covered by `.gitignore`).
- Prompts are sent only to the provider of the selected model. Use provider-specific data residency/retention settings where required.
- ModelRouter is an independent community utility, not affiliated with OpenAI or Anthropic.

## MIT License

Free to use, fork, and modify.

---

## شرح سريع بالعربي (باللهجة المصرية بردو 😄)

الفكرة إنك ما تدفعش سعر موديل جامد على كل حاجة حتى لو طلبك «صنّف الجملة دي»:
1. **الراوتر المحلي** يقرأ النوع والتعقيد (ودعم عربي وإنجليزي) من غير ما يبعت prompt لموديل يسأله «أبعت لمين؟» — يعني **صفر توكينز للتوجيه**.
2. المهام الخفيفة زي التصنيف والاستخراج والترجمة والتلخيص القصير بتروح غالبًا لموديلات `cheap`.
3. البرمجة المتوسطة والكتابة لـ`balanced`، والرياضيات والتحليل المعقد والـarchitecture لـ`premium` (مع مراعاة الـstrengths الموجودة في YAML).
4. لو موديل وقع أو ضرب rate limit، يكمل تلقائيًا على اللي بعده (وممكن بين OpenAI وAnthropic).
5. أمر `split` يقسم الشغل لمهام ويشغلها بالتوازي. الوضع العادي بتاعه مجاني التقسيم، أما `--planner` و`--synthesize` بيستخدموا AI وبياخدوا توكينز زيادة، فاستخدمهم لما يكونوا محتاجين.

### تشغيله في 4 خطوات

```bash
pip install -e .
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
model-router route "لخص الخبر ده في 3 نقاط..." --explain
```

> متنساش تعدّل أسماء الموديلات والأسعار في `model-router.yaml` حسب المتاح في حسابك وسعر الوقت الحالي. ما ترفعش مفاتيح API الحقيقية على GitHub؛ استخدم متغيرات البيئة وخلي ملف `.env` محليًا.

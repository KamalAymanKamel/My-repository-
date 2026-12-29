from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from .router import ModelRouter
from .types import LLMResponse, SplitResult, SubTask


def local_subtasks(text: str, max_subtasks: int = 6) -> list[SubTask]:
    """Zero-token splitting for numbered/bulleted lists, multiline tasks, or paragraphs."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned = []
    for line in lines:
        item = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if item:
            cleaned.append(item)
    if len(cleaned) < 2:
        cleaned = [p.strip() for p in re.split(r"(?:\n\s*\n|;|؛)", text) if p.strip()]
    if len(cleaned) < 2:
        return [SubTask(title=text[:60], prompt=text)]
    return [
        SubTask(title=p[:60], prompt=p)
        for p in cleaned[:max_subtasks]
    ]


def _extract_json_array(text: str) -> list[dict]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("Planner did not return a JSON array")
        data = json.loads(cleaned[start:end + 1])
    if isinstance(data, dict):
        data = data.get("subtasks", [])
    if not isinstance(data, list) or not data:
        raise ValueError("Planner returned no subtasks")
    return [x for x in data if isinstance(x, dict) and x.get("prompt")]


def split_task(
    router: ModelRouter, prompt: str, use_planner: bool = False,
    synthesize: bool = False, max_subtasks: int = 6, max_workers: int | None = None,
    system: str | None = None, max_cost_per_subtask_usd: float | None = None,
) -> SplitResult:
    if use_planner:
        planner_prompt = (
            "Break the user's goal into independent, self-contained subtasks that can run in parallel. "
            f"Return ONLY a JSON array with at most {max_subtasks} objects. Each object must have: "
            "title (string), prompt (complete standalone instruction with necessary context, string), "
            "task_type (one of coding, math, reasoning, architecture, writing, translation, summarization, "
            "extraction, classification, simple_qa, general), complexity (simple, medium, or complex).\n\n"
            f"USER GOAL:\n{prompt}"
        )
        planner_model = router.settings.get("planner_model")
        plan_resp = router.run(
            planner_prompt, task_type="extraction", complexity="simple",
            model=planner_model, max_tokens=1800,
        )
        subtasks = [
            SubTask(
                title=str(x.get("title") or x["prompt"][:50]),
                prompt=str(x["prompt"]),
                task_type=x.get("task_type"),
                complexity=x.get("complexity"),
            )
            for x in _extract_json_array(plan_resp.text)[:max_subtasks]
        ]
    else:
        subtasks = local_subtasks(prompt, max_subtasks)

    workers = max(1, min(int(max_workers or router.settings.get("max_workers", 4)), len(subtasks)))
    results: list[LLMResponse | None] = [None] * len(subtasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                router.run, sub.prompt, system,
                sub.task_type, sub.complexity, None, None, None,
                max_cost_per_subtask_usd,
            ): idx
            for idx, sub in enumerate(subtasks)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    completed = [r for r in results if r is not None]

    synthesis = None
    if synthesize and completed:
        digest = "\n\n".join(
            f"### {sub.title}\n{res.text}" for sub, res in zip(subtasks, completed)
        )
        synthesis_prompt = (
            "Combine the following subtask results into one coherent, non-repetitive answer "
            "for the original request. Resolve contradictions explicitly.\n\n"
            f"ORIGINAL REQUEST:\n{prompt}\n\nSUBTASK RESULTS:\n{digest}"
        )
        synthesis = router.run(
            synthesis_prompt, task_type="writing", complexity="medium",
            model=router.settings.get("synthesis_model"),
        )
    return SplitResult(subtasks, completed, synthesis)

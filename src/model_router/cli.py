from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .config import DEFAULT_CONFIG
from .router import ModelRouter
from .splitter import split_task


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="Path to YAML config (default: built-in config)")
    parser = argparse.ArgumentParser(prog="model-router", description="Route tasks across OpenAI and Anthropic models.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_route = sub.add_parser("route", parents=[common], help="Route and run one prompt")
    p_route.add_argument("prompt", help="Prompt text (or @path/to/file.txt)")
    p_route.add_argument("--type", dest="task_type")
    p_route.add_argument("--complexity", choices=["simple", "medium", "complex"])
    p_route.add_argument("--provider", choices=["openai", "anthropic"])
    p_route.add_argument("--model", help="Model alias from config")
    p_route.add_argument("--system")
    p_route.add_argument("--max-tokens", type=int)
    p_route.add_argument("--max-cost", type=float, help="Worst-case budget guard in USD")
    p_route.add_argument("--dry-run", action="store_true", help="Show routing decision without API calls")
    p_route.add_argument("--explain", action="store_true")
    p_route.add_argument("--json", action="store_true")

    p_split = sub.add_parser("split", parents=[common], help="Split a big task and run parts in parallel")
    p_split.add_argument("prompt")
    p_split.add_argument("--planner", action="store_true", help="Use an LLM planner (spends planner tokens)")
    p_split.add_argument("--synthesize", action="store_true", help="Merge subtask outputs with one final model call")
    p_split.add_argument("--max-subtasks", type=int, default=6)
    p_split.add_argument("--workers", type=int)
    p_split.add_argument("--max-cost-per-subtask", type=float)
    p_split.add_argument("--json", action="store_true")

    p_batch = sub.add_parser("batch", parents=[common], help="Process a JSONL file of tasks concurrently")
    p_batch.add_argument("file", help='JSONL rows like {"prompt":"...","task_type":"coding"}')
    p_batch.add_argument("--workers", type=int, default=4)
    p_batch.add_argument("--output", help="Output JSONL path (defaults to stdout)")

    p_models = sub.add_parser("models", parents=[common], help="List configured model aliases")
    p_models.add_argument("--json", action="store_true")

    p_init = sub.add_parser("init", help="Write an editable model-router.yaml config")
    p_init.add_argument("--output", default="model-router.yaml")
    return parser


def _read_prompt(value: str) -> str:
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "init":
            target = Path(args.output)
            source = Path.cwd() / "config.example.yaml"
            if source.exists() and source.resolve() != target.resolve():
                shutil.copyfile(source, target)
            else:
                target.write_text(yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False), encoding="utf-8")
            print(f"Wrote {target}")
            return 0

        router = ModelRouter(args.config)
        if args.command == "models":
            if args.json:
                print(json.dumps({k: vars(v) for k, v in router.models.items()}, indent=2, default=list))
            else:
                for alias, m in router.models.items():
                    print(f"{alias:20} {m.provider:10} {m.tier:9} {m.model}")
            return 0

        if args.command == "route":
            prompt = _read_prompt(args.prompt)
            if args.dry_run:
                print(json.dumps(router.route(prompt, args.task_type, args.complexity, args.provider, args.model).to_dict(), indent=2))
                return 0
            decision = router.route(prompt, args.task_type, args.complexity, args.provider, args.model)
            result = router.run(
                prompt, system=args.system, task_type=args.task_type,
                complexity=args.complexity, provider=args.provider, model=args.model,
                max_tokens=args.max_tokens, max_cost_usd=args.max_cost,
            )
            if args.explain:
                print(f"[route] {decision.reason}", file=sys.stderr)
                print(f"[attempts] {' -> '.join(result.attempts)}", file=sys.stderr)
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(result.text)
            return 0

        if args.command == "split":
            result = split_task(
                router, _read_prompt(args.prompt), use_planner=args.planner,
                synthesize=args.synthesize, max_subtasks=args.max_subtasks,
                max_workers=args.workers,
                max_cost_per_subtask_usd=args.max_cost_per_subtask,
            )
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            elif result.synthesis:
                print(result.synthesis.text)
            else:
                for sub, res in zip(result.subtasks, result.results):
                    print(f"\n## {sub.title}\n[{res.model_alias} | {res.provider} | ${res.cost_usd:.6f}]\n{res.text}")
                print(f"\nTotal cost: ${result.total_cost_usd:.6f}")
            return 0

        if args.command == "batch":
            rows = [json.loads(line) for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
            def run_one(row: dict) -> dict:
                res = router.run(
                    row["prompt"], system=row.get("system"),
                    task_type=row.get("task_type"), complexity=row.get("complexity"),
                )
                return res.to_dict()
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                out = [json.dumps(item, ensure_ascii=False) for item in pool.map(run_one, rows)]
            payload = "\n".join(out) + ("\n" if out else "")
            if args.output:
                Path(args.output).write_text(payload, encoding="utf-8")
            else:
                print(payload, end="")
            return 0
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""SDABench evaluation CLI entry point (Python >= 3.8)."""

from __future__ import annotations

from pathlib import Path
from urllib import error
import argparse
import json
import sys
import traceback

from sdabench.io import DEFAULT_ANSWER_KEY, DEFAULT_DATA_ROOT, DEFAULT_QUESTIONS
from sdabench.llm import DEFAULT_API_BASE_URL, DEFAULT_MODEL
from sdabench.runner import run_eval


REASONING_EFFORT_CHOICES = ("minimal", "low", "medium", "high", "xhigh")


TOOL_PROTOCOL_CHOICES = ("json",)


def load_config_defaults(parser: argparse.ArgumentParser, config_paths: list[Path]) -> None:
    """Apply flat JSON config files as parser defaults; explicit CLI flags still win."""
    known = {action.dest for action in parser._actions}
    for config_path in config_paths:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        unknown = sorted(set(payload) - known)
        if unknown:
            raise SystemExit(f"Unknown keys in {config_path}: {unknown}")
        parser.set_defaults(**payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation over the SDABench scientific data-analysis benchmark via an OpenAI-compatible chat-completions API."
    )
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        default=[],
        help="Flat JSON file of option defaults (keys are option names with underscores, e.g. configs/default_eval.json). May be repeated; later files win; explicit flags override.",
    )
    parser.add_argument("--questions", "--public-questions", dest="questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--answer-key", "--private-questions", dest="answer_key", type=Path, default=DEFAULT_ANSWER_KEY)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Benchmark data directory. For SDA-Real, the `data/` folder of the Hugging Face download "
        "(defaults to sda_real/data when SDA-Real questions are selected and this flag is not changed).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--api-key-env", default="LLM_API_KEY")
    parser.add_argument(
        "--api-base-url",
        default=DEFAULT_API_BASE_URL,
        help="OpenAI-compatible chat-completions endpoint. Point it at any provider or inference platform.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--llm-evaluator-model", default=None)
    parser.add_argument(
        "--llm-evaluator-base-url",
        default=None,
        help="Chat-completions endpoint for the LLM evaluator (default: --api-base-url), e.g. route GPT-4o judging to OpenAI.",
    )
    parser.add_argument(
        "--llm-evaluator-api-key-env",
        default=None,
        help="Environment variable holding the LLM-evaluator API key (default: --api-key-env).",
    )
    parser.add_argument(
        "--llm-evaluator-tasks",
        nargs="*",
        default=["descriptive", "exploratory", "causal", "mechanistic"],
        help="Restrict the LLM-evaluator textual fallback to these tasks. Predictive and inferential answers are always scored deterministically.",
    )
    parser.add_argument("--sample-per-task", type=int, default=5)
    parser.add_argument(
        "--sample-total",
        type=int,
        default=None,
        help="Total number of questions to sample across the selected tasks. Overrides --sample-per-task when set.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=["descriptive", "exploratory", "inferential", "predictive", "causal", "mechanistic"],
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "test"),
        default="all",
        help="Filter SDA-Synth by split (train = first 6 datasets per domain, test = last 4). SDA-Real carries no split: kept for test/all, dropped for train.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-rows-per-table", type=int, default=120)
    parser.add_argument("--max-table-chars", type=int, default=24000)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--pause-seconds", type=float, default=0.0)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=20,
        help="Maximum number of Python tool calls per instance (same limit for every task and model).",
    )
    parser.add_argument(
        "--python-timeout-seconds",
        type=float,
        default=120.0,
        help="Wall-clock limit for each Python tool call; a call that exceeds it returns a timeout error to the model.",
    )
    parser.add_argument(
        "--tool-protocol",
        choices=TOOL_PROTOCOL_CHOICES,
        default="json",
        help="Tool-use protocol for Python execution. Uses structured tool_request JSON.",
    )
    parser.add_argument("--reasoning-enabled", action="store_true")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORT_CHOICES, default=None)
    parser.add_argument("--reasoning-max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-exclude", action="store_true")
    # Explicit on/off pair (argparse.BooleanOptionalAction needs Python 3.9+).
    parser.add_argument(
        "--llm-evaluator",
        dest="enable_llm_evaluator",
        action="store_true",
        help="Use the LLM evaluator (GPT-4o) as the textual-evaluator fallback when deterministic matching fails (default: on).",
    )
    parser.add_argument(
        "--no-llm-evaluator",
        dest="enable_llm_evaluator",
        action="store_false",
        help="Disable the LLM-evaluator fallback (deterministic scoring only).",
    )
    parser.set_defaults(enable_llm_evaluator=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--include-gold-in-output",
        action="store_true",
        help="Include gold answers and gold-derived metrics in predictions.json for debugging. Disabled by default to avoid answer leakage.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Reuse a non-empty --output-dir, discarding its earlier records.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run in --output-dir: questions already recorded in predictions.jsonl "
        "(or a legacy predictions.partial.json) are not re-run; API-error records are retried.",
    )
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        load_config_defaults(parser, preliminary.config)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.resume and args.overwrite:
        print("Use either --resume or --overwrite, not both.", file=sys.stderr)
        return 2
    try:
        result = run_eval(args)
    except error.URLError as exc:  # pragma: no cover - live API only
        traceback.print_exc()
        print(f"Inference API request failed: {exc}", file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"outputs: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

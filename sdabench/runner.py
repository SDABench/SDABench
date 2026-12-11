"""Evaluation pipeline: per-question evaluation, orchestration, and summaries."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
import argparse
import concurrent.futures
import json
import os
import re
import time

from .io import DEFAULT_OUTPUT_ROOT, ModelResponse, dataset_name, ensure_dir, json_safe, parse_model_response, write_json
from .scoring import extract_python_tool_request, score_prediction
from .data import load_benchmark, resolve_cli_path, resolve_data_root
from .evaluators import EvaluatorSuite, LLMEvaluator, TextualEvaluator
from .llm import (
    DEFAULT_API_BASE_URL,
    DEFAULT_LLM_EVALUATOR_MODEL,
    ChatAPIError,
    build_reasoning_config,
    call_chat_api,
    validate_generation_config,
)
from .prompts import build_messages
from .tools import run_python_tool


PREDICTIONS_LOG = "predictions.jsonl"
PARTIAL_OUTPUTS = ("predictions.partial.json", "summary.partial.json")
# Cap on the tool observation fed back to the model, so a huge RESULT cannot flood the context.
MAX_TOOL_OBSERVATION_CHARS = 16000
ROUND_LIMIT_PARSE_ERROR = "python_tool_round_limit_exceeded"
# Failure categories reported in summaries (E4: infrastructure vs. model failures).
FAILURE_CATEGORIES = ("api_error", "runtime_error", "tool_round_limit", "parse_error", "llm_evaluator_error")
# run_config keys that must match for --resume to reuse earlier records.
RESUME_IDENTITY_KEYS = (
    "questions", "answer_key", "model", "api_base_url", "tasks", "split", "seed",
    "sample_per_task", "sample_total", "tool_protocol", "max_tool_rounds", "reasoning_config",
)


def stable_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def format_tool_observation(tool_result: dict[str, Any], *, max_chars: int = MAX_TOOL_OBSERVATION_CHARS) -> str:
    """The tool result as shown to the model; an oversized RESULT is truncated with a note."""
    text = json.dumps(tool_result, ensure_ascii=False, indent=2)
    if len(text) > max_chars and "result" in tool_result:
        result_text = json.dumps(tool_result["result"], ensure_ascii=False)
        rest = json.dumps({**tool_result, "result": None}, ensure_ascii=False, indent=2)
        budget = max(1000, max_chars - len(rest) - 300)
        shown = dict(tool_result)
        shown["result"] = result_text[:budget]
        shown["result_truncated"] = (
            f"RESULT serialized to {len(result_text)} characters; only the first {budget} are shown. "
            "Assign a smaller summary to RESULT if you need the rest."
        )
        text = json.dumps(shown, ensure_ascii=False, indent=2)
    return "Python tool result:\n" + text + "\nReturn either another tool_request JSON or the final answer JSON."


def run_model_with_python_tool(
    question: dict[str, Any],
    *,
    api_key: str,
    model: str,
    max_rows: int,
    max_chars: int,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    retries: int,
    max_tool_rounds: int,
    python_timeout_seconds: float,
    data_root: Path,
    tool_protocol: str,
    base_url: str = DEFAULT_API_BASE_URL,
    reasoning_config: dict[str, Any] | None = None,
    progress_label: str | None = None,
    messages: list[dict[str, str]] | None = None,
) -> tuple[ModelResponse, list[dict[str, Any]]]:
    # Every task and model shares the same prompts, tools, and limits.
    if messages is None:
        messages = build_messages(question, max_rows=max_rows, max_chars=max_chars, tool_protocol=tool_protocol)
    messages = [dict(message) for message in messages]  # the conversation grows; keep the caller's prompt intact
    tool_traces: list[dict[str, Any]] = []
    final_response: ModelResponse | None = None
    for round_index in range(max_tool_rounds + 1):
        if progress_label:
            print(f"{progress_label} model_call round={round_index + 1}", flush=True)
        raw_text = call_chat_api(
            api_key=api_key,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            retries=retries,
            reasoning_config=reasoning_config,
            base_url=base_url,
        )
        model_response = parse_model_response(raw_text)
        final_response = model_response
        tool_request = extract_python_tool_request(model_response.parsed_payload)
        if tool_request is None:
            return model_response, tool_traces
        if round_index >= max_tool_rounds:
            return ModelResponse(raw_text=raw_text, parsed_payload=None, parse_error=ROUND_LIMIT_PARSE_ERROR), tool_traces
        if progress_label:
            code_lines = len(str(tool_request.get("code") or "").splitlines())
            print(f"{progress_label} python_tool round={round_index + 1} code_lines={code_lines}", flush=True)
        tool_result = run_python_tool(question, code=tool_request["code"], timeout_seconds=python_timeout_seconds, data_root=data_root)
        if progress_label:
            print(f"{progress_label} python_tool_result round={round_index + 1} ok={bool(tool_result.get('ok'))}", flush=True)
        tool_traces.append({"round": round_index + 1, "protocol": tool_protocol, "request": tool_request, "result": tool_result})
        messages.append({"role": "assistant", "content": raw_text})
        messages.append({"role": "user", "content": format_tool_observation(tool_result)})
    return final_response or ModelResponse(raw_text="", parsed_payload=None, parse_error="python_tool_no_final_response"), tool_traces


def build_evaluator_suite(args: argparse.Namespace, api_key: str | None) -> EvaluatorSuite:
    """Assemble the evaluator suite; attach the LLM fallback only if enabled and keyed.

    The judge may use its own endpoint / key (``--llm-evaluator-base-url`` /
    ``--llm-evaluator-api-key-env``), e.g. GPT-4o on OpenAI while the evaluated model is
    served elsewhere; both default to the evaluated model's settings.
    """
    llm = None
    judge_key_env = getattr(args, "llm_evaluator_api_key_env", None)
    judge_key = os.environ.get(judge_key_env) if judge_key_env else api_key
    if args.enable_llm_evaluator and judge_key:
        llm = LLMEvaluator(
            api_key=str(judge_key),
            model=args.llm_evaluator_model or DEFAULT_LLM_EVALUATOR_MODEL,
            base_url=getattr(args, "llm_evaluator_base_url", None) or args.api_base_url,
            max_tokens=max(1024, min(int(args.max_tokens), 4096)),
            timeout_seconds=args.timeout_seconds,
            retries=max(1, min(2, args.retries)),
        )
    judge_tasks = set(args.llm_evaluator_tasks) if args.llm_evaluator_tasks else None
    return EvaluatorSuite(textual=TextualEvaluator(llm=llm, judge_tasks=judge_tasks))


def failure_category(record: dict[str, Any]) -> str | None:
    """Why a record failed, separating infrastructure errors from model failures."""
    score = record.get("score") or {}
    metrics = score.get("metrics") or {}
    if record.get("failure_category"):
        return str(record["failure_category"])
    if "request_error" in metrics:  # records written before failure_category existed
        return "api_error"
    parse_error = (record.get("model_response") or {}).get("parse_error")
    if parse_error == ROUND_LIMIT_PARSE_ERROR:
        return "tool_round_limit"
    if not score.get("parse_success"):
        return "parse_error"
    if (score.get("llm_evaluator") or {}).get("error"):
        return "llm_evaluator_error"
    return None


def _group_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    correct_n = sum(1 for item in items if item["score"]["correct"])
    parse_success_n = sum(1 for item in items if item["score"]["parse_success"])
    return {
        "n": len(items),
        "correct_n": correct_n,
        "parse_success_n": parse_success_n,
        "accuracy": round(correct_n / len(items), 4),
        "parse_success_rate": round(parse_success_n / len(items), 4),
    }


def summarize_results(
    records: list[dict[str, Any]],
    *,
    model: str,
    sample_per_task: int,
    sample_total: int | None,
    seed: int,
    split: str = "all",
) -> dict[str, Any]:
    total = len(records)
    correct = sum(1 for item in records if item["score"]["correct"])
    parse_success = sum(1 for item in records if item["score"]["parse_success"])
    categories = [failure_category(item) for item in records]
    failure_counts = {f"{name}_n": sum(1 for category in categories if category == name) for name in FAILURE_CATEGORIES}

    grouped_by_task: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_by_domain: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for item, category in zip(records, categories):
        grouped_by_task[item["task"]].append(item)
        grouped_by_domain[str(item.get("domain") or "unknown")].append(item)
    task_stats: dict[str, dict[str, Any]] = {}
    for task, items in grouped_by_task.items():
        stats = _group_stats(items)
        for name in FAILURE_CATEGORIES:
            stats[f"{name}_n"] = sum(1 for item in items if failure_category(item) == name)
        task_stats[task] = stats
    domain_stats = {domain: _group_stats(items) for domain, items in sorted(grouped_by_domain.items())}

    # API failures are infrastructure problems, not model errors: also report accuracy without them.
    scored_n = total - failure_counts["api_error_n"]
    return {
        "model": model,
        "split": split,
        "sample_per_task": sample_per_task,
        "sample_total": sample_total,
        "seed": seed,
        "n_questions": total,
        "correct_n": correct,
        "parse_success_n": parse_success,
        "overall_accuracy": round(correct / total, 4) if total else None,
        "overall_parse_success_rate": round(parse_success / total, 4) if total else None,
        **failure_counts,
        "n_questions_excluding_api_errors": scored_n,
        "accuracy_excluding_api_errors": round(correct / scored_n, 4) if scored_n else None,
        "task_stats": task_stats,
        "domain_stats": domain_stats,
    }


def append_prediction(output_dir: Path, record: dict[str, Any]) -> None:
    """Append one record to the run log (O(1) per question)."""
    with (output_dir / PREDICTIONS_LOG).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(record), ensure_ascii=False) + "\n")
        handle.flush()


def load_completed_records(output_dir: Path) -> dict[str, dict[str, Any]]:
    """Records from an earlier (interrupted) run, keyed by question_id; the last record wins.

    Reads ``predictions.jsonl`` (a torn final line is ignored) and falls back to the legacy
    ``predictions.partial.json``. API-error records are dropped so a resumed run retries them.
    """
    records: dict[str, dict[str, Any]] = {}
    legacy = output_dir / "predictions.partial.json"
    if legacy.exists():
        try:
            for record in json.loads(legacy.read_text(encoding="utf-8")).get("records", []):
                records[str(record.get("question_id"))] = record
        except (json.JSONDecodeError, AttributeError):
            pass
    log_path = output_dir / PREDICTIONS_LOG
    if log_path.exists():
        with log_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # interrupted mid-write
                records[str(record.get("question_id"))] = record
    return {qid: record for qid, record in records.items() if failure_category(record) != "api_error"}


def write_progress_outputs(
    output_dir: Path,
    *,
    records: list[dict[str, Any]],
    model: str,
    sample_per_task: int,
    sample_total: int | None,
    seed: int,
    split: str = "all",
) -> dict[str, Any]:
    """Refresh the lightweight running summary (records themselves go to predictions.jsonl)."""
    summary = summarize_results(records, model=model, sample_per_task=sample_per_task, sample_total=sample_total, seed=seed, split=split)
    write_json(output_dir / "summary.partial.json", summary)
    return summary


def upsert_record(records: list[dict[str, Any]], record: dict[str, Any]) -> None:
    question_id = str(record.get("question_id") or "")
    if question_id:
        for index, existing in enumerate(records):
            if str(existing.get("question_id") or "") == question_id:
                records[index] = record
                break
        else:
            records.append(record)
    else:
        records.append(record)
    records.sort(key=lambda item: int(item.get("index", 0)))


def build_run_config(args: argparse.Namespace, *, total_questions: int, data_root: Path) -> dict[str, Any]:
    return {
        "questions": str(args.questions),
        "answer_key": str(args.answer_key),
        "data_root": str(data_root),
        "model": args.model,
        "api_base_url": args.api_base_url,
        "llm_evaluator_model": args.llm_evaluator_model,
        "llm_evaluator_base_url": getattr(args, "llm_evaluator_base_url", None) or args.api_base_url,
        "llm_evaluator_api_key_env": getattr(args, "llm_evaluator_api_key_env", None) or args.api_key_env,
        "sample_per_task": int(args.sample_per_task),
        "sample_total": None if args.sample_total is None else int(args.sample_total),
        "tasks": list(args.tasks),
        "split": getattr(args, "split", "all"),
        "seed": int(args.seed),
        "temperature": float(args.temperature),
        "max_tokens": int(args.max_tokens),
        "timeout_seconds": float(args.timeout_seconds),
        "retries": int(args.retries),
        "pause_seconds": float(args.pause_seconds),
        "max_concurrency": int(args.max_concurrency),
        "max_tool_rounds": int(args.max_tool_rounds),
        "python_timeout_seconds": float(args.python_timeout_seconds),
        "tool_protocol": args.tool_protocol,
        "reasoning_config": build_reasoning_config(args),
        "enable_llm_evaluator": bool(args.enable_llm_evaluator),
        "llm_evaluator_tasks": list(args.llm_evaluator_tasks),
        "resolved_llm_evaluator_model": (args.llm_evaluator_model or DEFAULT_LLM_EVALUATOR_MODEL) if args.enable_llm_evaluator else None,
        "dry_run": bool(args.dry_run),
        "include_gold_in_output": bool(getattr(args, "include_gold_in_output", False)),
        "total_questions": int(total_questions),
    }


def write_run_config(output_dir: Path, *, args: argparse.Namespace, total_questions: int, data_root: Path) -> None:
    write_json(output_dir / "run_config.json", build_run_config(args, total_questions=total_questions, data_root=data_root))


def check_resume_compatible(output_dir: Path, config: dict[str, Any]) -> None:
    previous_path = output_dir / "run_config.json"
    if not previous_path.exists():
        return
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    current = json_safe(config)
    changed = [key for key in RESUME_IDENTITY_KEYS if key in previous and previous.get(key) != current.get(key)]
    if changed:
        raise RuntimeError(
            f"--resume: settings differ from the earlier run in {output_dir} ({', '.join(changed)}); "
            "use the same settings or a new --output-dir."
        )


def write_run_status(
    output_dir: Path,
    *,
    status: str,
    completed_questions: int,
    total_questions: int,
    summary: dict[str, Any] | None = None,
) -> None:
    payload = {
        "status": status,
        "completed_questions": int(completed_questions),
        "total_questions": int(total_questions),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if summary is not None:
        payload["summary"] = summary
    write_json(output_dir / "run_status.json", payload)


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SDABench Evaluation Summary",
        "",
        f"- Model: `{summary['model']}`",
        f"- Questions: `{summary['n_questions']}`",
        f"- Overall accuracy: `{summary['overall_accuracy']}`",
        f"- Parse success rate: `{summary['overall_parse_success_rate']}`",
        f"- Split: `{summary.get('split', 'all')}`",
        "- Failures: "
        + ", ".join(f"{name}=`{summary.get(f'{name}_n', 0)}`" for name in FAILURE_CATEGORIES),
        f"- Accuracy excluding API errors: `{summary.get('accuracy_excluding_api_errors')}`",
        "",
        "## Task Stats",
    ]
    for task, stats in summary["task_stats"].items():
        lines.append(
            f"- `{task}`: n={stats['n']}, accuracy={stats['accuracy']}, "
            f"parse_success={stats['parse_success_rate']}"
        )
    if summary.get("domain_stats"):
        lines += ["", "## Domain Stats"]
        for domain, stats in summary["domain_stats"].items():
            lines.append(f"- `{domain}`: n={stats['n']}, accuracy={stats['accuracy']}")
    return "\n".join(lines) + "\n"


GOLD_OUTPUT_KEYWORDS = ("expected", "gold", "reference", "oracle")
GOLD_DERIVED_METRIC_KEYS = {
    "absolute_error",
    "absolute_errors",
    "relative_error",
    "relative_errors",
    "max_relative_error",
    "mean_relative_error",
    "nmse",
    "numeric_eval",
}


def remove_gold_from_output(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            normalized_key = str(key).lower()
            if normalized_key in GOLD_DERIVED_METRIC_KEYS or any(token in normalized_key for token in GOLD_OUTPUT_KEYWORDS):
                continue
            sanitized[key] = remove_gold_from_output(item)
        return sanitized
    if isinstance(value, list):
        return [remove_gold_from_output(item) for item in value]
    return value


def evaluate_question(
    *,
    index: int,
    total_questions: int,
    question: dict[str, Any],
    args: argparse.Namespace,
    api_key: str | None,
    data_root: Path,
    suite: EvaluatorSuite,
) -> dict[str, Any]:
    progress_label = f"[{index}/{total_questions}] task={question['task']} question_id={question['question_id']}"
    print(f"{progress_label} started", flush=True)
    messages = build_messages(
        question,
        max_rows=args.max_rows_per_table,
        max_chars=args.max_table_chars,
        tool_protocol=args.tool_protocol,
    )
    reasoning_config = build_reasoning_config(args)
    category: str | None = None
    try:
        if args.dry_run:
            raw_text = json.dumps({"dry_run": True, "question_id": question["question_id"]})
            model_response = ModelResponse(raw_text=raw_text, parsed_payload={"dry_run": True}, parse_error=None)
            tool_traces: list[dict[str, Any]] = []
            score = {"parse_success": True, "correct": False, "metrics": {"dry_run": True}}
        else:
            model_response, tool_traces = run_model_with_python_tool(
                question,
                api_key=str(api_key),
                model=args.model,
                max_rows=args.max_rows_per_table,
                max_chars=args.max_table_chars,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_seconds=args.timeout_seconds,
                retries=args.retries,
                max_tool_rounds=args.max_tool_rounds,
                python_timeout_seconds=args.python_timeout_seconds,
                data_root=data_root,
                tool_protocol=args.tool_protocol,
                base_url=args.api_base_url,
                reasoning_config=reasoning_config,
                progress_label=progress_label,
                messages=messages,
            )
            score = score_prediction(question, model_response, suite=suite, data_root=data_root)
            if args.pause_seconds > 0:
                time.sleep(args.pause_seconds)
    except Exception as exc:  # pragma: no cover - live API path
        category = "api_error" if isinstance(exc, ChatAPIError) else "runtime_error"
        model_response = ModelResponse(raw_text="", parsed_payload=None, parse_error=repr(exc))
        tool_traces = []
        error_key = "request_error" if category == "api_error" else "runtime_error"
        score = {"parse_success": False, "correct": False, "metrics": {error_key: repr(exc)}}

    record = {
        "index": index,
        "question_id": question["question_id"],
        "task": question["task"],
        "dataset_name": dataset_name(question),
        "domain": question.get("domain"),
        "question": question["question"],
        "input_view_path": question.get("input_view_path"),
        "evaluator": {"kind": score.get("evaluator"), "comparison_policy": (score.get("metrics") or {}).get("comparison_policy")},
        "model_response": {"raw_text": model_response.raw_text, "parsed_payload": model_response.parsed_payload, "parse_error": model_response.parse_error},
        "score": score if getattr(args, "include_gold_in_output", False) else remove_gold_from_output(score),
        "prompt_messages": messages,
        "tool_traces": tool_traces,
        "progress": {"index": index, "total_questions": total_questions},
    }
    record["failure_category"] = category or failure_category(record)
    if getattr(args, "include_gold_in_output", False):
        record["expected_answer_type"] = question["gold"]["answer_type"]
        record["expected_formatted_gold"] = question["gold"].get("formatted_gold")
    return record


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    validate_generation_config(args)
    build_reasoning_config(args)
    data_root = resolve_data_root(args)
    sampled_questions = load_benchmark(args, data_root)
    api_key = None if args.dry_run else os.environ.get(args.api_key_env)
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key in environment variable `{args.api_key_env}`")
    judge_key_env = getattr(args, "llm_evaluator_api_key_env", None)
    if not args.dry_run and args.enable_llm_evaluator and judge_key_env and not os.environ.get(judge_key_env):
        raise RuntimeError(f"Missing LLM-evaluator API key in environment variable `{judge_key_env}`")
    suite = build_evaluator_suite(args, api_key)
    split = getattr(args, "split", "all")
    resume = bool(getattr(args, "resume", False))
    sample_tag = f"n{args.sample_total}" if args.sample_total is not None else f"s{args.sample_per_task}"
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{stable_slug(args.model)}_{sample_tag}"
    output_dir = resolve_cli_path(args.output_dir) if args.output_dir else (DEFAULT_OUTPUT_ROOT / run_name)
    if output_dir.exists() and any(output_dir.iterdir()) and not (args.overwrite or resume):
        raise RuntimeError(
            f"Output directory already exists and is non-empty: {output_dir}. "
            "Use --resume to continue it or --overwrite to start over."
        )
    output_dir = ensure_dir(output_dir)
    total_questions = len(sampled_questions)
    run_config = build_run_config(args, total_questions=total_questions, data_root=data_root)
    selected_ids = {str(question["question_id"]) for question in sampled_questions}
    records: list[dict[str, Any]] = []
    if resume:
        check_resume_compatible(output_dir, run_config)
        completed = load_completed_records(output_dir)
        records = sorted(
            (record for qid, record in completed.items() if qid in selected_ids),
            key=lambda item: int(item.get("index", 0)),
        )
        print(f"Resuming: {len(records)} of {total_questions} question(s) already completed in {output_dir}", flush=True)
    log_path = output_dir / PREDICTIONS_LOG
    if not resume and log_path.exists():
        log_path.unlink()  # --overwrite: start a fresh log
    if resume:
        # Rewrite the log with only the reusable records so API-error / foreign lines do not linger.
        log_path.write_text("".join(json.dumps(json_safe(record), ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    write_json(output_dir / "run_config.json", run_config)
    summary_kwargs = dict(model=args.model, sample_per_task=args.sample_per_task, sample_total=args.sample_total, seed=args.seed, split=split)
    initial_summary = write_progress_outputs(output_dir, records=records, **summary_kwargs)
    write_run_status(output_dir, status="running", completed_questions=len(records), total_questions=total_questions, summary=initial_summary)
    done_ids = {str(record.get("question_id")) for record in records}
    pending_jobs = [
        {"index": index, "question": question}
        for index, question in enumerate(sampled_questions, start=1)
        if str(question["question_id"]) not in done_ids
    ]
    max_concurrency = max(1, int(args.max_concurrency))
    if pending_jobs:
        print(f"Dispatching {len(pending_jobs)} question(s) with max_concurrency={max_concurrency}", flush=True)

    def _consume_record(record: dict[str, Any]) -> None:
        append_prediction(output_dir, record)
        upsert_record(records, record)
        partial_summary = write_progress_outputs(output_dir, records=records, **summary_kwargs)
        write_run_status(output_dir, status="running", completed_questions=len(records), total_questions=total_questions, summary=partial_summary)
        progress = record.get("progress") or {}
        print(
            f"[{progress.get('index')}/{progress.get('total_questions')}] "
            f"task={record['task']} question_id={record['question_id']} done",
            flush=True,
        )

    try:
        if max_concurrency == 1:
            for job in pending_jobs:
                _consume_record(evaluate_question(index=job["index"], total_questions=total_questions, question=job["question"], args=args, api_key=api_key, data_root=data_root, suite=suite))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as executor:
                future_to_job = {
                    executor.submit(
                        evaluate_question,
                        index=job["index"],
                        total_questions=total_questions,
                        question=job["question"],
                        args=args,
                        api_key=api_key,
                        data_root=data_root,
                        suite=suite,
                    ): job
                    for job in pending_jobs
                }
                for future in concurrent.futures.as_completed(future_to_job):
                    _consume_record(future.result())
    except KeyboardInterrupt:  # pragma: no cover - interactive interruption
        partial_summary = write_progress_outputs(output_dir, records=records, **summary_kwargs)
        write_run_status(output_dir, status="interrupted", completed_questions=len(records), total_questions=total_questions, summary=partial_summary)
        return {"output_dir": str(output_dir), "summary": partial_summary, "interrupted": True}

    summary = summarize_results(records, **summary_kwargs)
    write_json(output_dir / "predictions.json", {"records": json_safe(records)})
    write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")
    write_run_status(output_dir, status="completed", completed_questions=len(records), total_questions=total_questions, summary=summary)
    for name in PARTIAL_OUTPUTS:
        (output_dir / name).unlink(missing_ok=True)
    return {"output_dir": str(output_dir), "summary": summary}

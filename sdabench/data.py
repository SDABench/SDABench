"""Benchmark loading: question/answer loading, data-root path resolution, and sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import random

from .io import (
    DEFAULT_DATA_ROOT,
    PROJECT_ROOT,
    SDA_REAL_DATA_ROOT,
    extract_questions,
    load_answer_key,
    load_json,
    merge_question_with_answer,
    remap_data_reference,
)


SDA_REAL_QUESTIONS_DIR = PROJECT_ROOT / "sda_real" / "questions"
SDA_REAL_DATA_HINT = (
    "SDA-Real data files are distributed separately on Hugging Face. Download the dataset "
    "(see README, 'SDA-Real data') and either place its `data/` folder at `sda_real/data/` "
    "or pass `--data-root /path/to/sda_real_download/data`."
)


def resolve_cli_path(path: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_data_root(args: argparse.Namespace) -> Path:
    """The data root for this run.

    SDA-Real questions left on the default (SDA-Synth) data root fall back to
    ``sda_real/data`` so a local copy there works without ``--data-root``.
    """
    data_root = resolve_cli_path(Path(args.data_root))
    questions = resolve_cli_path(Path(args.questions))
    if data_root == DEFAULT_DATA_ROOT.resolve() and SDA_REAL_QUESTIONS_DIR.resolve() in questions.parents:
        return SDA_REAL_DATA_ROOT.resolve()
    return data_root


def remap_data_paths(payload: Any, data_root: Path) -> Any:
    """Rewrite every ``sda_synth/data/...`` and ``sda_real/data/...`` string onto ``data_root``."""
    if isinstance(payload, dict):
        return {key: remap_data_paths(value, data_root) for key, value in payload.items()}
    if isinstance(payload, list):
        return [remap_data_paths(item, data_root) for item in payload]
    if isinstance(payload, str):
        remapped = remap_data_reference(payload, data_root)
        if remapped is not None:
            return str(remapped)
    return payload


def check_input_files(questions: list[dict[str, Any]], data_root: Path, *, sda_real: bool = False) -> None:
    """Fail fast, before any API call, when a selected question's data file is missing."""
    hint = SDA_REAL_DATA_HINT if sda_real else "Check that `--data-root` points at the benchmark `data/` directory."
    for question in questions:
        paths = [question.get("input_view_path"), question.get("causal_spec_path")]
        paths.append(((question.get("gold") or {}).get("eval_meta") or {}).get("test_view_path"))
        for path in paths:
            if path and not Path(path).exists():
                raise FileNotFoundError(
                    f"Data file for question {question.get('question_id')} not found: {path} "
                    f"(data root: {data_root}). {hint}"
                )


def select_sample(
    public_questions: list[dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    *,
    tasks: list[str],
    sample_per_task: int,
    sample_total: int | None,
    seed: int,
    split: str = "all",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if split != "all":
        # SDA-Real has no split field, so it defaults to `test` (held out).
        public_questions = [q for q in public_questions if q.get("split", "test") == split]

    def choose(items: list[dict[str, Any]], sample_size: int) -> list[dict[str, Any]]:
        if sample_size < 0:
            return list(items)
        sample_size = min(sample_size, len(items))
        return rng.sample(items, sample_size)

    if sample_total is not None:
        candidates = [item for item in public_questions if item.get("task") in set(tasks)]
        chosen_questions = choose(candidates, int(sample_total))
    else:
        chosen_questions = []
        for task in tasks:
            task_public = [item for item in public_questions if item.get("task") == task]
            if not task_public:
                continue
            sample_size = len(task_public) if sample_per_task < 0 else min(sample_per_task, len(task_public))
            chosen_questions.extend(choose(task_public, sample_size))

    selected: list[dict[str, Any]] = []
    for public_question in chosen_questions:
        qid = str(public_question["question_id"])
        if qid not in answers:
            raise KeyError(f"Question {qid} has no answer key record")
        selected.append(merge_question_with_answer(public_question, answers[qid]))
    selected.sort(key=lambda item: (item["task"], item["question_id"]))
    return selected


def load_benchmark(args: argparse.Namespace, data_root: Path) -> list[dict[str, Any]]:
    questions_payload = load_json(resolve_cli_path(args.questions))
    answer_payload = load_json(resolve_cli_path(args.answer_key))
    raw_questions = extract_questions(questions_payload)
    is_sda_real = any(str(q.get("input_view_path") or "").startswith("sda_real/") for q in raw_questions)
    public_questions = remap_data_paths(raw_questions, data_root)
    answers = remap_data_paths(load_answer_key(answer_payload), data_root)
    selected = select_sample(
        public_questions,
        answers,
        tasks=list(args.tasks),
        sample_per_task=int(args.sample_per_task),
        sample_total=args.sample_total,
        seed=int(args.seed),
        split=getattr(args, "split", "all"),
    )
    check_input_files(selected, data_root, sda_real=is_sda_real)
    return selected

"""Typed structures for SDABench instances (documentation only; runtime uses dicts)."""
from __future__ import annotations

from typing import Any, TypedDict

#: The six scientific-discovery capabilities evaluated by SDABench.
TASK_TYPES = (
    "descriptive",
    "exploratory",
    "inferential",
    "predictive",
    "causal",
    "mechanistic",
)


class AnswerSchema(TypedDict, total=False):
    """Declared answer contract for a question."""

    answer_type: str
    required_fields: list[str]  # inferential: the statistics to report
    pattern_options: list[str]  # SDA-Real closed label sets (optional)
    response_pattern_options: list[str]
    component_options: list[str]


class EvalMeta(TypedDict, total=False):
    """Holdout evaluation metadata of a symbolic mechanistic item."""

    test_view_path: str
    variables: list[str]
    target_var: str


class Gold(TypedDict, total=False):
    """Ground-truth answer stored in the answer key."""

    answer_type: str
    formatted_gold: Any
    gold: Any
    gt_array: list[float]  # predictive forecasts
    true_hypothesis_struct: dict[str, Any]  # exploratory
    eval_meta: EvalMeta  # symbolic mechanistic


class Question(TypedDict, total=False):
    """A public question as stored in ``questions.json`` / ``questions_mcq.json``."""

    question_id: str  # "<dataset>__<task>__<index>"
    domain: str
    task: str
    split: str  # SDA-Synth only: train | test
    question: str
    choices: list[dict[str, str]]  # MCQ only: [{"label": "A", "text": ...}, ...]
    input_view_path: str
    causal_spec_path: str  # SDA-Synth causal only: causal_dag.json or causal_scm.json
    analysis_id: str  # SDA-Synth causal only: entry of the specification's `analyses`
    answer_schema: AnswerSchema


class AnswerRecord(TypedDict, total=False):
    """An answer-key record."""

    question_id: str
    domain: str
    task: str
    split: str
    gold: Gold
    mcq_metadata: dict[str, Any]  # MCQ only: correct_label, option_kind


class ScoreResult(TypedDict, total=False):
    """Result of scoring a single model response against the gold answer."""

    correct: bool
    metrics: dict[str, Any]

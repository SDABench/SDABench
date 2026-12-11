"""Numerical / textual / LLM evaluators for open-ended answers."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .io import parse_model_response
from .llm import DEFAULT_API_BASE_URL, DEFAULT_LLM_EVALUATOR_MODEL, call_chat_api
from .prompts import build_llm_evaluator_messages
from .scoring import (
    NUMERIC_RELATIVE_TOL,
    compute_sequence_metrics,
    numeric_relative_match,
    parse_bool,
    rounded_numeric_match,
)


class NumericalEvaluator:
    """Numerical evaluator: relative-error-tolerance matching."""

    def __init__(self, *, rel_tol: float = NUMERIC_RELATIVE_TOL) -> None:
        self.rel_tol = rel_tol

    def relative_match(self, predicted: float | None, expected: float) -> bool:
        return numeric_relative_match(predicted, expected, rel_tol=self.rel_tol)

    def rounded_match(self, predicted: float | None, expected: float, *, digits: int, operator: str | None = None) -> bool:
        return rounded_numeric_match(predicted, expected, digits=digits, operator=operator)

    def sequence_metrics(self, predicted: list[float], gold: list[float]) -> dict[str, Any]:
        return compute_sequence_metrics(predicted, gold)


class LLMEvaluator:
    """LLM evaluator (GPT-4o): a semantic-equivalence fallback judge."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str | None = None,
        base_url: str = DEFAULT_API_BASE_URL,
        max_tokens: int = 1024,
        timeout_seconds: float = 120.0,
        retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model or DEFAULT_LLM_EVALUATOR_MODEL
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model)

    def judge(self, question: dict[str, Any], predicted_payload: dict[str, Any], score: dict[str, Any]) -> dict[str, Any]:
        raw_text = call_chat_api(
            api_key=str(self.api_key),
            model=str(self.model),
            messages=build_llm_evaluator_messages(question, predicted_payload, score),
            temperature=0.0,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
            retries=self.retries,
            base_url=self.base_url,
        )
        parsed = parse_model_response(raw_text).parsed_payload or {}
        verdict = parsed.get("correct")
        if verdict is None:  # tolerate the legacy `equivalent` key
            verdict = parsed.get("equivalent")
        return {
            "correct": parse_bool(verdict),
            "reason": parsed.get("reason"),
            "raw_text": raw_text,
            "parsed_payload": parsed,
        }


class TextualEvaluator:
    """Textual matching with an optional LLM fallback."""

    def __init__(self, *, llm: LLMEvaluator | None = None, judge_tasks: set[str] | None = None) -> None:
        self.llm = llm
        self.judge_tasks = judge_tasks

    @property
    def llm_enabled(self) -> bool:
        return self.llm is not None and self.llm.available

    def apply_llm_fallback(
        self,
        question: dict[str, Any],
        predicted_payload: dict[str, Any] | None,
        score: dict[str, Any],
    ) -> dict[str, Any]:
        if score.get("correct") or predicted_payload is None or not self.llm_enabled:
            return score
        if self.judge_tasks is not None and question.get("task") not in self.judge_tasks:
            return score
        assert self.llm is not None
        try:
            verdict = self.llm.judge(question, predicted_payload, score)
        except Exception as exc:  # pragma: no cover - live API only
            updated = deepcopy(score)
            updated["llm_evaluator"] = {"error": repr(exc)}
            return updated
        updated = deepcopy(score)
        updated["llm_evaluator"] = {
            "model": self.llm.model,
            "correct": verdict["correct"],
            "reason": verdict["reason"],
            "raw_text": verdict["raw_text"],
            "parsed_payload": verdict["parsed_payload"],
        }
        if verdict["correct"] is True:
            updated["correct"] = True
            metrics = updated.setdefault("metrics", {})
            metrics["comparison_policy"] = f"{metrics.get('comparison_policy', 'programmatic')}_with_llm_evaluator"
            metrics["llm_evaluator_correct"] = True
            metrics["llm_evaluator_reason"] = verdict["reason"]
        return updated


class EvaluatorSuite:
    """Bundle of the numerical and textual evaluators used by scoring."""

    def __init__(self, *, numerical: NumericalEvaluator | None = None, textual: TextualEvaluator | None = None) -> None:
        self.numerical = numerical or NumericalEvaluator()
        self.textual = textual or TextualEvaluator()

    @property
    def llm(self) -> LLMEvaluator | None:
        return self.textual.llm

    def apply_textual_fallback(
        self,
        question: dict[str, Any],
        predicted_payload: dict[str, Any] | None,
        score: dict[str, Any],
    ) -> dict[str, Any]:
        return self.textual.apply_llm_fallback(question, predicted_payload, score)

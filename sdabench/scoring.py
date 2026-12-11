"""Per-task answer scoring (numerical / textual / MCQ)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .io import ModelResponse
from .mechanistic import numeric_equivalence_on_test


WHITESPACE_RE = re.compile(r"\s+")
LIST_SPLIT_RE = re.compile(r"\s*,\s*")
NUMERIC_RELATIVE_TOL = 0.05
RELATIVE_ERROR_DENOM_FLOOR = 1e-8
PYTHON_TOOL_NAME = "python"
ROUND_EXACT_NUMERIC_KEYS = {"p_value", "ci_low", "ci_high"}
MCQ_CHOICE_LABELS = {"a", "b", "c", "d"}


def normalize_text(value: Any) -> str:
    # Only null and empty containers are empty text; a JSON 0 is the label "0".
    empty = value is None or (isinstance(value, (list, tuple, dict, set)) and not value)
    return WHITESPACE_RE.sub(" ", "" if empty else str(value)).strip()


def normalize_label(value: Any) -> str:
    text = normalize_text(value).lower()
    text = text.replace("\u2192", "->")
    text = text.replace("=>", "->")
    text = text.replace("\u2014", "-")
    return text


def normalize_edge_label(value: Any) -> str:
    text = normalize_label(value)
    text = re.sub(r"\s*-\s*>\s*", " -> ", text)
    text = re.sub(r"\s+", " ", text)
    if " causes " in text:
        left, right = text.split(" causes ", 1)
        return f"{left.strip()} -> {right.strip()}"
    if " to " in text and "->" not in text and text.count(" ") >= 2:
        left, right = text.split(" to ", 1)
        return f"{left.strip()} -> {right.strip()}"
    return text


def normalize_optional_string(value: Any) -> str | None:
    text = normalize_text(value)
    return text if text else None


# Leading-dot decimals (".5", "-.5") are numbers too; "\d+(?:\.\d*)?" alone would read ".5" as 5.
FLOAT_TOKEN_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# Thousands separators: a comma between digits followed by exactly three digits ("1,234.5").
THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = THOUSANDS_COMMA_RE.sub("", normalize_text(value))
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        match = FLOAT_TOKEN_RE.search(text)
        if match:
            return float(match.group(0))
    return None


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = normalize_label(value)
    if text in {"true", "yes", "y"}:
        return True
    if text in {"false", "no", "n"}:
        return False
    return None


# An uppercase "A" followed by a lowercase word is usually the English article
# ("A positive trend"), not option A, unless the word is a typical continuation of a label.
_LABEL_CONTINUATION_WORDS = (
    "is", "was", "because", "since", "as", "which", "given", "due", "seems", "appears",
    "looks", "fits", "matches", "best", "would", "should", "must", "and", "or", "so",
    "therefore", "thus", "here",
)
_NOT_ARTICLE_A = r"(?!(?<=A)\s+(?!(?:" + "|".join(_LABEL_CONTINUATION_WORDS) + r")\b)[a-z])"
_STANDALONE_LABEL_RE = re.compile(r"\b([ABCD])\b")
_STANDALONE_LABEL_NOT_ARTICLE_RE = re.compile(r"\b([ABCD])\b" + _NOT_ARTICLE_A)


def normalize_choice_label(value: Any) -> str | None:
    """Read an option label from an answer field such as "C", "(b)", "Option C" or "C. 0.45".

    A lowercase standalone letter is accepted only when it is the whole label, so the
    English article "a" in free text is never read as option A; likewise an uppercase "A"
    that starts a phrase ("A positive trend") is not read as option A.
    """
    text = normalize_text(value)
    if not text:
        return None
    compact = re.sub(r"(?i)\b(?:option|choice|label|answer)\b", " ", text)
    compact = compact.strip().strip("()[]{}.:;,'\"`* ").strip()
    if compact.lower() in MCQ_CHOICE_LABELS:
        return compact.upper()
    leading = re.match(r"^\(([A-Da-d])\)|^([A-Da-d])[.:)](?:\s|$)", compact)
    if leading:
        return (leading.group(1) or leading.group(2)).upper()
    uppercase = set(_STANDALONE_LABEL_RE.findall(text))
    if len(uppercase) == 1 and _STANDALONE_LABEL_NOT_ARTICLE_RE.search(text):
        return uppercase.pop()
    return None


def parse_string_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return [normalize_text(item) for item in value if normalize_text(item)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
            if isinstance(payload, list):
                return [normalize_text(item) for item in payload if normalize_text(item)]
        except json.JSONDecodeError:
            pass
        return [item for item in LIST_SPLIT_RE.split(text) if item]
    return None


def parse_ordered_path(value: Any) -> list[str]:
    if isinstance(value, list):
        return [normalize_label(item) for item in value if normalize_label(item)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if "->" in text or "\u2192" in text:
            normalized = text.replace("\u2192", "->")
            return [normalize_label(part) for part in normalized.split("->") if normalize_label(part)]
        parsed = parse_string_list(text) or []
        return [normalize_label(item) for item in parsed if normalize_label(item)]
    return []


def parse_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, list):
        result: list[float] = []
        for item in value:
            parsed = parse_float(item)
            if parsed is None:
                return None
            result.append(parsed)
        return result
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, list):
            return parse_float_list(payload)
        result = []
        for item in [part for part in LIST_SPLIT_RE.split(text) if part]:
            parsed = parse_float(item)
            if parsed is None:
                return None
            result.append(parsed)
        return result
    return None


def normalize_string_list(items: list[str]) -> list[str]:
    return sorted(normalize_label(item) for item in items if normalize_label(item))


def normalize_string_sequence(items: list[str]) -> list[str]:
    return [normalize_label(item) for item in items if normalize_label(item)]


def _relative_error(predicted: float, expected: float) -> float:
    denom = max(abs(float(expected)), RELATIVE_ERROR_DENOM_FLOOR)
    return abs(float(predicted) - float(expected)) / denom


def numeric_relative_match(predicted: float | None, expected: float, *, rel_tol: float = NUMERIC_RELATIVE_TOL) -> bool:
    return predicted is not None and _relative_error(float(predicted), float(expected)) <= rel_tol


def decimal_places_from_text(value: Any) -> int:
    text = normalize_text(value).lower().replace(" ", "")
    if not text:
        return 0
    if "e" in text:
        mantissa, _, exponent = text.partition("e")
        mantissa_decimals = len(mantissa.partition(".")[2]) if "." in mantissa else 0
        try:
            return max(0, mantissa_decimals - int(exponent))
        except ValueError:
            return mantissa_decimals
    return len(text.partition(".")[2]) if "." in text else 0


_DISPLAYED_NUMBER = r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)"


def formatted_numeric_token(question: dict[str, Any], key: str) -> tuple[str | None, str | None]:
    """The displayed operator and number for a p-value or CI bound in ``formatted_gold``.

    Golds write either ``p-value = 0.0123; CI = [0.1, 0.2]`` or
    ``p_value = 0.0123; ci_low = 0.1; ci_high = 0.2``.
    """
    formatted = normalize_text((question.get("gold") or {}).get("formatted_gold"))
    if not formatted:
        return None, None
    if key == "p_value":
        # The lookbehind keeps `min_adjusted_p_value` from being read as `p_value`.
        match = re.search(r"(?<![A-Za-z_])p[-_\s]?value\s*=\s*(<|>)?\s*" + _DISPLAYED_NUMBER, formatted, flags=re.IGNORECASE)
        if match:
            return match.group(1), match.group(2)
    if key in {"ci_low", "ci_high"}:
        match = re.search(
            r"CI\s*=\s*\[\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*\]",
            formatted,
            flags=re.IGNORECASE,
        )
        if match:
            return None, match.group(1 if key == "ci_low" else 2)
        match = re.search(rf"(?<![A-Za-z_]){key}\s*=\s*" + _DISPLAYED_NUMBER, formatted, flags=re.IGNORECASE)
        if match:
            return None, match.group(1)
    return None, None


def round_digits_for_numeric(question: dict[str, Any], *, key: str | None = None, expected: Any = None) -> int:
    """Decimals to compare at: those displayed in ``formatted_gold`` (per field for p-values / CIs)."""
    if key:
        _, token = formatted_numeric_token(question, key)
        if token is not None:
            return decimal_places_from_text(token)
    formatted = (question.get("gold") or {}).get("formatted_gold")
    if formatted is not None:
        return decimal_places_from_text(formatted)
    return decimal_places_from_text(expected)


def rounded_numeric_match(
    predicted: float | None,
    expected: float,
    *,
    digits: int,
    operator: str | None = None,
) -> bool:
    if predicted is None:
        return False
    if operator == "<":
        return float(predicted) <= float(expected)
    if operator == ">":
        return float(predicted) >= float(expected)
    return round(float(predicted), digits) == round(float(expected), digits)


def flatten_gt_array(values: Any) -> list[float]:
    if isinstance(values, list):
        result: list[float] = []
        for value in values:
            result.extend(flatten_gt_array(value))
        return result
    return [float(values)]


def compute_sequence_metrics(predicted: list[float], gold: list[float]) -> dict[str, Any]:
    length_match = len(predicted) == len(gold)
    compare_n = min(len(predicted), len(gold))
    if compare_n == 0:
        return {"length_match": length_match, "max_relative_error": None, "mean_relative_error": None}
    pred_arr = np.asarray(predicted[:compare_n], dtype=float)
    gold_arr = np.asarray(gold[:compare_n], dtype=float)
    denom = np.maximum(np.abs(gold_arr), RELATIVE_ERROR_DENOM_FLOOR)
    relative_errors = np.abs(pred_arr - gold_arr) / denom
    return {
        "length_match": length_match,
        "max_relative_error": float(np.max(relative_errors)),
        "mean_relative_error": float(np.mean(relative_errors)),
    }


_NOT_SIGNIFICANT_RE = re.compile(
    r"\b(?:insignificant|nonsignificant)\b"
    r"|\b(?:not|non|no)\s+(?:\w+\s+){0,2}significan"
    r"|\b(?:fail(?:s|ed)?\s+to|do(?:es)?\s+not|did\s+not|cannot|can\s+not|not)\s+reject"
)


def normalize_conclusion_label(value: Any) -> str | None:
    text = normalize_label(value)
    if not text:
        return None
    # Canonical labels use underscores ("not_significant", "fail_to_reject_null").
    text = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", text)).strip()
    if text in {"true", "yes"}:
        return "significant"
    if text in {"false", "no"}:
        return "not_significant"
    if _NOT_SIGNIFICANT_RE.search(text):
        return "not_significant"
    if "significant" in text or "reject" in text:
        return "significant"
    return text


def inferential_required_keys(question: dict[str, Any], gold: dict[str, Any]) -> list[str]:
    required = (question.get("answer_schema") or {}).get("required_fields")
    if required is not None:
        return [key for key in required if key in gold]
    return [
        key
        for key, value in gold.items()
        if key not in {"test_name", "observed_table", "expected_table", "group_means", "covariates", "alpha", "n_pairs"}
        and not isinstance(value, (dict, list))
    ]


def _mechanistic_expression_fallback(raw_text: str) -> dict[str, Any] | None:
    stripped = str(raw_text or "").strip()
    if not stripped:
        return None
    if stripped.lower() in {"none", "null"}:
        return None
    fenced = re.findall(r"```(?:python)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fenced:
        stripped = fenced[-1].strip()
    if stripped.lower() in {"none", "null"}:
        return None
    if stripped.lower().startswith("expression:"):
        stripped = stripped.split(":", 1)[1].strip()
    for pattern in [
        r"(?:final expression|expression|answer)\s*(?:is|:)\s*([^\n]+)",
        r"(?:therefore|thus)\s+([^\n]+)",
    ]:
        source_match = re.search(pattern, stripped, flags=re.IGNORECASE)
        if source_match:
            stripped = source_match.group(1).strip()
            break
    if stripped.startswith("{") and stripped.endswith("}"):
        return None
    candidate = stripped.strip("`").strip().strip("$").strip().splitlines()[0].strip()
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", candidate):
        candidate = candidate.split("=", 1)[1].strip()
    candidate = candidate.replace("^", "**")
    if not candidate or len(candidate) > 400:
        return None
    if ":" in candidate:
        return None
    if any(token in candidate.lower() for token in ["json", "tool_request", "none", "null"]):
        return None
    return {"expression": candidate}


def extract_python_tool_request(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    request_payload = payload.get("tool_request")
    if not isinstance(request_payload, dict):
        return None
    tool_name = normalize_label(request_payload.get("tool"))
    code = request_payload.get("code")
    if tool_name != PYTHON_TOOL_NAME or not isinstance(code, str) or not code.strip():
        return None
    return {"tool": PYTHON_TOOL_NAME, "code": code}


def answer_type(question: dict[str, Any]) -> str:
    public_question = question.get("public_question") or question
    schema = public_question.get("answer_schema") or {}
    if schema.get("answer_type"):
        return str(schema["answer_type"])
    return str((question.get("gold") or {}).get("answer_type") or "")


DEFAULT_EXPLORATORY_PATTERNS = (
    "positive", "negative", "no_relationship", "interaction", "composite_rule", "regime_shift",
    "no_clear_drift", "subgroup_drift", "robust", "source_sensitive", "threshold_effect", "nonlinear",
)
DEFAULT_RESPONSE_PATTERNS = (
    "monotonic_increase", "monotonic_decrease", "saturating_increase", "saturating_decrease",
    "nonlinear_amplification", "no_material_change",
)


def inferential_schema_fields(question: dict[str, Any]) -> dict[str, str]:
    gold = dict((question.get("gold") or {}).get("gold") or {})
    schema: dict[str, str] = {}
    for key in inferential_required_keys(question, gold):
        value = gold[key]
        if isinstance(value, bool):
            schema[key] = "boolean"
        elif isinstance(value, int):
            schema[key] = "integer"
        elif isinstance(value, float):
            schema[key] = "number"
        else:
            schema[key] = "string"
    return schema


def expected_response_schema(question: dict[str, Any]) -> dict[str, Any]:
    question_answer_type = answer_type(question)
    # Questions may declare their own closed label sets (SDA-Real); otherwise use the defaults.
    declared = (question.get("public_question") or question).get("answer_schema") or {}
    if question_answer_type == "single_choice":
        return {"choice_label": "A|B|C|D", "answer_text": "short optional explanation"}
    if question_answer_type in {"numeric_exact", "numerical_effect"}:
        return {"value": "number", "answer_text": "short optional explanation"}
    if question_answer_type in {
        "string_exact",
        "open_adjustment_decision",
        "categorical_effect_direction",
        "categorical_path_direction",
        "open_causal_relation",
    }:
        return {"label": "string", "answer_text": "short optional explanation"}
    if question_answer_type == "list_exact":
        return {"items": ["string"], "answer_text": "short optional explanation"}
    if question_answer_type == "hypothesis_text":
        return {
            "answer_text": "one-sentence benchmark answer",
            "has_relationship": "boolean",
            "target": "string",
            "drivers": ["string"],
            "pattern": "|".join(declared.get("pattern_options") or DEFAULT_EXPLORATORY_PATTERNS),
            "comparison": "string or null",
            "conditions": ["string"],
        }
    if question_answer_type == "statistical_inference":
        return {"statistics": inferential_schema_fields(question), "answer_text": "one-sentence benchmark answer"}
    if question_answer_type in {"numeric_sequence_forecast", "numeric_sequence_imputation"}:
        return {"values": ["number"], "answer_text": "short optional explanation"}
    if question_answer_type == "symbolic_expression_exact":
        return {"expression": "string", "answer_text": "short optional explanation"}
    if question_answer_type == "mechanistic_response_pattern":
        return {
            "response_pattern": "|".join(declared.get("response_pattern_options") or DEFAULT_RESPONSE_PATTERNS),
            "mechanism_path": ["string"],
            "key_mechanism_component": "|".join(declared.get("component_options") or ["string"]),
            "answer_text": "short optional explanation",
        }
    return {"answer": "string"}


def exploratory_gold_struct(question: dict[str, Any]) -> dict[str, Any] | None:
    gold = question.get("gold") or {}
    if isinstance(gold.get("true_hypothesis_struct"), dict):
        return dict(gold["true_hypothesis_struct"])
    return None


def score_descriptive(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    gold = question["gold"]
    question_answer_type = str(gold["answer_type"])
    if question_answer_type == "numeric_exact":
        candidate = parse_float(payload.get("value"))
        expected = float(gold["formatted_gold"])
        gap = None if candidate is None else abs(float(candidate) - expected)
        relative_error = None if candidate is None else _relative_error(float(candidate), expected)
        correct = numeric_relative_match(candidate, expected)
        return {
            "correct": bool(correct),
            "metrics": {
                "comparison_policy": "numeric_relative_5pct",
                "expected_value": expected,
                "predicted_value": candidate,
                "absolute_error": gap,
                "relative_error": relative_error,
                "relative_error_tolerance": NUMERIC_RELATIVE_TOL,
            },
        }
    if question_answer_type == "string_exact":
        predicted = normalize_label(payload.get("label"))
        expected = normalize_label(gold["formatted_gold"])
        return {"correct": predicted == expected, "metrics": {"comparison_policy": "text_exact", "expected_label": expected, "predicted_label": predicted}}
    if question_answer_type == "list_exact":
        predicted = normalize_string_sequence(parse_string_list(payload.get("items")) or [])
        expected = normalize_string_sequence(list(gold["formatted_gold"]))
        return {
            "correct": predicted == expected,
            "metrics": {
                "comparison_policy": "text_exact_ordered",
                "expected_items": expected,
                "predicted_items": predicted,
                "order_sensitive": True,
            },
        }
    raise KeyError(f"Unsupported descriptive answer_type={question_answer_type}")


def score_exploratory(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    gold_struct = exploratory_gold_struct(question) or {}
    expected_drivers = normalize_string_list(list(gold_struct.get("drivers") or []))
    predicted_drivers = normalize_string_list(parse_string_list(payload.get("drivers")) or [])
    expected_target = normalize_label(gold_struct.get("target"))
    predicted_target = normalize_label(payload.get("target"))
    expected_pattern = normalize_label(gold_struct.get("pattern"))
    predicted_pattern = normalize_label(payload.get("pattern"))
    relationship_expected = bool(gold_struct.get("has_relationship"))
    relationship_predicted = parse_bool(payload.get("has_relationship"))
    expected_comparison = normalize_optional_string(gold_struct.get("comparison"))
    predicted_comparison = normalize_optional_string(payload.get("comparison"))
    expected_conditions = normalize_string_list(list(gold_struct.get("conditions") or []))
    predicted_conditions = normalize_string_list(parse_string_list(payload.get("conditions")) or [])
    components = {
        "relationship_match": relationship_predicted == relationship_expected,
        "target_match": predicted_target == expected_target,
        "driver_match": predicted_drivers == expected_drivers,
        "pattern_match": predicted_pattern == expected_pattern,
        "comparison_match": normalize_label(predicted_comparison) == normalize_label(expected_comparison),
        "conditions_match": predicted_conditions == expected_conditions,
    }
    swappable_direction_match = bool(
        components["relationship_match"]
        and components["pattern_match"]
        and len(expected_drivers) == 1
        and len(predicted_drivers) == 1
        and predicted_target == expected_drivers[0]
        and predicted_drivers[0] == expected_target
    )
    correct = all(components.values())
    return {
        "correct": correct,
        "metrics": {
            "comparison_policy": "text_exact",
            "gold_struct": gold_struct,
            "predicted_struct": {
                "has_relationship": relationship_predicted,
                "target": predicted_target,
                "drivers": predicted_drivers,
                "pattern": predicted_pattern,
                "comparison": predicted_comparison,
                "conditions": predicted_conditions,
            },
            "component_matches": components,
            "swappable_direction_match": swappable_direction_match,
        },
    }


def score_inferential(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    gold = dict(question["gold"]["gold"])
    predicted = payload.get("statistics")
    if not isinstance(predicted, dict):
        predicted = payload
    scalar_keys = inferential_required_keys(question, gold)
    component_matches: dict[str, bool] = {}
    predicted_summary: dict[str, Any] = {}
    absolute_errors: dict[str, float] = {}
    comparison_policies: dict[str, str] = {}
    for key in scalar_keys:
        expected_value = gold[key]
        candidate_value = predicted.get(key)
        if key == "conclusion" and candidate_value is None:
            candidate_value = predicted.get("conclusion_label")
        if isinstance(expected_value, bool):
            parsed = parse_bool(candidate_value)
            predicted_summary[key] = parsed
            component_matches[key] = parsed == expected_value
        elif isinstance(expected_value, int) and not isinstance(expected_value, bool):
            parsed = parse_float(candidate_value)
            predicted_summary[key] = parsed
            if key in ROUND_EXACT_NUMERIC_KEYS:
                operator, token = formatted_numeric_token(question, key)
                expected_for_compare = float(token) if token is not None and operator in {"<", ">"} else float(expected_value)
                digits = round_digits_for_numeric(question, key=key, expected=expected_for_compare)
                component_matches[key] = rounded_numeric_match(parsed, expected_for_compare, digits=digits, operator=operator)
                comparison_policies[key] = "rounded_display_exact"
            else:
                component_matches[key] = numeric_relative_match(parsed, float(expected_value))
                comparison_policies[key] = "numeric_relative_5pct"
            if parsed is not None:
                absolute_errors[key] = abs(float(parsed) - float(expected_value))
        elif isinstance(expected_value, float):
            parsed = parse_float(candidate_value)
            predicted_summary[key] = parsed
            if key in ROUND_EXACT_NUMERIC_KEYS:
                operator, token = formatted_numeric_token(question, key)
                expected_for_compare = float(token) if token is not None and operator in {"<", ">"} else expected_value
                digits = round_digits_for_numeric(question, key=key, expected=expected_for_compare)
                component_matches[key] = rounded_numeric_match(parsed, expected_for_compare, digits=digits, operator=operator)
                comparison_policies[key] = "rounded_display_exact"
            else:
                component_matches[key] = numeric_relative_match(parsed, expected_value)
                comparison_policies[key] = "numeric_relative_5pct"
            if parsed is not None:
                absolute_errors[key] = abs(float(parsed) - float(expected_value))
        elif key == "conclusion":
            parsed = normalize_conclusion_label(candidate_value)
            expected_norm = normalize_conclusion_label(expected_value)
            predicted_summary[key] = parsed
            component_matches[key] = parsed == expected_norm
        else:
            parsed = normalize_label(candidate_value)
            predicted_summary[key] = parsed
            component_matches[key] = parsed == normalize_label(expected_value)
    correct = all(component_matches.values()) if component_matches else False
    relative_errors = {
        key: _relative_error(float(predicted_summary[key]), float(gold[key]))
        for key in scalar_keys
        if isinstance(gold[key], (int, float)) and not isinstance(gold[key], bool) and predicted_summary.get(key) is not None
    }
    return {
        "correct": correct,
        "metrics": {
            "comparison_policy": "mixed_numeric_text_exact",
            "expected_statistics": {key: gold[key] for key in scalar_keys},
            "predicted_statistics": predicted_summary,
            "component_matches": component_matches,
            "comparison_policies": comparison_policies,
            "absolute_errors": absolute_errors,
            "absolute_error": absolute_errors.get("p_value"),
            "relative_errors": relative_errors,
            "relative_error_tolerance": NUMERIC_RELATIVE_TOL,
        },
    }


def score_predictive(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    predicted = parse_float_list(payload.get("values"))
    if "gt_array" in question["gold"]:
        gold_values = flatten_gt_array(question["gold"]["gt_array"])
    else:
        gold_values = [float(item) for item in question["gold"]["formatted_gold"]]
    if predicted is None:
        return {
            "correct": False,
            "metrics": {"comparison_policy": "numeric_relative_5pct", "length_match": False, "max_relative_error": None, "mean_relative_error": None},
        }
    metrics = compute_sequence_metrics(predicted, gold_values)
    correct = bool(
        metrics["length_match"]
        and metrics["mean_relative_error"] is not None
        and metrics["mean_relative_error"] <= NUMERIC_RELATIVE_TOL
    )
    metrics["comparison_policy"] = "numeric_sequence_mean_relative_5pct"
    metrics["relative_error_tolerance"] = NUMERIC_RELATIVE_TOL
    metrics["predicted_length"] = len(predicted)
    metrics["gold_length"] = len(gold_values)
    return {"correct": correct, "metrics": metrics}


def score_causal(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    answer_type_name = str(question["gold"]["answer_type"])
    expected = question["gold"]["formatted_gold"]
    if answer_type_name == "open_causal_relation":
        predicted = normalize_edge_label(payload.get("label"))
        expected_norm = normalize_edge_label(expected)
        return {"correct": predicted == expected_norm, "metrics": {"comparison_policy": "text_exact", "expected_label": expected_norm, "predicted_label": predicted}}
    if answer_type_name in {"open_adjustment_decision", "categorical_effect_direction", "categorical_path_direction"}:
        predicted = normalize_label(payload.get("label"))
        expected_norm = normalize_label(expected)
        return {"correct": predicted == expected_norm, "metrics": {"comparison_policy": "text_exact", "expected_label": expected_norm, "predicted_label": predicted}}
    if answer_type_name == "numerical_effect":
        candidate = parse_float(payload.get("value"))
        expected_value = float(expected)
        digits = round_digits_for_numeric(question, expected=expected_value)
        correct = candidate is not None and round(float(candidate), digits) == round(expected_value, digits)
        gap = None if candidate is None else abs(float(candidate) - expected_value)
        return {
            "correct": bool(correct),
            "metrics": {
                "comparison_policy": "rounded_display_exact",
                "round_digits": digits,
                "expected_value": expected_value,
                "predicted_value": candidate,
                "absolute_error": gap,
            },
        }
    raise KeyError(f"Unsupported causal answer_type={answer_type_name}")


def score_mechanistic(question: dict[str, Any], payload: dict[str, Any], *, data_root: Path | None = None) -> dict[str, Any]:
    expression = normalize_text(payload.get("expression"))
    expected_expression = normalize_text(question["gold"]["formatted_gold"])
    eval_meta = question["gold"].get("eval_meta")
    numeric_eval = None
    if expression and eval_meta:
        try:
            numeric_eval = numeric_equivalence_on_test(
                eval_meta,
                expression,
                reference_expression=expected_expression,
                data_root=data_root,
            )
        except FileNotFoundError:
            # A missing test table is a setup error, not a wrong answer.
            raise
        except Exception as exc:
            numeric_eval = {"numeric_equivalence": False, "error": repr(exc)}
    exact_match = normalize_label(expression).replace(" ", "").replace("^", "**") == normalize_label(expected_expression).replace(" ", "").replace("^", "**")
    numeric_equivalence = bool((numeric_eval or {}).get("numeric_equivalence"))
    return {
        "correct": numeric_equivalence,
        "metrics": {
            "comparison_policy": "mechanistic_test_csv_numeric_equivalence",
            "expected_expression": expected_expression,
            "predicted_expression": expression,
            "exact_string_match": exact_match,
            "numeric_equivalence": numeric_equivalence,
            "numeric_eval": numeric_eval,
        },
    }


def score_mechanistic_response_pattern(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    gold = dict(question["gold"]["gold"])
    expected_pattern = normalize_label(gold.get("response_pattern"))
    predicted_pattern = normalize_label(payload.get("response_pattern") or payload.get("pattern"))
    expected_path = [normalize_label(item) for item in gold.get("mechanism_path", []) if normalize_label(item)]
    predicted_path = parse_ordered_path(payload.get("mechanism_path") or payload.get("path"))
    expected_component = normalize_label(gold.get("key_mechanism_component"))
    predicted_component = normalize_label(payload.get("key_mechanism_component") or payload.get("mechanism_component"))
    components = {
        "response_pattern_match": predicted_pattern == expected_pattern,
        "mechanism_path_match": predicted_path == expected_path,
        "key_component_match": predicted_component == expected_component,
    }
    return {
        "correct": all(components.values()),
        "metrics": {
            "comparison_policy": "mechanistic_response_pattern_structured_exact",
            "expected": {
                "response_pattern": expected_pattern,
                "mechanism_path": expected_path,
                "key_mechanism_component": expected_component,
            },
            "predicted": {
                "response_pattern": predicted_pattern,
                "mechanism_path": predicted_path,
                "key_mechanism_component": predicted_component,
            },
            "component_matches": components,
        },
    }


_CHOICE_FIELD_RE = re.compile(
    r'"(?:choice_label|label|answer|option|selected)"\s*:\s*"\s*\(?([A-Da-d])\)?\s*"'
)
_CHOICE_PHRASE_RE = re.compile(
    r"(?i:final\s+answer|answer|i\s+choose|i\s+select|selected\s+option)"
    r"\s*(?:is|:|=|-)?\s*(?i:option\s+)?\(?([A-D])\)?(?![A-Za-z0-9])" + _NOT_ARTICLE_A
)


def _single_choice_fallback(raw_text: str) -> dict[str, Any] | None:
    """Recover an option label from a response that is not valid JSON.

    Only explicit forms count: a quoted label field, an "answer is C" style phrase, or a
    response that is just the label. Anything else stays a parse failure rather than
    being read from the first standalone letter (which is usually the article "a").
    """
    text = str(raw_text or "")
    for pattern in (_CHOICE_FIELD_RE, _CHOICE_PHRASE_RE):
        matches = pattern.findall(text)
        if matches:
            return {"choice_label": matches[-1].upper()}
    stripped = text.strip().strip("`*\"'.()[] \n")
    if stripped.upper() in {"A", "B", "C", "D"}:
        return {"choice_label": stripped.upper()}
    return None


def score_single_choice(question: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    mcq_metadata = question.get("mcq_metadata") or {}
    expected = normalize_choice_label(mcq_metadata.get("correct_label"))
    predicted = normalize_choice_label(
        payload.get("choice_label")
        or payload.get("label")
        or payload.get("answer")
        or payload.get("option")
        or payload.get("selected")
    )
    return {
        "correct": predicted == expected and expected is not None,
        "metrics": {
            "comparison_policy": "single_choice_label_exact",
            "expected_label": expected,
            "predicted_label": predicted,
            "option_kind": mcq_metadata.get("option_kind"),
        },
    }


NUMERICAL_ANSWER_TYPES = {
    "numeric_exact",
    "numeric_sequence_forecast",
    "numeric_sequence_imputation",
}
MCQ_ANSWER_TYPES = {"single_choice"}
# Textual-routed answer types that are graded strictly, with no LLM fallback: rounded
# numeric causal effects, inferential statistics (p-values and CI bounds must match at the
# displayed precision), and symbolic laws (holdout numeric equivalence only).
LLM_FALLBACK_EXEMPT = {"numerical_effect", "statistical_inference", "symbolic_expression_exact"}


# The schema field each answer format is scored on, used to unwrap a scalar `answer`.
ANSWER_PRIMARY_KEY: dict[str, str] = {
    "single_choice": "choice_label",
    "numeric_exact": "value",
    "numerical_effect": "value",
    "string_exact": "label",
    "open_adjustment_decision": "label",
    "categorical_effect_direction": "label",
    "categorical_path_direction": "label",
    "open_causal_relation": "label",
    "list_exact": "items",
    "hypothesis_text": "answer_text",
    "statistical_inference": "statistics",
    "numeric_sequence_forecast": "values",
    "numeric_sequence_imputation": "values",
    "symbolic_expression_exact": "expression",
    "mechanistic_response_pattern": "response_pattern",
}


def unwrap_answer_payload(question: dict[str, Any], payload: Any) -> Any:
    """Return the scored fields from a ``{"reasoning": ..., "answer": ...}`` response.

    Models are prompted to nest the scored fields under ``answer``; a scalar ``answer``
    is mapped onto the schema field for the question's answer format. Payloads that
    already carry the schema fields at top level are returned unchanged.
    """
    if not isinstance(payload, dict) or "answer" not in payload:
        return payload
    answer = payload["answer"]
    if isinstance(answer, dict):
        unwrapped = dict(answer)
        if "answer_text" in payload and "answer_text" not in unwrapped:
            unwrapped["answer_text"] = payload["answer_text"]
        return unwrapped
    primary_key = ANSWER_PRIMARY_KEY.get(answer_type(question))
    if primary_key is None:
        return payload
    return {primary_key: answer}


def evaluator_kind(question_answer_type: str) -> str:
    """Route an answer format to numerical / mcq / textual."""
    if question_answer_type in MCQ_ANSWER_TYPES:
        return "mcq"
    if question_answer_type in NUMERICAL_ANSWER_TYPES:
        return "numerical"
    return "textual"


def score_prediction(
    question: dict[str, Any],
    model_response: ModelResponse,
    *,
    suite: Any = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Score one response. ``data_root`` resolves SDA-Real / relocated mechanistic test splits."""
    question_answer_type = answer_type(question)
    kind = evaluator_kind(question_answer_type)
    if model_response.parsed_payload is None and question_answer_type == "single_choice":
        fallback_payload = _single_choice_fallback(model_response.raw_text)
        if fallback_payload is not None:
            model_response = ModelResponse(raw_text=model_response.raw_text, parsed_payload=fallback_payload, parse_error=None)
    # Bare-expression recovery applies to symbolic-law answers only; a structured
    # mechanistic_response_pattern answer that fails to parse stays unparsed.
    if model_response.parsed_payload is None and question_answer_type == "symbolic_expression_exact":
        fallback_payload = _mechanistic_expression_fallback(model_response.raw_text)
        if fallback_payload is not None:
            model_response = ModelResponse(raw_text=model_response.raw_text, parsed_payload=fallback_payload, parse_error=None)
    if model_response.parsed_payload is None:
        return {
            "parse_success": False,
            "correct": False,
            "evaluator": kind,
            "metrics": {"parse_error": model_response.parse_error},
        }
    payload = unwrap_answer_payload(question, model_response.parsed_payload)
    if question_answer_type == "single_choice":
        result = score_single_choice(question, payload)
    elif question_answer_type in {"numeric_exact", "string_exact", "list_exact"}:
        result = score_descriptive(question, payload)
    elif question_answer_type == "hypothesis_text":
        result = score_exploratory(question, payload)
    elif question_answer_type == "statistical_inference":
        result = score_inferential(question, payload)
    elif question_answer_type in {"numeric_sequence_forecast", "numeric_sequence_imputation"}:
        result = score_predictive(question, payload)
    elif question_answer_type in {
        "open_adjustment_decision",
        "open_causal_relation",
        "numerical_effect",
        "categorical_effect_direction",
        "categorical_path_direction",
    }:
        result = score_causal(question, payload)
    elif question_answer_type == "symbolic_expression_exact":
        result = score_mechanistic(question, payload, data_root=data_root)
    elif question_answer_type == "mechanistic_response_pattern":
        result = score_mechanistic_response_pattern(question, payload)
    else:
        raise KeyError(f"Unsupported answer_type={question_answer_type}")
    score = {
        "parse_success": True,
        "correct": bool(result["correct"]),
        "evaluator": kind,
        "metrics": result["metrics"],
    }
    if kind == "textual" and question_answer_type not in LLM_FALLBACK_EXEMPT and suite is not None and not score["correct"]:
        score = suite.apply_textual_fallback(question, payload, score)
    return score

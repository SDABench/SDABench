"""Model-facing prompt construction and public-question sanitization (deleak)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import json

import pandas as pd

from .io import PUBLIC_QUESTION_FIELDS, dataset_name, resolve_reference_path, safe_relative
from .scoring import answer_type, expected_response_schema, exploratory_gold_struct


def csv_preview_for_prompt(path: Path, *, max_rows: int, max_chars: int, preview_mode: str) -> str:
    frame = pd.read_csv(path)
    if preview_mode == "primary":
        if len(frame) <= max_rows:
            csv_text = frame.to_csv(index=False)
        else:
            head_rows = max_rows // 2
            tail_rows = max_rows - head_rows
            excerpt = pd.concat([frame.head(head_rows), frame.tail(tail_rows)], axis=0)
            csv_text = excerpt.to_csv(index=False)
            csv_text += f"\n# NOTE: primary table excerpt; showing {len(excerpt)} of {len(frame)} rows.\n"
    else:
        preview_rows = min(max_rows, 20)
        if len(frame) <= preview_rows:
            csv_text = frame.to_csv(index=False)
        else:
            excerpt = frame.head(preview_rows)
            csv_text = excerpt.to_csv(index=False)
            csv_text += f"\n# NOTE: supplementary preview only; showing first {len(excerpt)} of {len(frame)} rows.\n"
    if len(csv_text) > max_chars:
        return csv_text[:max_chars] + "\n# NOTE: preview truncated for prompt budget.\n"
    return csv_text


def sanitize_public_question_for_model(question: dict[str, Any]) -> dict[str, Any]:
    """The model-facing view of a question: public fields only (never gold or scoring metadata)."""
    public_question = question.get("public_question") or question
    return {key: deepcopy(public_question[key]) for key in PUBLIC_QUESTION_FIELDS if key in public_question}


def build_prompt_dataset_section(question: dict[str, Any], *, max_rows: int, max_chars: int) -> str:
    public_question = sanitize_public_question_for_model(question)
    task = str(public_question.get("task") or "")
    sections: list[str] = []
    if task == "exploratory":
        file_notes = [
            "For exploratory tasks, use the displayed table content as the main evidence for qualitative relationship judgments.",
            "You may still use the local Python tool for exact subgroup filtering or summary checks when needed.",
        ]
    else:
        file_notes = [
            "Preferred workflow: use the local Python tool to load and analyze files from the provided paths.",
            "Treat CSV previews as supplementary context only; do not rely on them as the sole basis for an exact answer.",
        ]
    input_view = public_question.get("input_view_path")
    if input_view:
        input_path = resolve_reference_path(input_view)
        try:
            frame = pd.read_csv(input_path) if input_path.suffix.lower() == ".csv" else None
        except Exception:
            frame = None
        file_notes.append(f"Primary input file: {safe_relative(input_path)}")
        if frame is not None:
            file_notes.append(f"Primary input file shape: {frame.shape[0]} rows x {frame.shape[1]} columns")
        if input_path.exists() and input_path.suffix.lower() == ".csv":
            sections.append(
                ("Primary data table excerpt:\n" if task == "exploratory" else "Supplementary CSV preview of primary input file:\n")
                + f"PATH: {safe_relative(input_path)}\n"
                + "CSV PREVIEW:\n"
                + csv_preview_for_prompt(
                    input_path,
                    max_rows=max_rows,
                    max_chars=max_chars,
                    preview_mode="primary" if task == "exploratory" else "supplementary",
                )
            )
    spec_path = public_question.get("causal_spec_path")
    if spec_path:
        file_notes.append(f"Causal specification file: {safe_relative(resolve_reference_path(spec_path))}")
    if public_question.get("analysis_id"):
        file_notes.append(f"Analysis id in the specification's `analyses` list: {public_question['analysis_id']}")
    return "\n\n".join(["Available public files and analysis policy:\n- " + "\n- ".join(file_notes)] + sections)


CAUSAL_DAG_NAME = "causal_dag.json"
CAUSAL_SCM_NAME = "causal_scm.json"


def question_spec_path(question: dict[str, Any]) -> str | None:
    public_question = question.get("public_question") or question
    spec_path = public_question.get("causal_spec_path")
    return str(spec_path) if spec_path else None


def causal_spec_kind(question: dict[str, Any]) -> str | None:
    """`dag` for structural causal questions (bare DAG in causal_dag.json), `scm` for
    interventional/mediation questions (public SCM in causal_scm.json), else None.
    In SDA-Synth the structural questions are `open_adjustment_decision` / `open_causal_relation`."""
    if str(question.get("task") or (question.get("public_question") or {}).get("task") or "") != "causal":
        return None
    spec_path = question_spec_path(question) or ""
    if spec_path.endswith(CAUSAL_DAG_NAME):
        return "dag"
    if spec_path.endswith(CAUSAL_SCM_NAME):
        return "scm"
    return None  # e.g. SDA-Real causal questions, which ship no specification file


CAUSAL_DAG_INSTRUCTION = (
    "For this causal question, `CAUSAL_SPEC_PATH` is the causal graph (`causal_dag.json`; the question's 'manifest' "
    "or 'causal graph'): it provides only the DAG (`directed_edges`, `edge_rules`), units, the treatment range, and the "
    "decision protocols - no role labels or structural equations. Read it and the CSV, find the entry of `analyses` "
    "whose `analysis_id` is `ANALYSIS_ID`, apply its `public_estimator` row filters, then derive the answer from the "
    "graph itself: the backdoor criterion plus the declared support diagnostics for adjustment membership, or the "
    "sample-dominant regime and its `edge_rules` for direct-edge queries. Do not assume role labels (confounder, "
    "mediator, instrument, ...) that the graph does not imply."
)
CAUSAL_SCM_INSTRUCTION = (
    "For this causal question, read `CAUSAL_SPEC_PATH` (the public SCM specification, `causal_scm.json`; the "
    "question's 'manifest' or 'SCM packet') and the CSV: find the entry of `analyses` whose `analysis_id` is "
    "`ANALYSIS_ID` and follow its `public_estimator`, row filters, mediator order, and the SCM equations instead of "
    "guessing from correlations."
)

CAUSAL_NO_SPEC_INSTRUCTION = (
    "For this causal question, the question text and the CSV are complete: apply the estimator, covariates, fixed "
    "effects, interactions, row filters, and decision rule exactly as the question states them."
)


def build_protocol_instructions(*, tool_protocol: str, question: dict[str, Any] | None = None) -> list[str]:
    kind = causal_spec_kind(question) if question is not None else None
    if kind == "dag":
        causal_lines = [CAUSAL_DAG_INSTRUCTION]
    elif kind == "scm":
        causal_lines = [CAUSAL_SCM_INSTRUCTION]
    elif question is not None and str(question.get("task") or (question.get("public_question") or {}).get("task") or "") == "causal":
        causal_lines = [CAUSAL_NO_SPEC_INSTRUCTION]  # SDA-Real causal questions ship no specification file
    else:
        # Non-causal questions keep the same prompt structure with a generic causal note.
        causal_lines = [
            "For causal tasks, read `CAUSAL_SPEC_PATH` and the CSV: structural questions (adjustment membership, direct "
            "edges) ship a bare causal graph and are derived with the backdoor criterion / regime edge rules; "
            "interventional and mediation questions ship the public SCM and follow `public_estimator`, row filters, "
            "mediator order, and the SCM equations."
        ]
    return [
        "Return JSON only.",
        "If you need exact computation, return a Python tool request first: "
        '{"tool_request": {"tool": "python", "code": "RESULT = ..."}}. '
        "The code must assign the final useful object to RESULT.",
        "Inside Python, prefer the provided helpers: `df = read_csv(INPUT_VIEW_PATH)`, `read_json(...)`, and `read_text(...)`; other benchmark files use the same path prefix as `INPUT_VIEW_PATH`.",
        *causal_lines,
        "After receiving a tool result, return the final answer JSON matching the schema.",
        "The final answer must not be a tool result, file dump, stdout dump, or diagnostic object.",
    ]


def final_answer_required_keys(question: dict[str, Any]) -> list[str]:
    question_answer_type = answer_type(question)
    if question_answer_type == "single_choice":
        return ["choice_label"]
    if question_answer_type in {"numeric_exact", "numerical_effect"}:
        return ["value"]
    if question_answer_type in {
        "string_exact",
        "open_adjustment_decision",
        "categorical_effect_direction",
        "categorical_path_direction",
        "open_causal_relation",
    }:
        return ["label"]
    if question_answer_type == "list_exact":
        return ["items"]
    if question_answer_type == "hypothesis_text":
        return ["answer_text", "has_relationship", "target", "drivers", "pattern", "comparison", "conditions"]
    if question_answer_type == "statistical_inference":
        return ["statistics"]
    if question_answer_type in {"numeric_sequence_forecast", "numeric_sequence_imputation"}:
        return ["values"]
    if question_answer_type == "symbolic_expression_exact":
        return ["expression"]
    if question_answer_type == "mechanistic_response_pattern":
        return ["response_pattern", "mechanism_path", "key_mechanism_component"]
    return ["answer"]


def final_answer_shape_example(question: dict[str, Any]) -> dict[str, Any]:
    question_answer_type = answer_type(question)
    if question_answer_type == "single_choice":
        return {"choice_label": "A", "answer_text": "optional short explanation"}
    if question_answer_type in {"numeric_exact", "numerical_effect"}:
        return {"value": 12.345, "answer_text": "optional short explanation"}
    if question_answer_type in {
        "string_exact",
        "open_adjustment_decision",
        "categorical_effect_direction",
        "categorical_path_direction",
        "open_causal_relation",
    }:
        return {"label": "required_canonical_label", "answer_text": "optional short explanation"}
    if question_answer_type == "list_exact":
        return {"items": ["item_a", "item_b"], "answer_text": "optional short explanation"}
    if question_answer_type == "hypothesis_text":
        return {
            "answer_text": "one-sentence benchmark answer",
            "has_relationship": True,
            "target": "target_variable_name",
            "drivers": ["driver_variable_name"],
            "pattern": "canonical_pattern_label",
            "comparison": "canonical comparison text or null",
            "conditions": ["canonical condition text"],
        }
    if question_answer_type == "statistical_inference":
        return {"statistics": {"p_value": 0.012, "significant": True, "conclusion": "significant"}, "answer_text": "optional short explanation"}
    if question_answer_type in {"numeric_sequence_forecast", "numeric_sequence_imputation"}:
        return {"values": [1.0, 2.0, 3.0], "answer_text": "optional short explanation"}
    if question_answer_type == "symbolic_expression_exact":
        return {"expression": "x + 0.1 * y", "answer_text": "optional short explanation"}
    if question_answer_type == "mechanistic_response_pattern":
        return {
            "response_pattern": "monotonic_increase",
            "mechanism_path": ["driver", "intermediate", "target"],
            "key_mechanism_component": "michaelis_menten_saturation",
            "answer_text": "optional short explanation",
        }
    return {"answer": "required answer"}


def build_final_answer_contract(question: dict[str, Any], *, tool_protocol: str) -> dict[str, Any]:
    return {
        "required_answer_keys": final_answer_required_keys(question),
        "allowed_optional_keys": ["answer_text"],
        "forbidden_answer_keys": [
            "ok",
            "result",
            "stdout",
            "stderr",
            "dataset_name",
            "tool_request",
        ],
        "hard_rules": [
            "Do not copy the Python tool result, file content, dataframe preview, stdout, or diagnostic object into the answer.",
            "Extract the requested scalar, label, list, expression, or structured fields and return only those schema fields.",
            "The response must be valid JSON with double-quoted keys and strings.",
            "Do not wrap the JSON in markdown fences.",
        ],
        "expected_response_schema": expected_response_schema(question),
    }


EVALUATION_SYSTEM_PROMPT = (
    "You are solving a scientific data-analysis task. Reason from the provided\n"
    "public data only, and return one strict JSON object with two fields:\n"
    'a "reasoning" field (your step-by-step analysis) and an "answer" field\n'
    "(the final result in the required schema)."
)


def build_question_block(public_question: dict[str, Any], *, is_mcq: bool) -> str:
    """Question text; for MCQ the four options A/B/C/D are appended to the question."""
    question_text = str(public_question.get("question") or "")
    choices = public_question.get("choices") if is_mcq else None
    if not choices:
        return question_text
    options = "\n".join(f"{choice['label']}. {choice['text']}" for choice in choices)
    return f"{question_text}\n\n{options}"


def build_messages(question: dict[str, Any], *, max_rows: int, max_chars: int, tool_protocol: str) -> list[dict[str, str]]:
    public_question = sanitize_public_question_for_model(question)
    is_mcq = answer_type(question) == "single_choice"
    required_schema = {
        "reasoning": "<step-by-step analysis of how you reached the answer>",
        "answer": final_answer_shape_example(question),
    }
    answering_rules = build_final_answer_contract(question, tool_protocol=tool_protocol)
    if is_mcq:
        answering_rules["hard_rules"] = [
            "Return exactly one option label; compute from the data before choosing.",
            *answering_rules["hard_rules"],
        ]
    user_parts = [
        f"Task: {question.get('task')}",
        f"Domain: {question.get('domain')}        Dataset: {dataset_name(question)}",
        "",
        "Question:",
        build_question_block(public_question, is_mcq=is_mcq),
        "",
        'Required JSON schema:  # scoring: only "answer" is scored.',
        json.dumps(required_schema, ensure_ascii=False, indent=2),
        "",
        "Tool protocol:",
        *[f"  - {line}" for line in build_protocol_instructions(tool_protocol=tool_protocol, question=question)],
        "",
        "Answering rules:",
        json.dumps(answering_rules, ensure_ascii=False, indent=2),
        "",
        "Public data context:",
        build_prompt_dataset_section(question, max_rows=max_rows, max_chars=max_chars),
    ]
    return [
        {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def public_tool_context(question: dict[str, Any]) -> dict[str, Any]:
    public_question = sanitize_public_question_for_model(question)
    public_question.pop("gold", None)
    public_question.pop("task", None)
    public_question.pop("question_id", None)
    return public_question


LLM_EVALUATOR_SYSTEM_PROMPT = (
    "You grade scientific data-analysis answers across all six task types. Decide\n"
    "whether the MODEL ANSWER conveys the SAME finding as the REFERENCE for the\n"
    'QUESTION. Return JSON only: {"correct": true|false}.\n'
    "\n"
    "Rules:\n"
    "- Numbers must match the reference value (rounding / format ok); a different\n"
    "  numeric value is INCORRECT.\n"
    "- For categorical / text / structured answers, accept semantically equivalent\n"
    "  wording. Equivalent examples:\n"
    '    "increases" == "monotonic_increase"\n'
    '    "decelerating" == "saturating_decrease"\n'
    '    "extinction_subtraction_term" == "subtractive extinction term"\n'
    '    "1/sqrt(n) divisor" == "inverse-root sample-size term 1/sqrt(n)"\n'
    "- The answer must identify the SAME variables / target / direction / mechanism;\n"
    "  a different variable, opposite direction, wrong mechanism, or missing/mismatched\n"
    "  condition or comparison (when listed in REFERENCE FIELDS) is INCORRECT.\n"
    "- Ignore phrasing, field names, ordering, and formatting."
)


def build_llm_evaluator_messages(question: dict[str, Any], predicted_payload: dict[str, Any], score: dict[str, Any]) -> list[dict[str, str]]:
    """One judge prompt shared by all six task types (Appendix, LLM Evaluator Fallback)."""
    gold = question["gold"]
    model_answer = json.dumps(predicted_payload, ensure_ascii=False)
    lines = [
        f"QUESTION:         {question['question']}",
        f"REFERENCE ANSWER: {gold['formatted_gold']}   (answer type: {gold['answer_type']})",
    ]
    if gold.get("answer_type") == "hypothesis_text":
        gold_struct = exploratory_gold_struct(question)
        if gold_struct:
            structured_ref = {
                key: gold_struct.get(key)
                for key in ("has_relationship", "target", "drivers", "pattern", "comparison", "conditions")
                if key == "has_relationship" or gold_struct.get(key) not in (None, [], "")
            }
            if structured_ref:
                lines.append(f"REFERENCE FIELDS: {json.dumps(structured_ref, ensure_ascii=False)}")
    lines.append(f"MODEL ANSWER:     {model_answer}")
    user_content = "\n".join(lines)
    return [
        {"role": "system", "content": LLM_EVALUATOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

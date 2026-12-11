"""Regression tests for the scoring pipeline and the Python tool.

Run from the SDABench root:  python -m unittest discover -s tests
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sdabench import scoring as scoring_module  # noqa: E402
from sdabench.data import load_benchmark  # noqa: E402
from sdabench.io import ModelResponse  # noqa: E402
from sdabench.prompts import build_messages, public_tool_context, sanitize_public_question_for_model  # noqa: E402
from sdabench.scoring import (  # noqa: E402
    _single_choice_fallback,
    exploratory_gold_struct,
    normalize_choice_label,
    normalize_conclusion_label,
    score_prediction,
)
from sdabench.tools import run_python_tool  # noqa: E402

ALL_TASKS = ["descriptive", "exploratory", "inferential", "predictive", "causal", "mechanistic"]
SYNTH_DATA = ROOT / "sda_synth" / "data"


def load_synth(tasks: list[str] = ALL_TASKS, *, mcq: bool = False) -> list[dict]:
    suffix = "_mcq" if mcq else ""
    args = argparse.Namespace(
        questions=Path(f"sda_synth/questions/questions{suffix}.json"),
        answer_key=Path(f"sda_synth/questions/answer_key{suffix}.json"),
        tasks=tasks,
        sample_per_task=-1,
        sample_total=None,
        seed=7,
        split="all",
    )
    return load_benchmark(args, SYNTH_DATA)


def gold_payload(question: dict) -> dict:
    """The ideal answer, built from the gold record, in the schema the prompt asks for."""
    gold = question["gold"]
    kind = gold["answer_type"]
    formatted = gold.get("formatted_gold")
    sequence = gold.get("gt_array", formatted)
    return {
        "numeric_exact": {"value": formatted},
        "numerical_effect": {"value": formatted},
        "string_exact": {"label": formatted},
        "open_adjustment_decision": {"label": formatted},
        "categorical_effect_direction": {"label": formatted},
        "categorical_path_direction": {"label": formatted},
        "open_causal_relation": {"label": formatted},
        "list_exact": {"items": formatted},
        "statistical_inference": {"statistics": gold.get("gold")},
        "numeric_sequence_forecast": {"values": sequence},
        "numeric_sequence_imputation": {"values": sequence},
        "symbolic_expression_exact": {"expression": formatted},
        "mechanistic_response_pattern": gold.get("gold"),
        "hypothesis_text": exploratory_gold_struct(question) or {},
    }[kind]


class GoldRoundTripTest(unittest.TestCase):
    def test_every_synth_gold_scores_correct(self) -> None:
        failures = []
        for question in load_synth():
            score = score_prediction(question, ModelResponse("", {"answer": gold_payload(question)}), suite=None)
            if not score["correct"]:
                failures.append(question["question_id"])
        self.assertEqual(failures, [])

    def test_every_synth_mcq_gold_label_scores_correct(self) -> None:
        for question in load_synth(mcq=True):
            label = question["mcq_metadata"]["correct_label"]
            score = score_prediction(question, ModelResponse("", {"answer": {"choice_label": label}}), suite=None)
            self.assertTrue(score["correct"], question["question_id"])


class MechanisticShortcutTest(unittest.TestCase):
    def test_target_column_name_is_not_an_equivalent_law(self) -> None:
        checked = 0
        for question in load_synth(["mechanistic"]):
            if question["gold"]["answer_type"] != "symbolic_expression_exact":
                continue
            target = question["gold"]["eval_meta"].get("target_var")
            if not target:
                continue
            checked += 1
            score = score_prediction(question, ModelResponse("", {"answer": {"expression": target}}), suite=None)
            self.assertFalse(score["correct"], question["question_id"])
        self.assertEqual(checked, 300)

    def test_rescaled_gold_is_rejected(self) -> None:
        question = next(
            q for q in load_synth(["mechanistic"]) if q["gold"]["answer_type"] == "symbolic_expression_exact"
        )
        wrong = f"1.1*({question['gold']['formatted_gold']})"
        score = score_prediction(question, ModelResponse("", {"answer": {"expression": wrong}}), suite=None)
        self.assertFalse(score["correct"])


class ConclusionLabelTest(unittest.TestCase):
    def test_labels(self) -> None:
        cases = {
            "not_significant": "not_significant",
            "Not Significant": "not_significant",
            "non-significant": "not_significant",
            "insignificant": "not_significant",
            "no significant association": "not_significant",
            "not statistically significant": "not_significant",
            "fail to reject H0": "not_significant",
            "fail_to_reject_null": "not_significant",
            "do not reject the null": "not_significant",
            "significant": "significant",
            "statistically significant": "significant",
            "reject the null": "significant",
            "reject_null": "significant",
            "true": "significant",
            "false": "not_significant",
        }
        for text, expected in cases.items():
            self.assertEqual(normalize_conclusion_label(text), expected, text)


class ChoiceLabelTest(unittest.TestCase):
    def test_answer_field_values(self) -> None:
        cases = {
            "C": "C",
            "c": "C",
            "(b)": "B",
            "Option C": "C",
            "C. 0.45": "C",
            "D: increases": "D",
            "A reasonable choice is C": None,
            "a": "A",
        }
        for text, expected in cases.items():
            self.assertEqual(normalize_choice_label(text), expected, text)

    def test_raw_text_fallback(self) -> None:
        cases = {
            "I think a reasonable choice is C": None,
            "Let a denote the slope; the answer is D": "D",
            'Broken JSON {"reasoning": "...", "answer": {"choice_label": "B"': "B",
            "Final answer: (C)": "C",
            "B": "B",
            "After computing a regression, I am not sure.": None,
        }
        for text, expected in cases.items():
            result = _single_choice_fallback(text)
            self.assertEqual(None if result is None else result["choice_label"], expected, text)


class PythonToolTest(unittest.TestCase):
    QUESTION = {
        "public_question": {
            "task": "descriptive",
            "question": "q",
            "input_view_path": "sda_synth/data/Biology/bio_007/cross_section.csv",
        }
    }

    def test_printed_json_does_not_replace_result(self) -> None:
        result = run_python_tool(
            self.QUESTION,
            code="import json\nprint(json.dumps({'debug': 1}))\nRESULT = 42",
            timeout_seconds=60,
            data_root=SYNTH_DATA,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], 42)
        self.assertIn('"debug"', result["stdout"])

    def test_timeout_is_reported_to_the_model(self) -> None:
        result = run_python_tool(self.QUESTION, code="import time\ntime.sleep(10)\nRESULT = 1", timeout_seconds=1, data_root=SYNTH_DATA)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "timeout")

    def test_reads_task_view(self) -> None:
        result = run_python_tool(
            self.QUESTION,
            code="df = read_csv(INPUT_VIEW_PATH)\nRESULT = int(len(df))",
            timeout_seconds=60,
            data_root=SYNTH_DATA,
        )
        self.assertTrue(result["ok"], result)
        self.assertGreater(result["result"], 0)


# ---------------------------------------------------------------------------
# P0-2: two-tier causal specifications (causal_dag.json vs causal_scm.json)

CAUSAL_LEAK_KEYS = {
    "recommended_adjustment_set", "do_not_adjust_roles", "graph_roles", "confounders", "mediator", "mediators",
    "effect_modifier", "instrument_or_proxy", "collider_or_post_treatment", "confounder_rationale",
    "mediator_model", "mediator_models", "outcome_models", "treatment_coefficient", "parent_mediator_coefficients",
    "covariate_coefficients", "auxiliary_coefficients", "interaction_terms", "mechanism_terms",
    "regime_interactions", "intercept",
}
STRUCTURAL_CAUSAL_TYPES = {"open_adjustment_decision", "open_causal_relation"}
QUESTION_FILES = ROOT / "sda_synth" / "questions"


def all_json_keys(obj) -> set:
    keys = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(key)
            keys |= all_json_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            keys |= all_json_keys(value)
    return keys


def structural_question_ids() -> set:
    payload = json.loads((QUESTION_FILES / "questions.json").read_text(encoding="utf-8"))
    return {
        q["question_id"]
        for q in payload["questions"]
        if q["task"] == "causal" and q["answer_schema"]["answer_type"] in STRUCTURAL_CAUSAL_TYPES
    }


def apply_row_filter(frame: pd.DataFrame, row_filter: list) -> pd.DataFrame:
    for rule in row_filter or []:
        if rule["kind"] == "numeric_between":
            low, high = rule["between"]
            values = pd.to_numeric(frame[rule["column"]], errors="coerce")
            frame = frame[(values >= low) & (values <= high)]
        elif rule["kind"] == "categorical_equals":
            frame = frame[frame[rule["column"]].astype(str) == str(rule["equals"])]
        else:
            raise KeyError(rule["kind"])
    return frame


def graph_analysis(question: dict) -> tuple[dict, dict]:
    graph = json.loads(Path(question["causal_spec_path"]).read_text(encoding="utf-8"))
    analysis = {a["analysis_id"]: a for a in graph["analyses"]}[question["analysis_id"]]
    return graph, analysis["public_estimator"]


def solve_adjustment_from_graph(question: dict) -> str:
    """Pure DAG backdoor criterion + support diagnostics, from causal_dag.json and the CSV only."""
    graph, estimator = graph_analysis(question)
    dag = graph["causal_graph"]
    children = collections.defaultdict(set)
    for source, target in dag["directed_edges"]:
        children[source].add(target)

    def reachable(start: str, goal: str, avoid: str | None = None) -> bool:
        seen, stack = {start}, [start]
        while stack:
            node = stack.pop()
            for nxt in children.get(node, ()):
                if nxt == avoid:
                    continue
                if nxt == goal:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    treatment, outcome, candidate = estimator["treatment"], estimator["outcome"], estimator["candidate_variable"]
    is_descendant = reachable(treatment, candidate)
    backdoor = (
        candidate not in {treatment, outcome}
        and not is_descendant
        and reachable(candidate, treatment)
        and reachable(candidate, outcome, avoid=treatment)
    )
    protocol = dag["adjustment_decision_protocol"]
    frame = apply_row_filter(pd.read_csv(question["input_view_path"], dtype=str, keep_default_na=False), estimator["row_filter"])
    values = frame[candidate]
    missing = values.isin(protocol["missing_tokens"])
    treat = pd.to_numeric(frame[treatment], errors="coerce")
    span = dag["treatment_range"]["max"] - dag["treatment_range"]["min"]
    supported = (
        len(frame) >= protocol["minimum_effective_rows"]
        and (1 - missing.mean()) >= protocol["minimum_complete_fraction"]
        and values[~missing].nunique() >= protocol["minimum_distinct_candidate_values"]
        and (treat.max() - treat.min()) / span >= protocol["minimum_treatment_range_fraction"]
    )
    return "control" if backdoor and supported else "do_not_control"


def solve_edge_from_graph(question: dict) -> str:
    graph, estimator = graph_analysis(question)
    frame = apply_row_filter(pd.read_csv(question["input_view_path"]), estimator["row_filter"])
    selection = estimator["regime_selection"]
    counts = frame[selection["column"]].astype(str).value_counts()
    level = next(lv for lv in selection["level_order"] if counts.get(lv, 0) == counts.max())

    def active(rule: dict) -> bool:
        if "active_when" in rule:
            return level == str(rule["active_when"]["equals"])
        if "inactive_when" in rule:
            return level != str(rule["inactive_when"]["equals"])
        return True

    a, b = estimator["source"], estimator["target"]
    for rule in graph["causal_graph"]["edge_rules"]:
        if active(rule) and {rule["source"], rule["target"]} == {a, b}:
            return f"{rule['source']} -> {rule['target']}"
    return "No direct edge"


STRUCTURAL_ESTIMANDS = {"support_aware_backdoor_adjustment_membership", "data_conditioned_directed_edge_lookup"}


class CausalGraphDeleakTest(unittest.TestCase):
    def test_spec_files_exist_without_leak_keys(self) -> None:
        scm_files = sorted(SYNTH_DATA.glob("*/*/causal_scm.json"))
        self.assertEqual(len(scm_files), 50)
        for scm_path in scm_files:
            dag_path = scm_path.with_name("causal_dag.json")
            self.assertTrue(dag_path.exists(), dag_path)
            dag = json.loads(dag_path.read_text(encoding="utf-8"))
            self.assertEqual(set(dag), {"causal_graph", "analyses"}, dag_path)
            self.assertEqual(all_json_keys(dag) & CAUSAL_LEAK_KEYS, set(), dag_path)
            self.assertEqual({a["public_estimator"]["estimand"] for a in dag["analyses"]}, STRUCTURAL_ESTIMANDS)
            scm = json.loads(scm_path.read_text(encoding="utf-8"))
            self.assertEqual(set(scm), {"public_scm", "analyses"}, scm_path)
            self.assertEqual(all_json_keys(scm) & {"recommended_adjustment_set", "do_not_adjust_roles"}, set(), scm_path)
            self.assertEqual({a["public_estimator"]["estimand"] for a in scm["analyses"]} & STRUCTURAL_ESTIMANDS, set())
            # Interventional/mediation questions still get the public SCM equations.
            self.assertIn("outcome_models", scm["public_scm"])
            for spec in (dag, scm):
                self.assertEqual({a["public_estimator"]["input_table"] for a in spec["analyses"]}, {"causal.csv"})

    def test_questions_point_at_the_right_spec(self) -> None:
        structural = structural_question_ids()
        self.assertEqual(len(structural), 370)
        for name in ("questions.json", "questions_mcq.json"):
            records = json.loads((QUESTION_FILES / name).read_text(encoding="utf-8"))["questions"]
            counts = collections.Counter()
            for record in records:
                if record["task"] != "causal":
                    self.assertNotIn("causal_spec_path", record)
                    continue
                expected = "causal_dag.json" if record["question_id"] in structural else "causal_scm.json"
                counts[expected] += 1
                self.assertTrue(record["causal_spec_path"].endswith("/" + expected), (name, record["question_id"]))
                self.assertTrue(record["input_view_path"].endswith("/causal.csv"), (name, record["question_id"]))
                spec = json.loads((SYNTH_DATA / record["causal_spec_path"][len("sda_synth/data/"):]).read_text(encoding="utf-8"))
                self.assertIn(record["analysis_id"], {a["analysis_id"] for a in spec["analyses"]})
                if record["question_id"] in structural:
                    self.assertNotIn("scm", record["question"].lower(), (name, record["question_id"]))
            self.assertEqual(counts, {"causal_dag.json": 370, "causal_scm.json": 630}, name)

    def test_pure_dag_backdoor_reproduces_adjustment_gold(self) -> None:
        questions = [q for q in load_synth(["causal"]) if q["gold"]["answer_type"] == "open_adjustment_decision"]
        self.assertEqual(len(questions), 200)
        mismatches = [q["question_id"] for q in questions if solve_adjustment_from_graph(q) != q["gold"]["gold"]]
        self.assertEqual(mismatches, [])

    def test_edge_rules_reproduce_direct_edge_gold(self) -> None:
        questions = [q for q in load_synth(["causal"]) if q["gold"]["answer_type"] == "open_causal_relation"]
        self.assertEqual(len(questions), 170)
        mismatches = [
            q["question_id"]
            for q in questions
            if solve_edge_from_graph(q).replace(" ", "").lower() != str(q["gold"]["formatted_gold"]).replace(" ", "").lower()
        ]
        self.assertEqual(mismatches, [])

    def test_python_tool_blocks_scm_for_structural_questions(self) -> None:
        causal = load_synth(["causal"])
        structural = next(q for q in causal if q["gold"]["answer_type"] == "open_adjustment_decision")
        interventional = next(q for q in causal if q["gold"]["answer_type"] == "numerical_effect")
        scm_path = structural["causal_spec_path"].replace("causal_dag.json", "causal_scm.json")

        allowed = run_python_tool(structural, code="RESULT = sorted(read_json(CAUSAL_SPEC_PATH))", timeout_seconds=60, data_root=SYNTH_DATA)
        self.assertTrue(allowed["ok"], allowed)
        self.assertEqual(allowed["result"], ["analyses", "causal_graph"])
        for code in [f"RESULT = read_json({scm_path!r})", f"RESULT = open({scm_path!r}).read()"]:
            blocked = run_python_tool(structural, code=code, timeout_seconds=60, data_root=SYNTH_DATA)
            self.assertFalse(blocked["ok"])
            self.assertIn("PermissionError", blocked["stderr"])

        scm_ok = run_python_tool(interventional, code="RESULT = 'outcome_models' in read_json(CAUSAL_SPEC_PATH)['public_scm']", timeout_seconds=60, data_root=SYNTH_DATA)
        self.assertTrue(scm_ok["ok"], scm_ok)
        self.assertTrue(scm_ok["result"])

    def test_prompt_instruction_matches_spec_tier(self) -> None:
        causal = load_synth(["causal"])
        structural = next(q for q in causal if q["gold"]["answer_type"] == "open_causal_relation")
        interventional = next(q for q in causal if q["gold"]["answer_type"] == "numerical_effect")
        structural_prompt = build_messages(structural, max_rows=40, max_chars=20000, tool_protocol="json")[1]["content"]
        interventional_prompt = build_messages(interventional, max_rows=40, max_chars=20000, tool_protocol="json")[1]["content"]
        self.assertIn("causal_dag.json", structural_prompt)
        self.assertNotIn("causal_scm.json", structural_prompt)
        self.assertIn("backdoor criterion", structural_prompt)
        self.assertNotIn("SCM equations", structural_prompt)
        self.assertIn(structural["analysis_id"], structural_prompt)
        self.assertIn("causal_scm.json", interventional_prompt)
        self.assertIn("SCM equations", interventional_prompt)
        self.assertIn(interventional["analysis_id"], interventional_prompt)


# ---------------------------------------------------------------------------
# P0-1: mechanistic holdout isolation


class MechanisticHoldoutIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.questions = load_synth(["mechanistic"])
        cls.symbolic = next(
            q for q in cls.questions
            if q["gold"]["answer_type"] == "symbolic_expression_exact" and q["input_view_path"].endswith("/mechanistic/m01_train.csv")
        )

    def test_prompt_never_mentions_holdout(self) -> None:
        for question in self.questions[:: 25]:
            content = "\n".join(m["content"] for m in build_messages(question, max_rows=40, max_chars=20000, tool_protocol="json"))
            self.assertNotIn("_test.csv", content, question["question_id"])
            self.assertNotIn("Mechanistic holdout file", content, question["question_id"])
        content = build_messages(self.symbolic, max_rows=40, max_chars=20000, tool_protocol="json")[1]["content"]
        self.assertIn("m01_train.csv", content)

    def test_python_tool_blocks_test_split(self) -> None:
        split_dir = Path(self.symbolic["input_view_path"]).parent
        test_csv = str(split_dir / "m01_test.csv")
        self.assertTrue(Path(test_csv).exists())
        self.assertEqual(self.symbolic["gold"]["eval_meta"]["test_view_path"], test_csv)
        for code in [
            f"RESULT = len(read_csv({test_csv!r}))",
            f"import pandas as pd\nRESULT = len(pd.read_csv({test_csv!r}))",
            f"RESULT = open({test_csv.upper().replace(str(split_dir).upper(), str(split_dir))!r}).read()",
        ]:
            blocked = run_python_tool(self.symbolic, code=code, timeout_seconds=60, data_root=SYNTH_DATA)
            self.assertFalse(blocked["ok"], code)
            self.assertIn("PermissionError: Holdout test split is not accessible to the model.", blocked["stderr"])
        allowed = run_python_tool(
            self.symbolic,
            code="RESULT = [len(read_csv(INPUT_VIEW_PATH))]",
            timeout_seconds=60,
            data_root=SYNTH_DATA,
        )
        self.assertTrue(allowed["ok"], allowed)
        self.assertGreater(allowed["result"][0], 0)

    def test_scorer_still_reads_test_split(self) -> None:
        gold = self.symbolic["gold"]["formatted_gold"]
        score = score_prediction(self.symbolic, ModelResponse("", {"answer": {"expression": gold}}), suite=None)
        self.assertTrue(score["correct"])
        self.assertIsNotNone(score["metrics"]["numeric_eval"].get("nmse"))


# ---------------------------------------------------------------------------
# P0-3: scorer alignment (no LLM override of symbolic laws; no bogus expression wrap)


class _SpySuite:
    def __init__(self) -> None:
        self.calls = 0

    def apply_textual_fallback(self, question, payload, score):
        self.calls += 1
        updated = dict(score)
        updated["correct"] = True
        return updated


class ScoringAlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        questions = load_synth(["mechanistic"])
        cls.symbolic = next(q for q in questions if q["gold"]["answer_type"] == "symbolic_expression_exact")
        cls.pattern = next(q for q in questions if q["gold"]["answer_type"] == "mechanistic_response_pattern")

    def test_wrong_symbolic_expression_is_not_sent_to_llm(self) -> None:
        spy = _SpySuite()
        wrong = f"1.1*({self.symbolic['gold']['formatted_gold']})"
        score = score_prediction(self.symbolic, ModelResponse("", {"answer": {"expression": wrong}}), suite=spy)
        self.assertFalse(score["correct"])
        self.assertEqual(spy.calls, 0)

    def test_wrong_response_pattern_keeps_llm_fallback(self) -> None:
        spy = _SpySuite()
        payload = {"response_pattern": "not_a_pattern", "mechanism_path": ["x"], "key_mechanism_component": "y"}
        score_prediction(self.pattern, ModelResponse("", {"answer": payload}), suite=spy)
        self.assertEqual(spy.calls, 1)

    def test_unparseable_response_pattern_is_not_wrapped_as_expression(self) -> None:
        spy = _SpySuite()
        raw = "monotonic_increase via driver -> target"
        with mock.patch.object(scoring_module, "_mechanistic_expression_fallback", wraps=scoring_module._mechanistic_expression_fallback) as fallback:
            score = score_prediction(self.pattern, ModelResponse(raw, None, "not json"), suite=spy)
        self.assertFalse(score["parse_success"])
        self.assertFalse(score["correct"])
        fallback.assert_not_called()
        self.assertEqual(spy.calls, 0)

    def test_wrong_inferential_answer_is_not_sent_to_llm(self) -> None:
        question = next(q for q in load_synth(["inferential"]) if "p_value" in q["gold"]["gold"])
        stats = dict(question["gold"]["gold"], p_value=float(question["gold"]["gold"]["p_value"]) + 0.01)
        spy = _SpySuite()
        score = score_prediction(question, ModelResponse("", {"answer": {"statistics": stats}}), suite=spy)
        self.assertFalse(score["correct"])
        self.assertEqual(spy.calls, 0)

    def test_bare_symbolic_expression_is_still_recovered(self) -> None:
        gold = self.symbolic["gold"]["formatted_gold"]
        score = score_prediction(self.symbolic, ModelResponse(gold, None, "not json"), suite=None)
        self.assertTrue(score["parse_success"])
        self.assertTrue(score["correct"])

    def test_exploratory_llm_judge_receives_conditions_and_comparison(self) -> None:
        from sdabench.prompts import build_llm_evaluator_messages

        exploratory = load_synth(["exploratory"])
        with_both = next(
            q for q in exploratory
            if (exploratory_gold_struct(q) or {}).get("comparison") and (exploratory_gold_struct(q) or {}).get("conditions")
        )
        struct = exploratory_gold_struct(with_both)
        msgs = build_llm_evaluator_messages(with_both, {"answer_text": "test"}, {"correct": False})
        user_msg = msgs[1]["content"]
        self.assertIn("REFERENCE FIELDS:", user_msg)
        self.assertIn(struct["comparison"], user_msg)
        for cond in struct["conditions"]:
            self.assertIn(cond, user_msg)

        no_rel = next(
            (q for q in exploratory if (exploratory_gold_struct(q) or {}).get("has_relationship") is False),
            None,
        )
        if no_rel is not None:
            msgs_no_rel = build_llm_evaluator_messages(no_rel, {"answer_text": "test"}, {"correct": False})
            self.assertIn('"has_relationship": false', msgs_no_rel[1]["content"])



# ---------------------------------------------------------------------------
# Release hardening: tool sandbox, JSON extraction, scoring parsers, LLM client,
# SDA-Real loading, CLI, and runner outputs.

import io as _stdlib_io  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from urllib import error as urllib_error  # noqa: E402

import numpy as np  # noqa: E402

from sdabench import llm as llm_module  # noqa: E402
from sdabench import mechanistic as mechanistic_module  # noqa: E402
from sdabench import runner as runner_module  # noqa: E402
from sdabench.data import remap_data_paths, resolve_data_root  # noqa: E402
from sdabench.io import extract_json_object  # noqa: E402
from sdabench.llm import build_chat_payload, call_chat_api, normalize_content  # noqa: E402
from sdabench.scoring import parse_float  # noqa: E402

SDA_REAL_QUESTIONS = ROOT / "sda_real" / "questions"
REAL_DATA = ROOT / "sda_real" / "data"


def load_real(data_root: Path, tasks: list[str] = ALL_TASKS, *, mcq: bool = False) -> list[dict]:
    suffix = "_mcq" if mcq else ""
    args = argparse.Namespace(
        questions=SDA_REAL_QUESTIONS / f"questions{suffix}.json",
        answer_key=SDA_REAL_QUESTIONS / f"answer_key{suffix}.json",
        tasks=tasks,
        sample_per_task=-1,
        sample_total=None,
        seed=7,
        split="all",
    )
    return load_benchmark(args, data_root)


class ToolSandboxTest(unittest.TestCase):
    QUESTION = PythonToolTest.QUESTION

    def run_tool(self, code: str, question: dict | None = None, data_root: Path = SYNTH_DATA) -> dict:
        return run_python_tool(question or self.QUESTION, code=code, timeout_seconds=60, data_root=data_root)

    def test_site_packages_imports_work(self) -> None:
        result = self.run_tool("import sympy\nRESULT = str(sympy.sqrt(8))")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["result"], "2*sqrt(2)")

    def test_pandas_and_unusual_results_are_serialized(self) -> None:
        result = self.run_tool(
            "df = read_csv(INPUT_VIEW_PATH)\n"
            "RESULT = {'head': df.head(2), 'col': df.iloc[:3, 0], 'set': {2, 1}, 'z': 1+2j,"
            " 'nan': float('nan'), 'inf': np.inf, 'n': np.int64(3)}"
        )
        self.assertTrue(result["ok"], result)
        payload = result["result"]
        self.assertEqual(len(payload["head"]), 2)
        self.assertIsInstance(payload["head"][0], dict)
        self.assertEqual(len(payload["col"]), 3)
        self.assertEqual(payload["set"], [1, 2])
        self.assertEqual(payload["z"], "(1+2j)")
        self.assertIsNone(payload["nan"])
        self.assertIsNone(payload["inf"])
        self.assertEqual(payload["n"], 3)

    def test_large_dataframe_result_is_truncated(self) -> None:
        result = self.run_tool("import pandas as pd\nRESULT = pd.DataFrame({'x': range(5000)})")
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["result"]["truncated_dataframe"])
        self.assertEqual(result["result"]["n_rows"], 5000)

    def test_guard_internals_are_not_in_the_model_namespace(self) -> None:
        names = self.run_tool("RESULT = sorted(globals())")
        self.assertTrue(names["ok"], names)
        for hidden in ("_ORIGINAL_OPEN", "PROJECT_ROOT", "DATA_ROOT", "os", "builtins"):
            self.assertNotIn(hidden, names["result"])
        for public in ("read_csv", "read_json", "read_text", "INPUT_VIEW_PATH", "CAUSAL_SPEC_PATH", "ANALYSIS_ID", "QUESTION", "np", "pd", "RESULT"):
            self.assertIn(public, names["result"])
        for removed in ("MANIFEST_PATH", "SOURCE_CATALOG_PATH", "META_DATA", "INPUT_PARAMS"):
            self.assertNotIn(removed, names["result"])
        missing = self.run_tool("RESULT = _ORIGINAL_OPEN")
        self.assertFalse(missing["ok"])
        self.assertIn("NameError", missing["stderr"])
        answer_key = str(ROOT / "sda_synth" / "questions" / "answer_key.json")
        for code in [f"RESULT = open({answer_key!r}).read(10)", f"RESULT = read_json({answer_key!r})"]:
            blocked = self.run_tool(code)
            self.assertFalse(blocked["ok"], code)
            self.assertIn("PermissionError", blocked["stderr"])

    def test_os_open_flags_and_bytes_paths(self) -> None:
        allowed = self.run_tool(
            "import os\nfd = os.open(INPUT_VIEW_PATH, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))\n"
            "RESULT = [len(os.read(fd, 16)), len(open(INPUT_VIEW_PATH.encode()).read(16))]"
        )
        self.assertTrue(allowed["ok"], allowed)
        self.assertEqual(allowed["result"], [16, 16])
        for code in [
            "import os\nRESULT = os.open(INPUT_VIEW_PATH, os.O_RDONLY | os.O_APPEND)",
            "import os\nRESULT = os.open(INPUT_VIEW_PATH, os.O_WRONLY)",
            "RESULT = open(b'/etc/hosts').read()",
        ]:
            blocked = self.run_tool(code)
            self.assertFalse(blocked["ok"], code)
            self.assertIn("PermissionError", blocked["stderr"])

    def test_question_files_are_not_readable(self) -> None:
        for other in [
            "sda_real/questions/answer_key.json",
            "sda_real/questions/questions.json",
            "sda_synth/questions/questions.json",
        ]:
            blocked = self.run_tool(f"RESULT = read_json({other!r})")
            self.assertFalse(blocked["ok"], other)
            self.assertIn("PermissionError", blocked["stderr"])


class ToolObservationTest(unittest.TestCase):
    def test_huge_result_is_truncated(self) -> None:
        observation = runner_module.format_tool_observation({"ok": True, "result": "x" * 100000, "stdout": ""})
        self.assertLess(len(observation), runner_module.MAX_TOOL_OBSERVATION_CHARS + 1000)
        self.assertIn("result_truncated", observation)

    def test_small_result_is_untouched(self) -> None:
        observation = runner_module.format_tool_observation({"ok": True, "result": [1, 2], "stdout": ""})
        self.assertNotIn("result_truncated", observation)
        self.assertIn('"result": [', observation)


class JsonExtractionTest(unittest.TestCase):
    def test_prose_braces_before_json(self) -> None:
        cases = [
            'The groups {A, B} differ. {"reasoning": "r", "answer": {"value": 1.5}}',
            'With $x_{1}$ and $\\beta_{0}$ we get {"answer": {"label": "control"}}',
            '```python\nRESULT = {"a": 1}\n```\nFinal:\n```json\n{"reasoning": "r", "answer": {"items": ["x"]}}\n```',
            '```python\ncounts = {k: v for k, v in pairs}\n```\n{"tool_request": {"tool": "python", "code": "RESULT = 1"}}',
        ]
        expected = [{"value": 1.5}, {"label": "control"}, {"items": ["x"]}, None]
        for text, answer in zip(cases, expected):
            payload = extract_json_object(text)
            if answer is None:
                self.assertIn("tool_request", payload, text)
            else:
                self.assertEqual(payload["answer"], answer, text)

    def test_nested_and_judge_payloads(self) -> None:
        self.assertEqual(
            extract_json_object('{"reasoning": "a {b} c", "answer": {"v": [1, {"k": 2}]}} trailing')["answer"],
            {"v": [1, {"k": 2}]},
        )
        self.assertEqual(extract_json_object('Verdict {x}: {"correct": true, "reason": "ok"}'), {"correct": True, "reason": "ok"})
        with self.assertRaises(ValueError):
            extract_json_object("no json {A, B} here")


class MechanisticSafetyTest(unittest.TestCase):
    FRAME = pd.DataFrame({"x": [0.1, 0.5, 1.0], "y": [1.0, 2.0, 3.0]})

    def test_erfc_vectorises(self) -> None:
        from scipy.special import erfc

        values = mechanistic_module._evaluate_expression(self.FRAME, "erfc(x) + y")
        np.testing.assert_allclose(values, erfc(self.FRAME["x"].to_numpy()) + self.FRAME["y"].to_numpy())

    def test_decimals_are_accepted(self) -> None:
        values = mechanistic_module._evaluate_expression(self.FRAME, "1.5*x + .5 - 1e-3*y^2 + 2.*x")
        np.testing.assert_allclose(values, 3.5 * self.FRAME["x"] + 0.5 - 1e-3 * self.FRAME["y"] ** 2)

    def test_code_injection_is_rejected_before_sympy(self) -> None:
        attacks = [
            "(lambda: 1)()",
            "__import__('os').system('echo hi')",
            "x.real",
            "x[0]",
            "x; y",
            "{1: 2}",
            '"x"',
            "open",
        ]
        for attack in attacks:
            with mock.patch.object(mechanistic_module.sympy, "parse_expr") as parse_expr:
                with self.assertRaises(ValueError, msg=attack):
                    mechanistic_module._evaluate_expression(self.FRAME, attack)
                parse_expr.assert_not_called()


class ParserTest(unittest.TestCase):
    def test_parse_float(self) -> None:
        cases = {
            True: None,
            False: None,
            "value is .5": 0.5,
            "-.5": -0.5,
            "1,234.5": 1234.5,
            "1,234,567": 1234567.0,
            "3e-2": 0.03,
            "about 12.5%": 12.5,
            "n/a": None,
        }
        for value, expected in cases.items():
            self.assertEqual(parse_float(value), expected, value)
        self.assertEqual(parse_float(np.float64(2.5)), 2.5)

    def test_article_a_is_not_option_a(self) -> None:
        self.assertIsNone(normalize_choice_label("A positive trend"))
        self.assertIsNone(_single_choice_fallback("The answer is A positive trend"))
        self.assertEqual(normalize_choice_label("A is correct"), "A")
        self.assertEqual(normalize_choice_label("C is correct"), "C")
        self.assertEqual(_single_choice_fallback("The answer is A because the slope is positive")["choice_label"], "A")
        self.assertEqual(_single_choice_fallback("The answer is A.")["choice_label"], "A")


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class LlmClientTest(unittest.TestCase):
    KWARGS = dict(api_key="k", model="m", messages=[], temperature=0.0, max_tokens=8, timeout_seconds=1, retries=3)

    def test_normalize_content_none(self) -> None:
        self.assertEqual(normalize_content(None), "")

    def http_error(self, code: int) -> urllib_error.HTTPError:
        return urllib_error.HTTPError("u", code, "Bad", {}, _stdlib_io.BytesIO(b'{"error": {"message": "bad param"}}'))

    def test_client_errors_are_not_retried_and_include_body(self) -> None:
        with mock.patch.object(llm_module.request, "urlopen", side_effect=self.http_error(400)) as urlopen, mock.patch.object(llm_module.time, "sleep"):
            with self.assertRaises(llm_module.ChatAPIError) as ctx:
                call_chat_api(**self.KWARGS)
        self.assertEqual(urlopen.call_count, 1)
        self.assertIn("bad param", str(ctx.exception))
        self.assertEqual(ctx.exception.status, 400)

    def test_server_errors_are_retried(self) -> None:
        ok = _FakeResponse({"choices": [{"message": {"content": "hi"}}]})
        with mock.patch.object(llm_module.request, "urlopen", side_effect=[self.http_error(503), ok]) as urlopen, mock.patch.object(llm_module.time, "sleep"):
            self.assertEqual(call_chat_api(**self.KWARGS), "hi")
        self.assertEqual(urlopen.call_count, 2)

    def test_openai_reasoning_payload(self) -> None:
        openai = "https://api.openai.com/v1/chat/completions"
        payload = build_chat_payload(model="gpt-5.4", messages=[], temperature=0.0, max_tokens=100, reasoning_config={"enabled": True, "effort": "high"}, base_url=openai)
        self.assertEqual(payload["max_completion_tokens"], 100)
        self.assertEqual(payload["reasoning_effort"], "high")
        for key in ("max_tokens", "temperature", "reasoning"):
            self.assertNotIn(key, payload)
        classic = build_chat_payload(model="gpt-4o", messages=[], temperature=0.0, max_tokens=100, base_url=openai)
        self.assertEqual((classic["temperature"], classic["max_tokens"]), (0.0, 100))
        router = build_chat_payload(model="openai/gpt-5", messages=[], temperature=0.0, max_tokens=100, reasoning_config={"enabled": True, "effort": "low"}, base_url="https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(router["reasoning"], {"enabled": True, "effort": "low"})
        self.assertEqual(router["max_tokens"], 100)


class HiddenMetadataTest(unittest.TestCase):
    def test_model_view_keeps_public_fields_only(self) -> None:
        from sdabench.io import PUBLIC_QUESTION_FIELDS

        for task in ALL_TASKS:
            question = {
                "task": task,
                "question_id": "bio_001__x__001",
                "question": "q",
                "private_note": "hidden",
                "gold": {"answer_type": "numeric_exact", "formatted_gold": "1.0"},
            }
            for record in (question, {"public_question": question}):
                for view in (sanitize_public_question_for_model(record), public_tool_context(record)):
                    self.assertLessEqual(set(view), set(PUBLIC_QUESTION_FIELDS), task)
                    self.assertNotIn("gold", view)
                    self.assertNotIn("private_note", view)
            self.assertIn("private_note", question)  # the input record is not mutated


PUBLIC_FIELDS = {"question_id", "domain", "task", "split", "question", "choices", "input_view_path", "causal_spec_path", "analysis_id", "answer_schema"}
SCHEMA_FIELDS = {"answer_type", "required_fields", "pattern_options", "response_pattern_options", "component_options"}
ANSWER_FIELDS = {"question_id", "domain", "task", "split", "gold", "mcq_metadata"}
GOLD_FIELDS = {"answer_type", "formatted_gold", "gold", "gt_array", "true_hypothesis_struct", "eval_meta"}


class ReleaseLayoutTest(unittest.TestCase):
    """Strict schema allowlists for released question and answer files."""

    def check_release(self, root: Path, name: str, n: int) -> None:
        self.assertEqual(
            sorted(p.name for p in (root / "questions").iterdir()),
            ["answer_key.json", "answer_key_mcq.json", "questions.json", "questions_mcq.json"],
        )
        for fmt, suffix in (("oeq", ""), ("mcq", "_mcq")):
            questions = json.loads((root / "questions" / f"questions{suffix}.json").read_text(encoding="utf-8"))
            answers = json.loads((root / "questions" / f"answer_key{suffix}.json").read_text(encoding="utf-8"))
            self.assertEqual(questions["benchmark"], name)
            self.assertEqual(set(questions), {"benchmark", "format", "questions"})
            self.assertEqual(set(answers), {"benchmark", "format", "answers"})
            self.assertEqual((questions["format"], answers["format"]), (fmt, fmt))
            self.assertEqual(len(questions["questions"]), n)
            self.assertEqual(len(answers["answers"]), n)
            for record in questions["questions"]:
                self.assertLessEqual(set(record), PUBLIC_FIELDS, record["question_id"])
                self.assertLessEqual(set(record["answer_schema"]), SCHEMA_FIELDS, record["question_id"])
                self.assertEqual("choices" in record, fmt == "mcq")
            for record in answers["answers"].values():
                self.assertLessEqual(set(record), ANSWER_FIELDS, record["question_id"])
                self.assertLessEqual(set(record["gold"]), GOLD_FIELDS, record["question_id"])
                self.assertEqual("mcq_metadata" in record, fmt == "mcq")

    def test_sda_synth(self) -> None:
        root = ROOT / "sda_synth"
        self.check_release(root, "SDA-Synth", 6000)
        expected = {"panel.csv", "cross_section.csv", "cross_source.csv", "paired_source.csv", "forecast.csv",
                    "imputation.csv", "causal.csv", "causal_dag.json", "causal_scm.json"}
        expected |= {f"mechanistic/m{n:02d}_train.csv" for n in range(1, 21)}
        expected |= {f"mechanistic/m{n:02d}_test.csv" for n in range(1, 17)}
        datasets = sorted(p for p in SYNTH_DATA.glob("*/*") if p.is_dir())
        self.assertEqual(len(datasets), 50)
        for dataset in datasets:
            files = {str(p.relative_to(dataset)) for p in dataset.rglob("*") if p.is_file()}
            self.assertEqual(files, expected, dataset)
        answers = json.loads((root / "questions" / "answer_key.json").read_text(encoding="utf-8"))["answers"]
        meta = [r["gold"]["eval_meta"] for r in answers.values() if "eval_meta" in r["gold"]]
        self.assertEqual(len(meta), 800)
        self.assertTrue(all(m["test_view_path"].endswith("_test.csv") and m["variables"] for m in meta))

    @unittest.skipUnless((ROOT / "sda_real" / "data").exists(), "SDA-Real not downloaded to sda_real/")
    def test_sda_real(self) -> None:
        root = ROOT / "sda_real"
        self.check_release(root, "SDA-Real", 527)
        self.assertEqual(sorted(p.name for p in (root / "metadata").iterdir()), ["dataset_sources.json"])
        sources = json.loads((root / "metadata" / "dataset_sources.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sources), 22)
        for entry in sources:
            self.assertEqual(set(entry), {"dataset_id", "domain", "upstream_source", "upstream_file", "source_url", "license", "data_origin"})
        data_files = [p for p in (root / "data").rglob("*") if p.is_file()]
        self.assertEqual(len(data_files), 107)
        answers = json.loads((root / "questions" / "answer_key.json").read_text(encoding="utf-8"))["answers"]
        self.assertEqual(sum("eval_meta" in r["gold"] for r in answers.values()), 14)


class DataLoadingTest(unittest.TestCase):
    def test_remap_data_paths(self) -> None:
        root = Path("/tmp/hf_real/data")
        payload = {
            "a": "sda_real/data/by_domain/Biology/bio001/tables/table001.csv",
            "b": ["sda_synth/data/Biology/bio_001/x.csv", "sda_real/data", "other/path/Biology/bio_001/x.csv"],
        }
        remapped = remap_data_paths(payload, root)
        self.assertEqual(remapped["a"], str(root.resolve() / "by_domain/Biology/bio001/tables/table001.csv"))
        self.assertEqual(remapped["b"][0], str(root.resolve() / "Biology/bio_001/x.csv"))
        self.assertEqual(remapped["b"][1], str(root.resolve()))
        self.assertEqual(remapped["b"][2], "other/path/Biology/bio_001/x.csv")  # not a data prefix

    def test_sda_real_defaults_to_its_own_data_root(self) -> None:
        args = argparse.Namespace(data_root=Path("sda_synth/data"), questions=Path("sda_real/questions/questions.json"))
        self.assertEqual(resolve_data_root(args), (ROOT / "sda_real" / "data").resolve())
        args = argparse.Namespace(data_root=Path("/custom/data"), questions=Path("sda_real/questions/questions.json"))
        self.assertEqual(resolve_data_root(args), Path("/custom/data"))

    def test_missing_input_file_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError) as ctx:
                load_real(Path(empty), ["descriptive"])
        self.assertIn("Hugging Face", str(ctx.exception))
        self.assertIn("--data-root", str(ctx.exception))


class SdaRealFixesTest(unittest.TestCase):
    """Regressions for strict p-value/CI display matching, label 0, causal prompts and holdout lookup."""

    @staticmethod
    def inferential(formatted: str, **gold) -> dict:
        schema = {"answer_type": "statistical_inference", "required_fields": list(gold)}
        return {"task": "inferential", "answer_schema": schema, "gold": {"answer_type": "statistical_inference", "formatted_gold": formatted, "gold": gold}}

    def score(self, question: dict, **stats) -> bool:
        return score_prediction(question, ModelResponse("", {"answer": {"statistics": stats}}), suite=None)["correct"]

    def test_p_value_uses_displayed_decimals(self) -> None:
        question = self.inferential("correlation = 0.2286; p_value = 0.0001; n = 273", p_value=0.0001)
        self.assertTrue(self.score(question, p_value=0.0001))
        self.assertTrue(self.score(question, p_value=0.00014))
        self.assertFalse(self.score(question, p_value=0.0499))
        self.assertFalse(self.score(question, p_value=0.0002))

    def test_exact_tiny_p_value_matches_displayed_zero(self) -> None:
        question = self.inferential("coefficient = 1.0; p_value = 0.0000; n = 10", p_value=0.0)
        self.assertTrue(self.score(question, p_value=1.76e-9))
        self.assertFalse(self.score(question, p_value=0.01))

    def test_ci_bounds_use_displayed_decimals(self) -> None:
        question = self.inferential("mean = 0.1365; ci_low = 0.1316; ci_high = 0.1413", ci_low=0.1316, ci_high=0.1413)
        self.assertTrue(self.score(question, ci_low=0.13163, ci_high=0.14128))
        self.assertFalse(self.score(question, ci_low=0.1330, ci_high=0.1413))
        self.assertFalse(self.score(question, ci_low=0.1316, ci_high=0.1440))

    def test_min_adjusted_p_value_is_not_read_as_p_value(self) -> None:
        question = self.inferential("min_adjusted_p_value = 0.0312; p_value = 0.0104", p_value=0.0104)
        self.assertEqual(scoring_module.formatted_numeric_token(question, "p_value"), (None, "0.0104"))
        question["gold"]["formatted_gold"] = "min_adjusted_p_value = 0.0312"
        self.assertEqual(scoring_module.formatted_numeric_token(question, "p_value"), (None, None))

    def test_integer_zero_label(self) -> None:
        question = {"answer_schema": {"answer_type": "string_exact"}, "gold": {"answer_type": "string_exact", "formatted_gold": "0"}}
        for label, expected in [(0, True), ("0", True), (1, False), (None, False), ("", False)]:
            score = score_prediction(question, ModelResponse("", {"answer": {"label": label}}), suite=None)
            self.assertEqual(score["correct"], expected, repr(label))

    def test_causal_prompt_without_spec_file(self) -> None:
        question = {"question_id": "q", "task": "causal", "question": "Estimate b.", "input_view_path": "x.csv", "answer_schema": {"answer_type": "numerical_effect"}}
        question = dict(question, public_question=dict(question), gold={"answer_type": "numerical_effect", "formatted_gold": "1.000"})
        text = json.dumps(build_messages(question, max_rows=40, max_chars=20000, tool_protocol="json"))
        self.assertIn("apply the estimator", text)
        self.assertNotIn("CAUSAL_SPEC_PATH", text)

    def test_missing_test_table_raises(self) -> None:
        question = {
            "task": "mechanistic",
            "answer_schema": {"answer_type": "symbolic_expression_exact"},
            "gold": {
                "answer_type": "symbolic_expression_exact",
                "formatted_gold": "a - b",
                "eval_meta": {"test_view_path": "/nonexistent/mechanistic/m01_test.csv", "variables": ["a", "b"]},
            },
        }
        with self.assertRaises(FileNotFoundError) as ctx:
            score_prediction(question, ModelResponse("", {"answer": {"expression": "a - b"}}), suite=None)
        self.assertIn("m01_test.csv", str(ctx.exception))


@unittest.skipUnless(REAL_DATA.exists(), "SDA-Real not downloaded to sda_real/")
class SdaRealTest(unittest.TestCase):
    def test_oeq_gold_round_trip(self) -> None:
        questions = load_real(REAL_DATA)
        self.assertEqual(len(questions), 527)
        failures = [
            q["question_id"]
            for q in questions
            if not score_prediction(q, ModelResponse("", {"answer": gold_payload(q)}), suite=None, data_root=REAL_DATA)["correct"]
        ]
        self.assertEqual(failures, [])

    def test_mcq_gold_round_trip(self) -> None:
        questions = load_real(REAL_DATA, mcq=True)
        self.assertEqual(len(questions), 527)
        failures = [
            q["question_id"]
            for q in questions
            if not score_prediction(q, ModelResponse("", {"answer": {"choice_label": q["mcq_metadata"]["correct_label"]}}), suite=None)["correct"]
        ]
        self.assertEqual(failures, [])

    def test_symbolic_laws_score_on_custom_data_root(self) -> None:
        symbolic = [q for q in load_real(REAL_DATA, ["mechanistic"]) if q["gold"]["answer_type"] == "symbolic_expression_exact"]
        self.assertEqual(len(symbolic), 14)
        for question in symbolic:
            gold = question["gold"]["formatted_gold"]
            score = score_prediction(question, ModelResponse("", {"answer": {"expression": gold}}), suite=None, data_root=REAL_DATA)
            self.assertTrue(score["correct"], (question["question_id"], score["metrics"]["numeric_eval"]))
            wrong = score_prediction(question, ModelResponse("", {"answer": {"expression": f"1.1*({gold})"}}), suite=None, data_root=REAL_DATA)
            self.assertFalse(wrong["correct"], question["question_id"])

    def test_closed_label_sets_contain_the_gold(self) -> None:
        for question in load_real(REAL_DATA, ["exploratory", "mechanistic"]):
            schema = (question.get("public_question") or question)["answer_schema"]
            if question["gold"]["answer_type"] == "hypothesis_text":
                self.assertIn(question["gold"]["true_hypothesis_struct"]["pattern"], schema["pattern_options"])
            elif question["gold"]["answer_type"] == "mechanistic_response_pattern":
                self.assertIn(question["gold"]["gold"]["response_pattern"], schema["response_pattern_options"])
                self.assertIn(question["gold"]["gold"]["key_mechanism_component"], schema["component_options"])

    def test_geo004_exact_p_value(self) -> None:
        question = next(q for q in load_real(REAL_DATA, ["inferential"]) if q["question_id"] == "geo004__inferential__072")
        stats = dict(question["gold"]["gold"], p_value=1.76e-9)
        self.assertTrue(score_prediction(question, ModelResponse("", {"answer": {"statistics": stats}}), suite=None)["correct"])
        stats["p_value"] = 0.0499
        self.assertFalse(score_prediction(question, ModelResponse("", {"answer": {"statistics": stats}}), suite=None)["correct"])

    def test_predictive_questions_cannot_read_raw_tables(self) -> None:
        questions = {q["question_id"]: q for q in load_real(REAL_DATA, ["descriptive", "predictive"])}
        raw = "sda_real/data/by_domain/Biology/bio006/tables/table001.csv"
        predictive = questions["bio006__predictive__000"]
        own = run_python_tool(predictive, code="RESULT = len(read_csv(INPUT_VIEW_PATH))", timeout_seconds=60, data_root=REAL_DATA)
        self.assertTrue(own["ok"], own)
        for code in [
            f"RESULT = len(read_csv({raw!r}))",
            "RESULT = len(read_csv(INPUT_VIEW_PATH.replace('__000__', '__002__')))",
        ]:
            blocked = run_python_tool(predictive, code=code, timeout_seconds=60, data_root=REAL_DATA)
            self.assertFalse(blocked["ok"], code)
            self.assertIn("Raw source tables", blocked["stderr"])
        descriptive = run_python_tool(questions["bio006__descriptive__005"], code=f"RESULT = len(read_csv({raw!r}))", timeout_seconds=60, data_root=REAL_DATA)
        self.assertTrue(descriptive["ok"], descriptive)


class CliTest(unittest.TestCase):
    def run_cli(self, *argv: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "evaluate.py", *argv], cwd=ROOT, capture_output=True, text=True, timeout=600)

    def test_help(self) -> None:
        completed = self.run_cli("--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for flag in ("--no-llm-evaluator", "--llm-evaluator-base-url", "--llm-evaluator-api-key-env", "--resume"):
            self.assertIn(flag, completed.stdout)

    def test_config_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = self.run_cli("--config", "configs/default_eval.json", "--dry-run", "--sample-per-task", "1", "--output-dir", tmp, "--overwrite")
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads((Path(tmp) / "run_config.json").read_text())["split"], "test")

    def test_llm_evaluator_flags(self) -> None:
        import evaluate

        self.assertTrue(evaluate.parse_args([]).enable_llm_evaluator)
        self.assertFalse(evaluate.parse_args(["--no-llm-evaluator"]).enable_llm_evaluator)
        self.assertTrue(evaluate.parse_args(["--no-llm-evaluator", "--llm-evaluator"]).enable_llm_evaluator)


class RunnerOutputTest(unittest.TestCase):
    def args(self, output_dir: str, *extra: str) -> argparse.Namespace:
        import evaluate

        return evaluate.parse_args(
            ["--dry-run", "--tasks", "descriptive", "causal", "--sample-per-task", "2", "--split", "test", "--output-dir", output_dir, *extra]
        )

    def test_outputs_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = runner_module.run_eval(self.args(tmp))
            out = Path(tmp)
            config = json.loads((out / "run_config.json").read_text())
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(config["split"], "test")
            self.assertEqual(summary["split"], "test")
            for key in ("api_error_n", "tool_round_limit_n", "parse_error_n", "llm_evaluator_error_n", "domain_stats"):
                self.assertIn(key, summary)
            self.assertFalse((out / "predictions.partial.json").exists())
            self.assertFalse((out / "summary.partial.json").exists())
            lines = (out / "predictions.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 4)
            self.assertEqual(result["summary"]["n_questions"], 4)

            # Simulate an interrupted run: keep one finished record plus a torn line.
            (out / "predictions.jsonl").write_text(lines[0] + "\n" + lines[1][:20], encoding="utf-8")
            (out / "summary.json").unlink()
            with self.assertRaises(RuntimeError):
                runner_module.run_eval(self.args(tmp))  # non-empty dir without --resume
            with mock.patch.object(runner_module, "evaluate_question", wraps=runner_module.evaluate_question) as evaluate_question:
                resumed = runner_module.run_eval(self.args(tmp, "--resume"))
            self.assertEqual(evaluate_question.call_count, 3)
            done_first = json.loads(lines[0])["question_id"]
            self.assertNotIn(done_first, [call.kwargs["question"]["question_id"] for call in evaluate_question.call_args_list])
            self.assertEqual(resumed["summary"]["n_questions"], 4)
            self.assertEqual(len((out / "predictions.jsonl").read_text().splitlines()), 4)

            with self.assertRaises(RuntimeError):
                runner_module.run_eval(self.args(tmp, "--resume", "--seed", "8"))  # different sample

    def test_failure_breakdown(self) -> None:
        def record(task: str, score: dict, parse_error: str | None = None) -> dict:
            return {"task": task, "domain": "Biology", "score": score, "model_response": {"parse_error": parse_error}}

        records = [
            record("descriptive", {"parse_success": False, "correct": False, "metrics": {"request_error": "HTTP 500"}}),
            record("descriptive", {"parse_success": False, "correct": False, "metrics": {}}, runner_module.ROUND_LIMIT_PARSE_ERROR),
            record("causal", {"parse_success": False, "correct": False, "metrics": {}}, "bad json"),
            record("causal", {"parse_success": True, "correct": False, "metrics": {}, "llm_evaluator": {"error": "timeout"}}),
            record("causal", {"parse_success": True, "correct": True, "metrics": {}}),
        ]
        summary = runner_module.summarize_results(records, model="m", sample_per_task=1, sample_total=None, seed=7, split="test")
        self.assertEqual(
            [summary[k] for k in ("api_error_n", "tool_round_limit_n", "parse_error_n", "llm_evaluator_error_n")],
            [1, 1, 1, 1],
        )
        self.assertEqual(summary["n_questions_excluding_api_errors"], 4)
        self.assertEqual(summary["accuracy_excluding_api_errors"], 0.25)
        self.assertEqual(summary["domain_stats"]["Biology"]["n"], 5)
        self.assertEqual(summary["task_stats"]["causal"]["parse_error_n"], 1)


class McqOrderAndStemHygieneTest(unittest.TestCase):
    def _check_mcq_randomization(self, q_path: Path, ak_path: Path) -> None:
        if not q_path.exists() or not ak_path.exists():
            self.skipTest(f"{q_path} not present")
        qs = json.loads(q_path.read_text(encoding="utf-8"))["questions"]
        ak = json.loads(ak_path.read_text(encoding="utf-8"))["answers"]
        labels = ["A", "B", "C", "D"]
        seq = [ak[q["question_id"]]["mcq_metadata"]["correct_label"] for q in qs]
        counts = collections.Counter(seq)
        self.assertEqual(set(counts.keys()), set(labels))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1, counts)
        cyc_rate = sum(seq[i] == labels[i % 4] for i in range(len(seq))) / len(seq)
        self.assertLess(cyc_rate, 0.35, f"Cyclic A/B/C/D order detected: {cyc_rate:.3f}")
        suf_rate = sum(
            seq[i] == labels[(int(qs[i]["question_id"].split("__")[-1]) - 1) % 4]
            for i in range(len(seq))
        ) / len(seq)
        self.assertLess(suf_rate, 0.35, f"question_id suffix predicts correct_label: {suf_rate:.3f}")
        bigrams = collections.Counter(seq[i] + seq[i + 1] for i in range(len(seq) - 1))
        self.assertEqual(len(bigrams), 16, f"Missing label transitions: {bigrams}")
        self.assertLess(max(bigrams.values()) / (len(seq) - 1), 0.15, bigrams)

    def test_sda_synth_mcq_not_cyclic_and_no_dead_refs(self) -> None:
        q_dir = ROOT / "sda_synth" / "questions"
        self._check_mcq_randomization(q_dir / "questions_mcq.json", q_dir / "answer_key_mcq.json")
        qs = json.loads((q_dir / "questions.json").read_text(encoding="utf-8"))["questions"]
        for q in qs:
            low = q["question"].lower()
            self.assertNotIn("manifest", low, q["question_id"])
            self.assertNotIn("catalog", low, q["question_id"])

    def test_sda_real_mcq_not_cyclic_and_no_dead_refs(self) -> None:
        q_dir = ROOT / "sda_real" / "questions"
        self._check_mcq_randomization(q_dir / "questions_mcq.json", q_dir / "answer_key_mcq.json")
        qs = json.loads((q_dir / "questions.json").read_text(encoding="utf-8"))["questions"]
        for q in qs:
            low = q["question"].lower()
            self.assertNotIn("manifest", low, q["question_id"])
            self.assertNotIn("catalog", low, q["question_id"])

    def test_autonomous_ode_rejects_time_variable(self) -> None:
        if not SYNTH_DATA.exists():
            self.skipTest("SDA-Synth data not present")
        question = next(q for q in load_synth(["mechanistic"]) if q["question_id"] == "phys_010__mechanistic__006")
        gold = question["gold"]["formatted_gold"]
        ok = score_prediction(question, ModelResponse("", {"answer": {"expression": gold}}), suite=None, data_root=SYNTH_DATA)
        self.assertTrue(ok["correct"], ok)
        bad = score_prediction(question, ModelResponse("", {"answer": {"expression": f"{gold} + 0.00001*t"}}), suite=None, data_root=SYNTH_DATA)
        self.assertFalse(bad["correct"], bad)




if __name__ == "__main__":
    unittest.main()

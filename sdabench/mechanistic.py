"""Symbolic-expression equivalence on the holdout grid.

The answer key carries each symbolic item's evaluation metadata (``gold.eval_meta``):
``test_view_path`` (the holdout CSV), ``variables`` (the inputs a candidate law may use)
and, where the holdout has one, ``target_var``.

``sympy.parse_expr`` evaluates its input with ``eval``, so every expression is first
tokenized against a closed whitelist (numbers, arithmetic operators, parentheses, and the
known variable / function names); anything else is rejected before SymPy sees it.
"""
from __future__ import annotations

import keyword
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.special
import sympy

from .io import remap_data_reference, resolve_reference_path


# Acceptance threshold on the normalized MSE (NMSE) over the holdout grid.
DEFAULT_NMSE_RTOL = 1e-6

# Closed whitelist of callables a candidate expression may use (SymPy + numpy aliases).
_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    "sqrt": sympy.sqrt,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "tanh": sympy.tanh,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "arcsin": sympy.asin,
    "arccos": sympy.acos,
    "arctan": sympy.atan,
    "erfc": sympy.erfc,
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "pi": sympy.pi,
    "E": sympy.E,
}

# Only the constructors the SymPy tokenizer itself emits; no ``from sympy import *``.
_PARSE_GLOBALS: dict[str, Any] = {
    "Symbol": sympy.Symbol,
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
}


def _grid_symbols(frame: pd.DataFrame, allowed: set[str] | None = None) -> dict[str, sympy.Symbol]:
    return {
        str(column): sympy.Symbol(str(column))
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column]) and (allowed is None or str(column) in allowed)
    }


# Numbers (``1``, ``1.5``, ``.5``, ``1.``, ``1e-3``), identifiers, and arithmetic tokens.
# A ``.`` is only legal inside a number, so attribute access (``x.real``) cannot tokenize.
_EXPRESSION_TOKEN_RE = re.compile(
    r"\s+"
    r"|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>\*\*|[-+*/(),])"
)
MAX_EXPRESSION_CHARS = 2000


def validate_expression_tokens(expression: str, allowed_names: set[str] | dict[str, Any]) -> None:
    """Reject anything outside the arithmetic whitelist before it reaches ``sympy.parse_expr``.

    Raises ``ValueError`` for dunder names, ``lambda`` and other keywords, quotes,
    brackets/braces, semicolons, attribute access, and identifiers not in ``allowed_names``.
    """
    text = str(expression)
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"expression is longer than {MAX_EXPRESSION_CHARS} characters")
    position = 0
    while position < len(text):
        match = _EXPRESSION_TOKEN_RE.match(text, position)
        if match is None:
            raise ValueError(f"disallowed character {text[position]!r} at position {position} in expression")
        name = match.group("name")
        if name is not None and ("__" in name or keyword.iskeyword(name) or name not in allowed_names):
            raise ValueError(f"disallowed identifier {name!r} in expression")
        position = match.end()


def _parse_expression(expression: str, local_dict: dict[str, Any]) -> sympy.Expr:
    text = str(expression).replace("^", "**")
    validate_expression_tokens(text, local_dict)
    return sympy.parse_expr(
        text,
        local_dict=local_dict,
        global_dict=dict(_PARSE_GLOBALS),
    )


def allowed_input_variables(eval_meta: dict[str, Any], reference_expression: str | None = None) -> set[str] | None:
    """Variables a candidate law may use on the holdout grid.

    The holdout table can also hold the target column; letting a candidate refer to it
    would make the bare target name "equivalent" to the gold law. We therefore admit only
    the declared inputs (``eval_meta["variables"]``). Items that declare none (SDA-Real)
    fall back to the variables of the reference law. The target variable is never admitted.
    """
    declared = {str(item) for item in (eval_meta.get("variables") or [])}
    if not declared and reference_expression:
        declared = {
            name
            for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(reference_expression))
            if name not in _ALLOWED_FUNCTIONS and name not in _PARSE_GLOBALS
        }
    if not declared:
        return None
    target = eval_meta.get("target_var")
    if target:
        declared.discard(str(target))
    return declared


def _evaluate_expression(frame: pd.DataFrame, expression: str, allowed: set[str] | None = None) -> np.ndarray:
    symbols = _grid_symbols(frame, allowed)
    local_dict: dict[str, Any] = {**symbols, **_ALLOWED_FUNCTIONS}
    expr = _parse_expression(expression, local_dict)
    unknown = {str(symbol) for symbol in expr.free_symbols} - set(symbols)
    if unknown:
        raise ValueError(f"expression references unknown variables: {sorted(unknown)}")
    names = list(symbols)
    # numpy has no erfc; map it to scipy.special so it vectorises over the grid.
    func = sympy.lambdify([symbols[name] for name in names], expr, modules=[{"erfc": scipy.special.erfc}, "numpy"])
    grid = [frame[name].to_numpy(dtype=float) for name in names]
    with np.errstate(all="ignore"):
        values = np.asarray(func(*grid), dtype=float)
    if values.ndim == 0:  # constant expression
        values = np.full(len(frame), float(values))
    return values


def normalized_mse(candidate: np.ndarray, oracle: np.ndarray) -> float:
    """Scale-free discrepancy ``mean((yp - yg)**2) / var(yg)``.

    Shape mismatches and non-finite candidates return ``inf`` so they are rejected.
    When the reference is constant on the grid its variance is zero and the ratio is
    undefined, so the denominator falls back to the reference's mean square and then
    to a plain absolute MSE; that keeps a matching candidate from being rejected on a
    degenerate item.
    """
    if candidate.shape != oracle.shape:
        return float("inf")
    if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(oracle)):
        return float("inf")
    denominator = float(np.var(oracle))
    if not np.isfinite(denominator) or denominator <= 0.0:
        denominator = float(np.mean(np.square(oracle)))
    if not np.isfinite(denominator) or denominator <= 0.0:
        denominator = 1.0
    return float(np.mean(np.square(candidate - oracle)) / denominator)


def numeric_equivalence_on_test(
    eval_meta: dict[str, Any],
    candidate_expression: str,
    *,
    reference_expression: str,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Score ``candidate_expression`` against the reference law on the holdout split.

    ``data_root`` resolves logical ``sda_synth/data/...`` / ``sda_real/data/...`` paths
    (e.g. a dataset downloaded to a custom ``--data-root``).
    """
    test_ref = eval_meta["test_view_path"]
    test_path = (remap_data_reference(test_ref, data_root) if data_root is not None else None) or resolve_reference_path(test_ref)
    if not Path(test_path).exists():
        raise FileNotFoundError(f"Mechanistic test table not found: {test_path}.")
    test_df = pd.read_csv(test_path)
    allowed = allowed_input_variables(eval_meta, reference_expression)
    oracle = _evaluate_expression(test_df, str(reference_expression), allowed)
    candidate = _evaluate_expression(test_df, str(candidate_expression), allowed)
    nmse = normalized_mse(candidate, oracle)
    rtol = float(eval_meta.get("nmse_rtol") or DEFAULT_NMSE_RTOL)
    return {
        "numeric_equivalence": bool(nmse < rtol),
        "nmse": nmse,
        "nmse_rtol": rtol,
        "candidate_valid": True,
        "formatted_gold": str(reference_expression),
    }

"""Sandboxed Python tool executed on behalf of the model."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re
import subprocess
import sys
import tempfile

from .io import DATA_PATH_PREFIXES, PROJECT_ROOT, json_safe, remap_data_reference
from .prompts import CAUSAL_SCM_NAME, causal_spec_kind, public_tool_context


# Prefix of the line on which the wrapper reports RESULT, so prints in the model's own
# code (including JSON) cannot be mistaken for the result.
RESULT_MARKER = "__SDABENCH_TOOL_RESULT__"


# Mechanistic holdout splits (``mechanistic/mXX_test.csv``) are read only by the scorer
# (sdabench/mechanistic.py, host process); the model's Python tool never reads a ``*_test.csv``.
HOLDOUT_FILENAME_PATTERN = r"_test\.csv$"
HOLDOUT_ERROR = "Holdout test split is not accessible to the model."
CAUSAL_SCM_BLOCKED_ERROR = (
    "causal_scm.json is not accessible for structural causal questions; "
    "use CAUSAL_SPEC_PATH (causal_dag.json)."
)
PREDICTIVE_RAW_TABLE_ERROR = (
    "Raw source tables and other forecasting views are not accessible for predictive questions; "
    "use INPUT_VIEW_PATH."
)
# Upper bound on the serialized RESULT shown back to the model (see runner.format_tool_observation).
MAX_RESULT_ITEMS = 200


def _host_data_path(path: str | Path, data_root: Path, *, base_dir: Path | None = None) -> Path:
    remapped = remap_data_reference(path, data_root)
    if remapped is not None:
        return remapped
    candidate = Path(str(path))
    if candidate.is_absolute():
        return candidate.resolve()
    if base_dir is not None:
        return (base_dir / candidate).resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _question_field(question: dict[str, Any], key: str) -> Any:
    return question.get(key) or (question.get("public_question") or {}).get(key)


def tool_read_restrictions(question: dict[str, Any], data_root: Path) -> dict[str, list[str]]:
    """Per-question read policy for the model's Python tool (lower-cased absolute paths / file names).

    - ``holdout_paths``: the mechanistic test split named by the answer key (``gold.eval_meta``).
    - ``blocked_names``: file names that are off-limits (the SCM for structural causal items).
    - ``blocked_dirs`` / ``allowed_files``: SDA-Real predictive items cannot read their dataset's raw
      ``tables/`` or sibling forecasting views (which contain the masked future values); their own
      input view stays readable.
    """
    task = str(_question_field(question, "task") or "")
    input_ref = _question_field(question, "input_view_path")
    input_path = _host_data_path(input_ref, data_root) if input_ref else None
    holdout_paths: list[str] = []
    blocked_names: list[str] = []
    blocked_dirs: list[str] = []
    allowed_files: list[str] = []
    test_ref = ((question.get("gold") or {}).get("eval_meta") or {}).get("test_view_path")
    if task == "mechanistic" and test_ref:
        test_path = _host_data_path(test_ref, data_root)
        # SDA-Real symbolic items score on the input table itself (no separate holdout file),
        # so never block the question's own input view.
        if test_path != input_path:
            holdout_paths.append(str(test_path).lower())
    if causal_spec_kind(question) == "dag":
        # Structural causal questions get the bare DAG only; the SCM carries role labels
        # (graph_roles) and equations that would short-circuit the backdoor reasoning.
        blocked_names.append(CAUSAL_SCM_NAME)
    if task == "predictive" and input_path is not None and input_path.parent.name == "predictive" and input_path.parent.parent.name == "task_views":
        dataset_dir = input_path.parent.parent.parent
        blocked_dirs.extend([str(dataset_dir / "tables").lower(), str(input_path.parent).lower()])
        allowed_files.append(str(input_path).lower())
    return {
        "holdout_paths": holdout_paths,
        "blocked_names": blocked_names,
        "blocked_dirs": blocked_dirs,
        "allowed_files": allowed_files,
    }


# The tool wrapper. Everything that could bypass the read guards (the original `open`,
# `os.open`, ...) lives only inside `_sdabench_install_guards`; the model's code runs via
# `exec` in a fresh namespace that holds the public helpers only.
_WRAPPER_TEMPLATE = r"""
import builtins
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from scipy import stats
except Exception:
    stats = None
try:
    import statsmodels.api as sm
except Exception:
    sm = None


def _sdabench_install_guards(config):
    import _io as raw_io
    import io as py_io
    import os
    import re
    import site
    import subprocess
    import sysconfig

    project_root = Path(config["project_root"])
    data_root = Path(config["data_root"])
    holdout_name_re = re.compile(config["holdout_pattern"], re.IGNORECASE)
    blocked_holdout_paths = frozenset(config["holdout_paths"])
    blocked_names = frozenset(config["blocked_names"])
    blocked_dirs = tuple(config["blocked_dirs"])
    allowed_files = frozenset(config["allowed_files"])
    answer_key_re = re.compile(r"^answer_key.*\.json$", re.IGNORECASE)

    def is_within(path, root):
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    # Interpreter / installed-package locations stay readable so imports work (including
    # user site-packages, e.g. `import sympy`). Any location that contains the project or the
    # data root (e.g. a home directory on sys.path) or the working directory is excluded.
    candidate_roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    candidate_roots.update(sysconfig.get_paths().values())
    try:
        candidate_roots.update(site.getsitepackages())
    except Exception:
        pass
    try:
        candidate_roots.add(site.getusersitepackages())
    except Exception:
        pass
    candidate_roots.update(entry for entry in sys.path if entry)
    protected = (project_root.resolve(), data_root.resolve(), Path.cwd().resolve())
    runtime_roots = []
    for entry in candidate_roots:
        if not entry:
            continue
        root = Path(entry).resolve()
        if any(is_within(guarded, root) for guarded in protected):
            continue
        runtime_roots.append(root)
    runtime_roots = tuple(runtime_roots)

    def check_not_blocked(candidate):
        # Case-insensitive: the default macOS filesystem is case-insensitive.
        text = str(candidate).lower()
        name = os.path.basename(text)
        if holdout_name_re.search(name) or text in blocked_holdout_paths:
            raise PermissionError(config["holdout_error"])
        if name in blocked_names:
            raise PermissionError(config["causal_scm_error"])
        if answer_key_re.search(name):
            raise PermissionError("Answer keys are not accessible to the model.")
        if text not in allowed_files and any(text == d or text.startswith(d + os.sep) for d in blocked_dirs):
            raise PermissionError(config["predictive_error"])
        return candidate

    def to_host_path(path):
        text = os.fsdecode(os.fspath(path)) if isinstance(path, (bytes, os.PathLike)) else str(path)
        text_slash = text.replace("\\", "/")
        for prefix in config["data_prefixes"]:
            if text_slash == prefix or text_slash.startswith(prefix + "/"):
                return (data_root / text_slash[len(prefix):].lstrip("/")).resolve()
        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = project_root / candidate
        return candidate.resolve()

    def resolve_path(path):
        candidate = to_host_path(path)
        if not is_within(candidate, data_root):
            raise PermissionError(f"Python tool can only read files under DATA_ROOT: {candidate}")
        return check_not_blocked(candidate)

    original_open = builtins.open
    original_fileio = py_io.FileIO
    original_os_open = os.open
    original_path_open = Path.open
    original_path_read_text = Path.read_text
    original_path_read_bytes = Path.read_bytes
    original_path_write_text = Path.write_text
    original_path_write_bytes = Path.write_bytes
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def guard_file_path(path, mode="r"):
        if any(token in str(mode) for token in ("w", "a", "x", "+")):
            raise PermissionError("Python tool file access is read-only.")
        if not isinstance(path, (str, bytes, os.PathLike)):
            return path  # file descriptors
        candidate = to_host_path(path)
        check_not_blocked(candidate)
        if is_within(candidate, data_root):
            return candidate
        if any(is_within(candidate, root) for root in runtime_roots):
            return candidate
        raise PermissionError(f"Python tool can only read benchmark files under DATA_ROOT: {candidate}")

    def guarded_open(file, mode="r", *args, **kwargs):
        return original_open(guard_file_path(file, mode), mode, *args, **kwargs)

    def guarded_fileio(file, mode="r", *args, **kwargs):
        return original_fileio(guard_file_path(file, mode), mode, *args, **kwargs)

    def guarded_open_code(path):
        return original_open(guard_file_path(path, "rb"), "rb")

    def guarded_os_open(file, flags, mode=0o777, *, dir_fd=None):
        if flags & write_flags:
            raise PermissionError("Python tool file access is read-only.")
        return original_os_open(guard_file_path(file), flags, mode, dir_fd=dir_fd)

    def guarded_path_open(self, mode="r", *args, **kwargs):
        return original_path_open(guard_file_path(self, mode), mode, *args, **kwargs)

    def guarded_path_read_text(self, *args, **kwargs):
        return original_path_read_text(guard_file_path(self, "r"), *args, **kwargs)

    def guarded_path_read_bytes(self):
        return original_path_read_bytes(guard_file_path(self, "rb"))

    def guarded_path_write_text(self, data, *args, **kwargs):
        return original_path_write_text(guard_file_path(self, "w"), data, *args, **kwargs)

    def guarded_path_write_bytes(self, data):
        return original_path_write_bytes(guard_file_path(self, "wb"), data)

    def blocked_process(*args, **kwargs):
        raise PermissionError("Python tool subprocess and shell access are disabled.")

    def blocked_fs_mutation(*args, **kwargs):
        # Links/renames would let code re-expose a blocked file under an allowed name.
        raise PermissionError("Python tool file access is read-only.")

    builtins.open = guarded_open
    py_io.open = guarded_open
    raw_io.open = guarded_open
    py_io.FileIO = guarded_fileio
    raw_io.FileIO = guarded_fileio
    if getattr(py_io, "open_code", None) is not None:
        py_io.open_code = guarded_open_code
    if getattr(raw_io, "open_code", None) is not None:
        raw_io.open_code = guarded_open_code
    os.open = guarded_os_open
    Path.open = guarded_path_open
    Path.read_text = guarded_path_read_text
    Path.read_bytes = guarded_path_read_bytes
    Path.write_text = guarded_path_write_text
    Path.write_bytes = guarded_path_write_bytes
    for name in ("link", "symlink", "rename", "replace", "remove", "unlink", "rmdir"):
        if hasattr(os, name):
            setattr(os, name, blocked_fs_mutation)
    os.system = blocked_process
    os.popen = blocked_process
    for name in ("Popen", "run", "call", "check_call", "check_output"):
        setattr(subprocess, name, blocked_process)

    def read_csv(path, **kwargs):
        return pd.read_csv(resolve_path(path), **kwargs)

    def read_json(path):
        return json.loads(resolve_path(path).read_text(encoding="utf-8"))

    def read_text(path):
        return resolve_path(path).read_text(encoding="utf-8")

    return read_csv, read_json, read_text


def _sdabench_json_safe(value, max_items):
    if isinstance(value, dict):
        return {str(key): _sdabench_json_safe(item, max_items) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if isinstance(value, (set, frozenset)):
            try:
                items = sorted(items)
            except TypeError:
                pass
        return [_sdabench_json_safe(item, max_items) for item in items]
    if isinstance(value, pd.DataFrame):
        records = value.head(max_items).to_dict(orient="records")
        safe = _sdabench_json_safe(records, max_items)
        if len(value) > max_items:
            return {"truncated_dataframe": True, "n_rows": int(len(value)), "head": safe}
        return safe
    if isinstance(value, pd.Series):
        mapping = value.head(max_items).to_dict()
        safe = _sdabench_json_safe(mapping, max_items)
        if len(value) > max_items:
            return {"truncated_series": True, "n_rows": int(len(value)), "head": safe}
        return safe
    if isinstance(value, pd.Index):
        return _sdabench_json_safe(value.tolist(), max_items)
    if isinstance(value, np.ndarray):
        return _sdabench_json_safe(value.tolist(), max_items)
    if isinstance(value, np.generic):
        return _sdabench_json_safe(value.item(), max_items)
    if isinstance(value, complex):
        return str(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


_SDABENCH_CONFIG = json.loads(__CONFIG_JSON__)
_sdabench_read_csv, _sdabench_read_json, _sdabench_read_text = _sdabench_install_guards(_SDABENCH_CONFIG)
_sdabench_question = _SDABENCH_CONFIG["question"]
_sdabench_user_globals = {
    "__name__": "__main__",
    "__builtins__": builtins,
    "QUESTION": _sdabench_question,
    "QUESTION_TEXT": _sdabench_question.get("question"),
    "INPUT_VIEW_PATH": _sdabench_question.get("input_view_path"),
    "CAUSAL_SPEC_PATH": _sdabench_question.get("causal_spec_path"),
    "ANALYSIS_ID": _sdabench_question.get("analysis_id"),
    "read_csv": _sdabench_read_csv,
    "read_json": _sdabench_read_json,
    "read_text": _sdabench_read_text,
    "np": np,
    "pd": pd,
    "stats": stats,
    "sm": sm,
    "Path": Path,
    "json": json,
    "RESULT": None,
}
del _SDABENCH_CONFIG
exec(compile(__USER_CODE__, "<tool>", "exec"), _sdabench_user_globals)

print()  # start the marker on its own line even if user code printed with end=""
print(__RESULT_MARKER__ + json.dumps({"result": _sdabench_json_safe(_sdabench_user_globals.get("RESULT"), __MAX_RESULT_ITEMS__)}, ensure_ascii=False, allow_nan=False))
"""


_PLACEHOLDER_RE = re.compile(r"__(CONFIG_JSON|RESULT_MARKER|MAX_RESULT_ITEMS|USER_CODE)__")


def build_tool_wrapper(question: dict[str, Any], *, code: str, data_root: Path) -> str:
    """Source of the subprocess that runs the model's ``code`` under the read guards."""
    restrictions = tool_read_restrictions(question, data_root)
    config = {
        "project_root": str(PROJECT_ROOT.resolve()),
        "data_root": str(Path(data_root).resolve()),
        "data_prefixes": list(DATA_PATH_PREFIXES),
        "holdout_pattern": HOLDOUT_FILENAME_PATTERN,
        "holdout_error": HOLDOUT_ERROR,
        "causal_scm_error": CAUSAL_SCM_BLOCKED_ERROR,
        "predictive_error": PREDICTIVE_RAW_TABLE_ERROR,
        "question": json_safe(public_tool_context(question)),
        **restrictions,
    }
    substitutions = {
        "CONFIG_JSON": repr(json.dumps(config, ensure_ascii=False)),
        "RESULT_MARKER": repr(RESULT_MARKER),
        "MAX_RESULT_ITEMS": str(MAX_RESULT_ITEMS),
        "USER_CODE": repr(code),
    }
    # One pass, so placeholder-like text inside the question or the code is never re-substituted.
    return _PLACEHOLDER_RE.sub(lambda match: substitutions[match.group(1)], _WRAPPER_TEMPLATE)


def run_python_tool(question: dict[str, Any], *, code: str, timeout_seconds: float, data_root: Path) -> dict[str, Any]:
    wrapper = build_tool_wrapper(question, code=code, data_root=data_root)
    with tempfile.TemporaryDirectory(prefix="aaai_eval_tool_") as tmp_dir:
        try:
            completed = subprocess.run(
                [sys.executable, "-c", wrapper],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            # Report the timeout to the model instead of failing the whole instance.
            return {
                "ok": False,
                "error": "timeout",
                "timeout_seconds": float(timeout_seconds),
                "stdout": _as_text(exc.stdout)[-4000:],
                "stderr": f"Python tool call exceeded the {timeout_seconds:g} s limit and was stopped.",
            }
    user_stdout, payload_line = _split_result_line(completed.stdout)
    stderr = completed.stderr.strip()
    if completed.returncode != 0:
        return {"ok": False, "returncode": completed.returncode, "stdout": user_stdout[-4000:], "stderr": stderr[-4000:]}
    if payload_line is None:
        return {"ok": False, "returncode": 0, "stdout": user_stdout[-4000:], "stderr": "RESULT was not reported by the tool wrapper."}
    try:
        parsed = json.loads(payload_line)
        return {"ok": True, "result": parsed.get("result"), "stdout": user_stdout[-4000:]}
    except Exception as exc:
        return {"ok": False, "returncode": 0, "stdout": user_stdout[-4000:], "stderr": repr(exc)}


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _split_result_line(stdout: str) -> tuple[str, str | None]:
    """Separate the model's own prints from the wrapper's RESULT line (the last marked line)."""
    lines = _as_text(stdout).splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith(RESULT_MARKER):
            user_lines = lines[:index] + lines[index + 1 :]
            return "\n".join(user_lines).strip(), lines[index][len(RESULT_MARKER) :]
    return "\n".join(lines).strip(), None

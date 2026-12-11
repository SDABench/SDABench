"""Low-level IO: JSON load/save, question/answer-key parsing, and reference-path resolution."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover - import-time convenience
    np = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "sda_synth" / "questions" / "questions.json"
DEFAULT_ANSWER_KEY = PROJECT_ROOT / "sda_synth" / "questions" / "answer_key.json"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "sda_synth" / "data"
SDA_REAL_DATA_ROOT = PROJECT_ROOT / "sda_real" / "data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# Logical prefixes used by question files for benchmark data. Both are resolved against
# the active data root, so `--data-root` can point at a separately downloaded copy.
DATA_PATH_PREFIXES = ("sda_synth/data", "sda_real/data")

# Public question fields; everything else in a question record is ignored.
PUBLIC_QUESTION_FIELDS = (
    "question_id",
    "domain",
    "task",
    "split",
    "question",
    "choices",
    "input_view_path",
    "causal_spec_path",
    "analysis_id",
    "answer_schema",
)

JSON_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\n?(.*?)```", flags=re.DOTALL)
# Keys of the model-facing JSON protocol; a dict carrying one is preferred over other dicts.
PROTOCOL_KEYS = ("answer", "tool_request")


@dataclass
class ModelResponse:
    raw_text: str
    parsed_payload: dict[str, Any] | None
    parse_error: str | None = None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {key: json_safe(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [json_safe(value) for value in obj]
    if isinstance(obj, tuple):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if np is not None:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
    return obj


def dataset_name(question: dict[str, Any]) -> str:
    """The dataset id, i.e. the ``question_id`` prefix (``bio_001__causal__001`` -> ``bio_001``)."""
    return str(question.get("question_id") or "").split("__", 1)[0]


def remap_data_reference(path: str | Path, data_root: Path) -> Path | None:
    """Map a logical benchmark-data path (``sda_synth/data/...``, ``sda_real/data/...``) onto ``data_root``.

    Returns ``None`` when ``path`` does not use one of the logical prefixes.
    """
    text = str(path).replace("\\", "/")
    for prefix in DATA_PATH_PREFIXES:
        if text == prefix or text == prefix + "/":
            return Path(data_root).resolve()
        if text.startswith(prefix + "/"):
            return (Path(data_root) / text[len(prefix) + 1 :]).resolve()
    return None


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def extract_questions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(payload.get("questions"), list):
        return payload["questions"]
    raise ValueError("Unsupported questions payload: expected a `questions` list")


def load_answer_key(payload_or_path: dict[str, Any] | str | Path) -> dict[str, dict[str, Any]]:
    payload = load_json(payload_or_path) if not isinstance(payload_or_path, dict) else payload_or_path
    answers = payload.get("answers")
    if isinstance(answers, dict):
        return {str(key): value for key, value in answers.items()}
    if isinstance(answers, list):
        return {str(item["question_id"]): item for item in answers}
    if isinstance(payload, dict) and "question_id" in payload:
        return {str(payload["question_id"]): payload}
    raise ValueError("Unsupported answer key payload: expected `answers` dict/list")


def merge_question_with_answer(public_question: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(answer)
    merged["public_question"] = deepcopy(public_question)
    # Keep the public wording and public paths authoritative for prompts.
    for key in PUBLIC_QUESTION_FIELDS:
        if key in public_question and key != "choices":
            merged[key] = deepcopy(public_question[key])
    return merged


def resolve_reference_path(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if base_dir is not None:
        anchored = (base_dir / candidate).resolve()
        if anchored.exists():
            return anchored
    project_relative = (project_root / candidate).resolve()
    if project_relative.exists():
        return project_relative
    return (base_dir / candidate).resolve() if base_dir is not None else project_relative


def safe_relative(path: Path, *, project_root: Path = PROJECT_ROOT) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(project_root.resolve()))
    except ValueError:
        return str(resolved)


def iter_json_dicts(text: str) -> list[dict[str, Any]]:
    """Every top-level JSON object embedded in ``text``, in textual order.

    Each ``{`` is tried with ``json.JSONDecoder.raw_decode``; prose braces such as
    ``{A, B}`` or LaTeX ``$x_{1}$`` fail fast and are skipped. After a successful decode
    the scan resumes past the object, so nested dicts are not reported separately.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    index = text.find("{")
    while index >= 0:
        try:
            payload, end = decoder.raw_decode(text, index)
        except ValueError:
            index = text.find("{", index + 1)
            continue
        if isinstance(payload, dict):
            found.append(payload)
        index = text.find("{", end)
    return found


def _last_protocol_dict(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    for payload in reversed(candidates):
        if any(key in payload for key in PROTOCOL_KEYS):
            return payload
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover the model's JSON object from a free-form response.

    Order: the whole response; the last protocol dict (``answer`` / ``tool_request``)
    inside any fenced block; the last protocol dict anywhere; finally the last JSON dict.
    """
    stripped = str(text or "").strip()
    if not stripped:
        raise ValueError("empty response")
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    fenced = [payload for block in JSON_FENCE_RE.findall(stripped) for payload in iter_json_dicts(block)]
    everywhere = iter_json_dicts(stripped)
    chosen = _last_protocol_dict(fenced) or _last_protocol_dict(everywhere) or (everywhere[-1] if everywhere else None)
    if chosen is None:
        raise ValueError("response did not contain a JSON object")
    return chosen


def parse_model_response(raw_text: str) -> ModelResponse:
    try:
        payload = extract_json_object(raw_text)
        return ModelResponse(raw_text=raw_text, parsed_payload=payload, parse_error=None)
    except Exception as exc:
        return ModelResponse(raw_text=raw_text, parsed_payload=None, parse_error=repr(exc))


"""OpenAI-compatible chat-completions client and generation / reasoning configuration."""

from __future__ import annotations

from copy import deepcopy
from typing import Any
from urllib import error, parse, request
import argparse
import json
import re
import time


DEFAULT_API_BASE_URL = "https://api.openai.com/v1/chat/completions"


DEFAULT_MODEL = "gpt-4o"


DEFAULT_LLM_EVALUATOR_MODEL = "gpt-4o"


# Deterministic client errors: retrying the identical request cannot succeed.
NON_RETRYABLE_HTTP_STATUS = frozenset({400, 401, 403, 404})
MAX_ERROR_BODY_CHARS = 2000
# Official OpenAI reasoning models (GPT-5 family, o-series) take `max_completion_tokens`,
# a top-level `reasoning_effort`, and only the default temperature.
OPENAI_REASONING_MODEL_RE = re.compile(r"^(?:gpt-5|o[1-9])(?:\b|[-_.])", re.IGNORECASE)


class ChatAPIError(RuntimeError):
    """A chat-completions request failed (network, HTTP status, or malformed response)."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    if content is None:
        return ""
    return str(content)


def build_reasoning_config(args: argparse.Namespace) -> dict[str, Any] | None:
    if (
        not args.reasoning_enabled
        and args.reasoning_effort is None
        and args.reasoning_max_tokens is None
        and not args.reasoning_exclude
    ):
        return None
    reasoning_effort = args.reasoning_effort
    if reasoning_effort is None and args.reasoning_max_tokens is None:
        reasoning_effort = "medium"
    if args.reasoning_effort and args.reasoning_max_tokens is not None:
        raise RuntimeError("Use either --reasoning-effort or --reasoning-max-tokens, not both.")
    if args.reasoning_max_tokens is not None and int(args.reasoning_max_tokens) <= 0:
        raise RuntimeError("--reasoning-max-tokens must be a positive integer.")
    config: dict[str, Any] = {"enabled": True}
    if reasoning_effort:
        config["effort"] = str(reasoning_effort)
    if args.reasoning_max_tokens is not None:
        config["max_tokens"] = int(args.reasoning_max_tokens)
    if args.reasoning_exclude:
        config["exclude"] = True
    return config


def validate_generation_config(args: argparse.Namespace) -> None:
    if int(args.max_tokens) <= 0:
        raise RuntimeError("--max-tokens must be a positive integer.")
    if args.sample_total is not None and int(args.sample_total) <= 0:
        raise RuntimeError("--sample-total must be a positive integer.")


def is_openai_endpoint(base_url: str) -> bool:
    return (parse.urlparse(str(base_url)).hostname or "").lower() == "api.openai.com"


def is_openai_reasoning_model(model: str) -> bool:
    return bool(OPENAI_REASONING_MODEL_RE.match(str(model).split("/")[-1]))


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_config: dict[str, Any] | None = None,
    base_url: str = DEFAULT_API_BASE_URL,
) -> dict[str, Any]:
    """Request body for an OpenAI-compatible chat-completions endpoint.

    The official OpenAI API gets its native parameters (``max_completion_tokens`` and
    ``reasoning_effort`` for GPT-5 / o-series models, which also only accept the default
    temperature). Every other endpoint gets ``max_tokens``, ``temperature``, and the
    OpenRouter-style nested ``reasoning`` object.
    """
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if is_openai_endpoint(base_url):
        if is_openai_reasoning_model(model):
            payload["max_completion_tokens"] = int(max_tokens)
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = int(max_tokens)
        effort = (reasoning_config or {}).get("effort")
        if effort:
            payload["reasoning_effort"] = str(effort)
        return payload
    payload["temperature"] = temperature
    payload["max_tokens"] = int(max_tokens)
    if reasoning_config:
        payload["reasoning"] = deepcopy(reasoning_config)
    return payload


def _http_error_message(exc: error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    message = f"HTTP {exc.code} {exc.reason}"
    if body:
        message += f": {body[:MAX_ERROR_BODY_CHARS]}"
    return message


def call_chat_api(
    *,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    retries: int,
    reasoning_config: dict[str, Any] | None = None,
    base_url: str = DEFAULT_API_BASE_URL,
) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = build_chat_payload(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_config=reasoning_config,
        base_url=base_url,
    )
    body = json.dumps(payload).encode("utf-8")
    attempts = max(1, int(retries))
    last_message = "no attempt made"
    last_status: int | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = request.Request(base_url, data=body, headers=headers, method="POST")
            with request.urlopen(req, timeout=timeout_seconds) as response:
                parsed = json.loads(response.read().decode("utf-8"))
            choice = parsed["choices"][0]["message"]["content"]
            return normalize_content(choice).strip()
        except error.HTTPError as exc:
            last_message, last_status = _http_error_message(exc), exc.code
            if exc.code in NON_RETRYABLE_HTTP_STATUS:
                raise ChatAPIError(
                    f"Chat API request failed with a non-retryable client error: {last_message}", status=exc.code
                ) from exc
        except Exception as exc:  # pragma: no cover - live API only
            last_message, last_status = repr(exc), None
        if attempt < attempts:
            time.sleep(min(2.0 * attempt, 8.0))
    raise ChatAPIError(f"Chat API request failed after {attempts} attempt(s): {last_message}", status=last_status)

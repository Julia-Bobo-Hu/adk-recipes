"""Single-call Vertex AI transient retry controller, lazy ADK Gemini wrapper, and JSON stderr logger.

This module intentionally avoids importing ``google.adk`` at module import time so that
lightweight servers (for example ``scripts/server.py``) can call ``log_event`` without
loading the ADK runtime. ``make_retrying_gemini`` imports ``google.adk.models.google_llm``
lazily on first call.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import http.client
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

T = TypeVar("T")

LOG_LEVEL_ENV = "FSI_LOG_LEVEL"
LOGGER_NAME = "fsi.runtime"

DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_MAX_TIMEOUT_ATTEMPTS = 2
DEFAULT_BASE_SLEEP_S = 1.0
DEFAULT_CAP_SLEEP_S = 4.0
DEFAULT_MAX_TOTAL_SLEEP_S = 7.0
# 120 s per attempt matches thinking-model tail latency on 20-company synthesis turns so
# Vertex AI does not abort valid 85-110 s turns with 504 DEADLINE_EXCEEDED; outer 180 s case
# timeouts bound overall wall-clock duration.
DEFAULT_ATTEMPT_TIMEOUT_S = 120.0

_MAX_CAUSE_DEPTH = 8
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_PERMANENT_STATUS_RE = re.compile(r"\b(400|401|403|404)\b")
_TRANSIENT_STATUS_RE = re.compile(r"\b(429|500|502|503|504)\b")
_PERMANENT_MESSAGE_TOKENS = (
    "permission denied",
    "invalid_argument",
    "unauthenticated",
)
_TRANSIENT_CASE_SENSITIVE_TOKENS = (
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "UNAVAILABLE",
    "Server disconnected",
)

_FATAL_OR_NON_TRANSIENT_TYPES: tuple[type[BaseException], ...] = (
    asyncio.CancelledError,
    KeyboardInterrupt,
    SystemExit,
    ValueError,
    json.JSONDecodeError,
)
_HARD_STOP_TYPES: tuple[type[BaseException], ...] = (
    asyncio.CancelledError,
    KeyboardInterrupt,
    SystemExit,
)

_transient_transport_types_cache: tuple[type[BaseException], ...] | None = None
_timeout_types_cache: tuple[type[BaseException], ...] | None = None
_retrying_gemini_cls: type[Any] | None = None


@dataclass
class RetryStats:
    """Mutable retry counter populated by ``call_with_retry`` or ``scoped_retry_counter``."""

    retries: int = 0


_ACTIVE_RETRY_STATS: contextvars.ContextVar[RetryStats | None] = (
    contextvars.ContextVar(
        "fsi_active_retry_stats",
        default=None,
    )
)


def _optional_exception_classes(
    module_name: str, attr_names: tuple[str, ...]
) -> list[type[BaseException]]:
    """Load optional exception classes without failing when a library is absent."""
    try:
        module = __import__(module_name, fromlist=list(attr_names))
    except ImportError:
        return []
    found: list[type[BaseException]] = []
    for name in attr_names:
        candidate = getattr(module, name, None)
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            found.append(candidate)
    return found


def _transient_transport_types() -> tuple[type[BaseException], ...]:
    global _transient_transport_types_cache
    if _transient_transport_types_cache is None:
        types_list: list[type[BaseException]] = [
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionResetError,
            http.client.RemoteDisconnected,
        ]
        types_list.extend(
            _optional_exception_classes(
                "httpx",
                (
                    "RemoteProtocolError",
                    "ReadError",
                    "ConnectError",
                    "TimeoutException",
                ),
            )
        )
        types_list.extend(
            _optional_exception_classes(
                "httpcore",
                (
                    "ReadError",
                    "RemoteProtocolError",
                    "ProtocolError",
                    "ReadTimeout",
                    "ConnectError",
                ),
            )
        )
        types_list.extend(
            _optional_exception_classes(
                "google.auth.exceptions",
                ("TransportError", "TimeoutError"),
            )
        )
        _transient_transport_types_cache = tuple(dict.fromkeys(types_list))
    return _transient_transport_types_cache


def _timeout_exception_types() -> tuple[type[BaseException], ...]:
    global _timeout_types_cache
    if _timeout_types_cache is None:
        types_list: list[type[BaseException]] = [
            TimeoutError,
            asyncio.TimeoutError,
        ]
        types_list.extend(
            _optional_exception_classes("httpx", ("TimeoutException",))
        )
        types_list.extend(
            _optional_exception_classes("httpcore", ("ReadTimeout",))
        )
        types_list.extend(
            _optional_exception_classes(
                "google.auth.exceptions", ("TimeoutError",)
            )
        )
        _timeout_types_cache = tuple(dict.fromkeys(types_list))
    return _timeout_types_cache


def _iter_exception_chain(
    exc: BaseException, *, max_depth: int = _MAX_CAUSE_DEPTH
) -> list[BaseException]:
    """Traverse ``__cause__`` and ``__context__`` breadth-first with depth and cycle guards."""
    nodes: list[BaseException] = []
    seen: set[int] = set()
    queue: list[tuple[BaseException, int]] = [(exc, 0)]
    while queue:
        current, depth = queue.pop(0)
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        nodes.append(current)
        if depth >= max_depth:
            continue
        for nxt in (current.__cause__, current.__context__):
            if nxt is not None and id(nxt) not in seen:
                queue.append((nxt, depth + 1))
    return nodes


def _extract_http_status(node: BaseException) -> int | None:
    """Return an integer HTTP status code from common client/SDK attributes, if present."""
    candidates: list[Any] = [
        getattr(node, "code", None),
        getattr(node, "status_code", None),
    ]
    response = getattr(node, "response", None)
    if response is not None:
        candidates.append(getattr(response, "status_code", None))
    for value in candidates:
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and 100 <= value <= 599
        ):
            return value
    return None


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return True when ``exc`` represents a transient Vertex AI or transport error safe to retry."""
    if isinstance(exc, _FATAL_OR_NON_TRANSIENT_TYPES):
        return False

    chain = _iter_exception_chain(exc)
    saw_structured_status = False
    transport_types = _transient_transport_types()

    for node in chain:
        if isinstance(node, _HARD_STOP_TYPES):
            return False
        status = _extract_http_status(node)
        if status is not None:
            saw_structured_status = True
            if 400 <= status < 500 and status != 429:
                return False
            if status in _TRANSIENT_HTTP_CODES:
                return True
        if isinstance(node, transport_types):
            return True

    if saw_structured_status:
        return False

    messages = [str(node) for node in chain]
    for msg in messages:
        lower = msg.lower()
        if _PERMANENT_STATUS_RE.search(msg) or any(
            token in lower for token in _PERMANENT_MESSAGE_TOKENS
        ):
            return False
    for msg in messages:
        if any(
            token in msg for token in _TRANSIENT_CASE_SENSITIVE_TOKENS
        ) or _TRANSIENT_STATUS_RE.search(msg):
            return True
    return False


def is_timeout_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its cause chain) represents a request/deadline timeout."""
    if isinstance(exc, _FATAL_OR_NON_TRANSIENT_TYPES):
        return False
    timeout_types = _timeout_exception_types()
    for node in _iter_exception_chain(exc):
        if isinstance(node, _HARD_STOP_TYPES):
            return False
        if isinstance(node, timeout_types):
            return True
        if _extract_http_status(node) == 504:
            return True
        if "DEADLINE_EXCEEDED" in str(node):
            return True
    return False


@contextlib.contextmanager
def scoped_retry_counter() -> Iterator[RetryStats]:
    """Isolate ``RetryingGemini`` retry counts per async task via a ``ContextVar``."""
    stats = RetryStats()
    token = _ACTIVE_RETRY_STATS.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE_RETRY_STATS.reset(token)


def _configured_log_level() -> int:
    raw = os.environ.get(LOG_LEVEL_ENV, "INFO").strip().upper()
    return logging.getLevelNamesMapping().get(raw, logging.INFO)


def _stderr_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.propagate = False
    handler: logging.StreamHandler[Any] | None = None
    for existing in logger.handlers:
        if getattr(existing, "_fsi_stderr_handler", False) and isinstance(
            existing, logging.StreamHandler
        ):
            handler = existing
            break
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._fsi_stderr_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    elif handler.stream is not sys.stderr:
        # Assign directly rather than setStream() so a previously closed capture stream (e.g. pytest capsys) is not flushed.
        handler.stream = sys.stderr
    return logger


def log_event(event: str, *, level: str = "INFO", **fields: Any) -> None:
    """Write one single-line structured JSON event to ``sys.stderr`` (never ``sys.stdout``)."""
    level_name = level.strip().upper() or "INFO"
    record_level = logging.getLevelNamesMapping().get(level_name, logging.INFO)
    threshold = _configured_log_level()
    if record_level < threshold:
        return
    logger = _stderr_logger()
    logger.setLevel(threshold)
    payload: dict[str, Any] = {
        "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "level": level_name,
        "event": event,
        **fields,
    }
    line = json.dumps(
        payload, ensure_ascii=False, default=str, separators=(",", ":")
    )
    logger.log(record_level, line)


def _compute_jitter_sleep(
    attempt: int,
    *,
    base_sleep_s: float,
    cap_sleep_s: float,
    max_total_sleep_s: float,
    total_slept: float,
) -> float:
    upper = min(cap_sleep_s, base_sleep_s * (2 ** (attempt - 1)))
    raw = random.uniform(0.0, max(0.0, upper))  # noqa: S311 - retry jitter, not cryptography
    remaining = max(0.0, max_total_sleep_s - total_slept)
    return min(raw, remaining)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_timeout_attempts: int = DEFAULT_MAX_TIMEOUT_ATTEMPTS,
    base_sleep_s: float = DEFAULT_BASE_SLEEP_S,
    cap_sleep_s: float = DEFAULT_CAP_SLEEP_S,
    max_total_sleep_s: float = DEFAULT_MAX_TOTAL_SLEEP_S,
    sleep_fn: Callable[[float], Any] | None = None,
    stats: RetryStats | None = None,
    logger_context: dict[str, Any] | None = None,
) -> tuple[T, int]:
    """Run ``fn`` with full-jitter exponential backoff on transient Vertex AI errors.

    Returns ``(result, retry_count)`` on success. Re-raises immediately on non-transient
    errors or once ``max_attempts`` / ``max_timeout_attempts`` is reached.
    """
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    attempts_limit = max(1, int(max_attempts))
    timeout_limit = max(1, int(max_timeout_attempts))
    timeout_attempts = 0
    retries = 0
    total_slept = 0.0

    for attempt in range(1, attempts_limit + 1):
        try:
            return fn(), retries
        except Exception as exc:
            if not is_transient_llm_error(exc):
                raise
            is_timeout = is_timeout_error(exc)
            if is_timeout:
                timeout_attempts += 1
            if attempt >= attempts_limit or (
                is_timeout and timeout_attempts >= timeout_limit
            ):
                raise
            sleep_s = _compute_jitter_sleep(
                attempt,
                base_sleep_s=base_sleep_s,
                cap_sleep_s=cap_sleep_s,
                max_total_sleep_s=max_total_sleep_s,
                total_slept=total_slept,
            )
            total_slept += sleep_s
            retries += 1
            if stats is not None:
                stats.retries += 1
            log_event(
                "llm_retry",
                level="WARNING",
                attempt=attempt,
                sleep_s=round(sleep_s, 3),
                error_type=type(exc).__name__,
                is_timeout=is_timeout,
                **(logger_context or {}),
            )
            sleeper(sleep_s)

    raise AssertionError("unreachable")  # pragma: no cover


def _get_retrying_gemini_class() -> type[Any]:
    """Lazily define and cache the ADK ``Gemini`` subclass so module import stays ADK-free."""
    global _retrying_gemini_cls
    if _retrying_gemini_cls is not None:
        return _retrying_gemini_cls

    from google.adk.models.google_llm import Gemini
    from google.genai import types
    from pydantic import PrivateAttr

    class RetryingGemini(Gemini):
        """ADK ``Gemini`` wrapper with bounded single-call retry and per-attempt HTTP timeout."""

        _attempt_timeout_s: float = PrivateAttr(
            default=DEFAULT_ATTEMPT_TIMEOUT_S
        )
        _max_attempts: int = PrivateAttr(default=DEFAULT_MAX_ATTEMPTS)
        _max_timeout_attempts: int = PrivateAttr(
            default=DEFAULT_MAX_TIMEOUT_ATTEMPTS
        )
        _base_sleep_s: float = PrivateAttr(default=DEFAULT_BASE_SLEEP_S)
        _cap_sleep_s: float = PrivateAttr(default=DEFAULT_CAP_SLEEP_S)
        _max_total_sleep_s: float = PrivateAttr(
            default=DEFAULT_MAX_TOTAL_SLEEP_S
        )
        _sleep_fn: Callable[[float], Awaitable[Any]] | None = PrivateAttr(
            default=None
        )

        async def generate_content_async(
            self,
            llm_request: Any,
            stream: bool = False,
        ) -> AsyncGenerator[Any, None]:
            orig_contents = list(llm_request.contents or [])
            orig_config = llm_request.config
            sleeper = (
                self._sleep_fn if self._sleep_fn is not None else asyncio.sleep
            )
            attempts_limit = max(1, int(self._max_attempts))
            timeout_limit = max(1, int(self._max_timeout_attempts))
            timeout_attempts = 0
            total_slept = 0.0

            for attempt in range(1, attempts_limit + 1):
                llm_request.contents = list(orig_contents)
                config = (
                    orig_config.model_copy(deep=False)
                    if orig_config is not None
                    else types.GenerateContentConfig()
                )
                base_http = config.http_options or types.HttpOptions()
                http_update: dict[str, Any] = {
                    "timeout": int(self._attempt_timeout_s * 1000),
                    "retry_options": types.HttpRetryOptions(attempts=1),
                }
                if base_http.headers is not None:
                    http_update["headers"] = dict(base_http.headers)
                config.http_options = base_http.model_copy(update=http_update)
                llm_request.config = config

                yielded_any = False
                try:
                    async for response in super().generate_content_async(
                        llm_request, stream=stream
                    ):
                        yielded_any = True
                        yield response
                    return
                except Exception as exc:
                    if yielded_any or not is_transient_llm_error(exc):
                        raise
                    is_timeout = is_timeout_error(exc)
                    if is_timeout:
                        timeout_attempts += 1
                    if attempt >= attempts_limit or (
                        is_timeout and timeout_attempts >= timeout_limit
                    ):
                        raise
                    sleep_s = _compute_jitter_sleep(
                        attempt,
                        base_sleep_s=self._base_sleep_s,
                        cap_sleep_s=self._cap_sleep_s,
                        max_total_sleep_s=self._max_total_sleep_s,
                        total_slept=total_slept,
                    )
                    total_slept += sleep_s
                    active = _ACTIVE_RETRY_STATS.get()
                    if active is not None:
                        active.retries += 1
                    log_event(
                        "llm_retry",
                        level="WARNING",
                        caller="retrying_gemini",
                        model=self.model,
                        attempt=attempt,
                        sleep_s=round(sleep_s, 3),
                        error_type=type(exc).__name__,
                        is_timeout=is_timeout,
                    )
                    await sleeper(sleep_s)

    _retrying_gemini_cls = RetryingGemini
    return RetryingGemini


def make_retrying_gemini(
    model: str,
    *,
    attempt_timeout_s: float = DEFAULT_ATTEMPT_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_timeout_attempts: int = DEFAULT_MAX_TIMEOUT_ATTEMPTS,
    base_sleep_s: float = DEFAULT_BASE_SLEEP_S,
    cap_sleep_s: float = DEFAULT_CAP_SLEEP_S,
    max_total_sleep_s: float = DEFAULT_MAX_TOTAL_SLEEP_S,
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
) -> Any:
    """Create a ``RetryingGemini`` model instance with SDK internal retries disabled."""
    from google.adk.models.google_llm import Gemini
    from google.genai import types

    cls = _get_retrying_gemini_class()
    kwargs: dict[str, Any] = {"model": model}
    if "retry_options" in Gemini.model_fields:
        kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
    instance = cls(**kwargs)
    instance._attempt_timeout_s = float(attempt_timeout_s)
    instance._max_attempts = int(max_attempts)
    instance._max_timeout_attempts = int(max_timeout_attempts)
    instance._base_sleep_s = float(base_sleep_s)
    instance._cap_sleep_s = float(cap_sleep_s)
    instance._max_total_sleep_s = float(max_total_sleep_s)
    instance._sleep_fn = sleep_fn
    return instance

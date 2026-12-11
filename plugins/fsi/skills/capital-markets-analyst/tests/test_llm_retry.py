"""Unit tests for scripts/llm_retry.py."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpcore
import httpx
import pytest

from scripts import llm_retry


class _StatusError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: Any = None,
        status_code: Any = None,
        response_status: Any = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        if response_status is not None:
            self.response = SimpleNamespace(status_code=response_status)


def test_import_llm_retry_does_not_import_google_adk() -> None:
    """Importing scripts.llm_retry must stay zero-ADK so lightweight servers can call log_event."""
    skill_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        "from scripts import llm_retry; "
        "llm_retry.log_event('probe', level='ERROR'); "
        "loaded = [m for m in sys.modules if m == 'google.adk' or m.startswith('google.adk.')]; "
        "assert not loaded, f'unexpected ADK imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(skill_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    assert proc.stdout == ""
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["event"] == "probe"
    assert parsed["level"] == "ERROR"


@pytest.mark.parametrize(
    "exc",
    [
        _StatusError("quota", code=429),
        _StatusError("server", status_code=500),
        _StatusError("bad gateway", status_code=502),
        _StatusError("unavailable", response_status=503),
        _StatusError("gateway timeout", code=504),
        TimeoutError("timed out"),
        ConnectionResetError("reset by peer"),
        http.client.RemoteDisconnected("closed"),
        httpx.RemoteProtocolError(
            "Server disconnected without sending a response."
        ),
        httpx.ReadError("read failed"),
        httpx.ConnectError("connect failed"),
        httpx.ReadTimeout("timeout"),
        httpcore.ReadError("core read error"),
        httpcore.RemoteProtocolError("core remote disconnect"),
        httpcore.ProtocolError("protocol"),
        httpcore.ReadTimeout("core timeout"),
        httpcore.ConnectError("core connect"),
        RuntimeError("429 quota"),
        RuntimeError("503 unavailable"),
        RuntimeError("RESOURCE_EXHAUSTED: try again"),
        RuntimeError("DEADLINE_EXCEEDED"),
        RuntimeError("UNAVAILABLE: backend overloaded"),
        RuntimeError("Server disconnected without sending a response"),
    ],
)
def test_is_transient_llm_error_true_cases(exc: BaseException) -> None:
    assert llm_retry.is_transient_llm_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        asyncio.CancelledError(),
        ValueError("429 RESOURCE_EXHAUSTED"),
        json.JSONDecodeError("bad", "x", 0),
        _StatusError("RESOURCE_EXHAUSTED", code=400),
        _StatusError("UNAVAILABLE", status_code=401),
        _StatusError("503 proxy", response_status=403),
        _StatusError("not found", code=404),
        _StatusError("weird 200", code=200),
        RuntimeError("model unavailable"),
        RuntimeError("permission denied"),
        RuntimeError("403 permission denied: 503"),
        RuntimeError("INVALID_ARGUMENT: bad field"),
        RuntimeError("unauthenticated caller"),
        RuntimeError("something unexpected"),
    ],
)
def test_is_transient_llm_error_false_cases(exc: BaseException) -> None:
    assert llm_retry.is_transient_llm_error(exc) is False


def test_is_transient_walks_cause_chain_and_guards_cycles_and_depth() -> None:
    root = httpx.RemoteProtocolError("Server disconnected")
    outer = RuntimeError("wrapper")
    outer.__cause__ = root
    assert llm_retry.is_transient_llm_error(outer) is True

    # Cycle guard: two non-transient exceptions pointing at each other terminate cleanly.
    a = RuntimeError("cycle a")
    b = RuntimeError("cycle b")
    a.__cause__ = b
    b.__cause__ = a
    assert llm_retry.is_transient_llm_error(a) is False
    assert llm_retry.is_timeout_error(a) is False

    # Depth guard: > 8 hops deep is not reached.
    deep: BaseException = TimeoutError("too deep")
    for idx in range(10):
        nxt = RuntimeError(f"layer-{idx}")
        nxt.__cause__ = deep
        deep = nxt
    assert llm_retry.is_transient_llm_error(deep) is False
    assert llm_retry.is_timeout_error(deep) is False


def test_is_timeout_error_cases() -> None:
    assert llm_retry.is_timeout_error(TimeoutError("t")) is True
    assert llm_retry.is_timeout_error(httpx.ReadTimeout("t")) is True
    assert llm_retry.is_timeout_error(httpcore.ReadTimeout("t")) is True
    assert llm_retry.is_timeout_error(_StatusError("gw", code=504)) is True
    assert llm_retry.is_timeout_error(RuntimeError("DEADLINE_EXCEEDED")) is True

    wrapped = RuntimeError("outer")
    wrapped.__cause__ = httpx.ReadTimeout("inner")
    assert llm_retry.is_timeout_error(wrapped) is True

    assert llm_retry.is_timeout_error(_StatusError("quota", code=429)) is False
    assert llm_retry.is_timeout_error(ValueError("DEADLINE_EXCEEDED")) is False


def test_call_with_retry_jitter_bounds_sleep_cap_and_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm_retry.random, "uniform", lambda lo, hi: hi)

    attempts = {"n": 0}
    stats = llm_retry.RetryStats()

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 4:
            raise _StatusError("quota", code=429)
        return "ok"

    result, retries = llm_retry.call_with_retry(
        flaky, sleep_fn=sleeps.append, stats=stats
    )
    assert result == "ok"
    assert retries == 3
    assert stats.retries == 3
    assert sleeps == [1.0, 2.0, 4.0]
    assert sum(sleeps) <= 7.0

    # Clamped max_total_sleep_s is enforced even when base/cap would exceed it.
    sleeps.clear()
    stats2 = llm_retry.RetryStats()
    with pytest.raises(_StatusError):
        llm_retry.call_with_retry(
            lambda: (_ for _ in ()).throw(_StatusError("503", code=503)),
            max_attempts=4,
            base_sleep_s=3.0,
            cap_sleep_s=5.0,
            max_total_sleep_s=4.5,
            sleep_fn=sleeps.append,
            stats=stats2,
        )
    assert stats2.retries == 3
    assert sum(sleeps) == pytest.approx(4.5)


def test_call_with_retry_timeout_and_mixed_stopping_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_retry.random, "uniform", lambda lo, hi: hi)

    # Pure timeouts: max_timeout_attempts=2 -> 2 attempts (1 retry, sleep <= 1.0s).
    sleeps: list[float] = []
    stats = llm_retry.RetryStats()
    calls = {"n": 0}

    def always_timeout() -> None:
        calls["n"] += 1
        raise TimeoutError("slow")

    with pytest.raises(TimeoutError):
        llm_retry.call_with_retry(
            always_timeout, sleep_fn=sleeps.append, stats=stats
        )
    assert calls["n"] == 2
    assert stats.retries == 1
    assert sleeps == [1.0]

    # Mixed: fast 429, then timeout, then timeout -> stops at 3rd attempt (2nd timeout).
    sleeps.clear()
    stats_mixed = llm_retry.RetryStats()
    seq = iter(
        [
            _StatusError("429", code=429),
            TimeoutError("t1"),
            TimeoutError("t2"),
            _StatusError("429", code=429),
        ]
    )

    def mixed() -> None:
        raise next(seq)

    with pytest.raises(TimeoutError):
        llm_retry.call_with_retry(
            mixed, sleep_fn=sleeps.append, stats=stats_mixed
        )
    assert stats_mixed.retries == 2
    assert sleeps == [1.0, 2.0]


def test_call_with_retry_resolves_time_sleep_at_call_time_and_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[float] = []
    monkeypatch.setattr(llm_retry.time, "sleep", recorded.append)

    calls = {"n": 0}

    def succeed_on_second() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 unavailable")
        return "done"

    val, retries = llm_retry.call_with_retry(succeed_on_second)
    assert val == "done"
    assert retries == 1
    assert len(recorded) == 1

    # Permanent error fails fast with zero retries and zero sleeps.
    recorded.clear()
    stats = llm_retry.RetryStats()
    with pytest.raises(RuntimeError, match="model unavailable"):
        llm_retry.call_with_retry(
            lambda: (_ for _ in ()).throw(RuntimeError("model unavailable")),
            stats=stats,
        )
    assert stats.retries == 0
    assert recorded == []


def test_retrying_gemini_retries_preserves_http_options_and_restores_contents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.adk.models.google_llm import Gemini
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    seen_http: list[types.HttpOptions] = []
    seen_contents_len: list[int] = []
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    attempt_counter = {"n": 0}

    async def fake_super(self: Any, llm_request: Any, stream: bool = False):
        attempt_counter["n"] += 1
        seen_contents_len.append(len(llm_request.contents))
        seen_http.append(llm_request.config.http_options)
        # Simulate Gemini._maybe_append_user_content mutating contents in place.
        llm_request.contents.append(
            types.Content(role="user", parts=[types.Part(text="mutated")])
        )
        if attempt_counter["n"] < 3:
            raise httpx.RemoteProtocolError("Server disconnected")
        yield SimpleNamespace(
            content=types.Content(role="model", parts=[types.Part(text="ok")])
        )

    monkeypatch.setattr(Gemini, "generate_content_async", fake_super)

    model = llm_retry.make_retrying_gemini(
        "gemini-3.8-flash", attempt_timeout_s=45.0, sleep_fn=fake_sleep
    )
    assert model.retry_options is not None
    assert model.retry_options.attempts == 1

    orig_http = types.HttpOptions(
        headers={"X-Test": "yes"}, api_version="v1beta1"
    )
    req = LlmRequest(
        model="gemini-3.8-flash",
        contents=[types.Content(role="user", parts=[types.Part(text="hello")])],
        config=types.GenerateContentConfig(http_options=orig_http),
    )

    async def _run() -> tuple[list[Any], int]:
        with llm_retry.scoped_retry_counter() as stats:
            out = [resp async for resp in model.generate_content_async(req)]
            return out, stats.retries

    responses, retries = asyncio.run(_run())
    assert len(responses) == 1
    assert retries == 2
    assert len(sleeps) == 2
    # Every attempt received the unmutated 1-item contents list.
    assert seen_contents_len == [1, 1, 1]
    # Existing headers and api_version were preserved while timeout & retry_options were applied.
    assert seen_http[0].headers == {"X-Test": "yes"}
    assert seen_http[0].api_version == "v1beta1"
    assert seen_http[0].timeout == 45_000
    assert seen_http[0].retry_options is not None
    assert seen_http[0].retry_options.attempts == 1
    # Original config.http_options was not mutated.
    assert orig_http.timeout is None


def test_retrying_gemini_no_replay_after_partial_or_thought_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.adk.models.google_llm import Gemini
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    calls = {"n": 0}

    async def fake_super(self: Any, llm_request: Any, stream: bool = False):
        calls["n"] += 1
        # Even a thought-only or partial chunk must trip yielded_any and suppress retry.
        yield SimpleNamespace(
            partial=True,
            content=types.Content(
                role="model",
                parts=[types.Part(text="thinking...", thought=True)],
            ),
        )
        raise httpx.RemoteProtocolError("Server disconnected mid-stream")

    monkeypatch.setattr(Gemini, "generate_content_async", fake_super)

    async def fake_sleep(seconds: float) -> None:
        raise AssertionError(f"must not sleep/retry after yielding: {seconds}")

    model = llm_retry.make_retrying_gemini(
        "gemini-3.8-flash", sleep_fn=fake_sleep
    )
    req = LlmRequest(
        model="gemini-3.8-flash",
        contents=[types.Content(role="user", parts=[types.Part(text="hi")])],
    )

    async def _run() -> None:
        with llm_retry.scoped_retry_counter() as stats:
            with pytest.raises(httpx.RemoteProtocolError):
                async for _ in model.generate_content_async(req, stream=True):
                    pass
            assert stats.retries == 0

    asyncio.run(_run())
    assert calls["n"] == 1


def test_scoped_retry_counter_isolated_across_concurrent_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.adk.models.google_llm import Gemini
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    failures_left = {"task_a": 2, "task_b": 1}

    async def fake_super(self: Any, llm_request: Any, stream: bool = False):
        tag = llm_request.contents[0].parts[0].text
        await asyncio.sleep(0)
        if failures_left[tag] > 0:
            failures_left[tag] -= 1
            raise _StatusError("429", code=429)
        yield SimpleNamespace(
            content=types.Content(role="model", parts=[types.Part(text=tag)])
        )

    monkeypatch.setattr(Gemini, "generate_content_async", fake_super)

    async def zero_sleep(_: float) -> None:
        await asyncio.sleep(0)

    model = llm_retry.make_retrying_gemini(
        "gemini-3.8-flash", sleep_fn=zero_sleep
    )

    async def run_one(tag: str) -> int:
        req = LlmRequest(
            model="gemini-3.8-flash",
            contents=[types.Content(role="user", parts=[types.Part(text=tag)])],
        )
        with llm_retry.scoped_retry_counter() as stats:
            _ = [r async for r in model.generate_content_async(req)]
            return stats.retries

    async def run_both() -> tuple[int, int]:
        a, b = await asyncio.gather(run_one("task_a"), run_one("task_b"))
        return a, b

    assert asyncio.run(run_both()) == (2, 1)


def test_log_event_writes_single_line_json_to_stderr_and_filters_level(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FSI_LOG_LEVEL", "WARNING")
    llm_retry.log_event("ignored_info", level="INFO", value=1)
    llm_retry.log_event(
        "kept_warn",
        level="WARNING",
        amount=Decimal("12.34"),
        path=Path("/tmp/x"),
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["event"] == "kept_warn"
    assert parsed["level"] == "WARNING"
    assert parsed["amount"] == "12.34"
    assert parsed["path"] == "/tmp/x"
    assert "ts" in parsed

    # Repeated calls keep a single handler attached.
    logger = logging.getLogger(llm_retry.LOGGER_NAME)
    fsi_handlers = [
        h for h in logger.handlers if getattr(h, "_fsi_stderr_handler", False)
    ]
    assert len(fsi_handlers) == 1


def test_build_root_agent_wraps_string_models_and_preserves_base_llm_doubles() -> (
    None
):
    from collections.abc import AsyncGenerator

    from google.adk.models import BaseLlm, LlmResponse
    from google.adk.models.google_llm import Gemini

    from scripts import agent

    class _DummyLlm(BaseLlm):
        async def generate_content_async(
            self, llm_request: Any, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            if False:  # pragma: no cover
                yield LlmResponse()

    wrapped_default = agent.build_root_agent(
        review=False, filing_text=False, ltm_financials=False, market_data=False
    )
    assert isinstance(wrapped_default.model, Gemini)
    assert type(wrapped_default.model).__name__ == "RetryingGemini"
    assert wrapped_default.model.retry_options is not None
    assert wrapped_default.model.retry_options.attempts == 1

    wrapped_str = agent.build_root_agent(
        "gemini-3.8-flash",
        review=False,
        filing_text=False,
        ltm_financials=False,
        market_data=False,
    )
    assert type(wrapped_str.model).__name__ == "RetryingGemini"
    assert wrapped_str.model.model == "gemini-3.8-flash"

    dummy = _DummyLlm(model="dummy-double")
    passthrough = agent.build_root_agent(
        dummy,
        review=False,
        filing_text=False,
        ltm_financials=False,
        market_data=False,
    )
    assert passthrough.model is dummy

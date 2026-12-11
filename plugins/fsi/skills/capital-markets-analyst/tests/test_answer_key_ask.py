"""Tests for the answer-key runner (``scripts/answer_key_ask.py``). Offline: the model, the agent runner and the clock are replaced."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from scripts import answer_key_ask as ask

VERTEX_ENV = (
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GEMINI_MODEL",
)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _questions(tmp_path: Path, count: int = 3) -> Path:
    return _write_rows(
        tmp_path / "questions.jsonl",
        [
            {"id": f"Q{index}", "prompt": f"Question {index}?"}
            for index in range(1, count + 1)
        ],
    )


def _response(
    text: str, *, thought: str = "", grounding: Any = None
) -> SimpleNamespace:
    parts = [SimpleNamespace(text=thought, thought=True)] if thought else []
    parts.append(SimpleNamespace(text=text, thought=False))
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                grounding_metadata=grounding,
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=7,
            thoughts_token_count=3,
            total_token_count=21,
        ),
    )


class FakeClient:
    """Stands in for the Vertex AI client: returns the queued outcomes in order, then the last one again."""

    def __init__(self, *outcomes: Any) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = (
            self._outcomes.pop(0)
            if len(self._outcomes) > 1
            else self._outcomes[0]
        )
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the wait between attempts and record what would have been waited."""
    waited: list[float] = []
    monkeypatch.setattr(ask.time, "sleep", waited.append)
    return waited


# --------------------------------------------------------------------------- resuming a run


def test_load_pending_skips_answered_questions_and_asks_failed_ones_again(
    tmp_path: Path,
) -> None:
    questions = _questions(tmp_path)
    out = _write_rows(
        tmp_path / "answers.jsonl",
        [
            {"id": "Q1", "answer": "FINAL: 1", "error": ""},
            {"id": "Q2", "answer": "", "error": "TimeoutError: no reply"},
        ],
    )
    pending = ask.load_pending(questions, out, limit=0)
    assert [question["id"] for question in pending] == ["Q2", "Q3"]
    # The failed row is dropped from the file, so the rerun does not leave two rows for one question.
    assert [row["id"] for row in _read_rows(out)] == ["Q1"]


def test_load_pending_without_an_answers_file_asks_everything_up_to_the_limit(
    tmp_path: Path,
) -> None:
    questions = _questions(tmp_path)
    assert [
        question["id"]
        for question in ask.load_pending(
            questions, tmp_path / "none.jsonl", limit=0
        )
    ] == ["Q1", "Q2", "Q3"]
    assert [
        question["id"]
        for question in ask.load_pending(
            questions, tmp_path / "none.jsonl", limit=2
        )
    ] == ["Q1", "Q2"]
    assert not (tmp_path / "none.jsonl").exists()


def test_sink_appends_one_line_per_reply_and_creates_its_directory(
    tmp_path: Path,
) -> None:
    sink = ask.Sink(tmp_path / "deep" / "answers.jsonl")
    sink.write({"id": "Q1", "answer": "FINAL: 1"})
    sink.write({"id": "Q2", "answer": "caf\u00e9"})
    assert _read_rows(tmp_path / "deep" / "answers.jsonl") == [
        {"id": "Q1", "answer": "FINAL: 1"},
        {"id": "Q2", "answer": "caf\u00e9"},
    ]


# --------------------------------------------------------------------------- asking a model


def test_ask_model_returns_the_reply_without_the_model_thoughts(
    no_sleep: list[float],
) -> None:
    client = FakeClient(
        _response("Revenue was large.\nFINAL: 63364", thought="Let me think.")
    )
    row = ask.ask_model(client, "some-model", "Question?", search=False)
    assert row["answer"] == "Revenue was large.\nFINAL: 63364"
    assert row["attempts"] == 1 and row["error"] == ""
    assert row["usage"]["total_token_count"] == 21
    assert row["search"] == {"queries": [], "sources": 0, "sites": []}
    call = client.calls[0]
    assert call["model"] == "some-model" and call["contents"] == "Question?"
    assert call["config"].tools is None
    assert call["config"].temperature == 0
    # Each attempt carries a time limit, in milliseconds (clamped to 45 s per bare-model attempt).
    assert (
        call["config"].http_options.timeout
        == min(ask.DEFAULT_TIMEOUT_S, 45) * 1000
    )
    assert call["config"].http_options.retry_options.attempts == 1
    assert (
        ask.ask_model(
            client, "some-model", "Question?", search=False, timeout_s=30
        )["error"]
        == ""
    )
    assert client.calls[1]["config"].http_options.timeout == 30_000
    assert not no_sleep


def test_ask_model_with_search_records_the_queries_and_sites(
    no_sleep: list[float],
) -> None:
    grounding = SimpleNamespace(
        web_search_queries=["delta air lines 10-k 2025 interest rate"],
        grounding_chunks=[
            SimpleNamespace(
                web=SimpleNamespace(
                    title="sec.gov", uri="https://www.sec.gov/x"
                )
            ),
            SimpleNamespace(
                web=SimpleNamespace(title=None, uri="https://ir.delta.com/y")
            ),
            SimpleNamespace(
                web=SimpleNamespace(
                    title="sec.gov", uri="https://www.sec.gov/z"
                )
            ),
            SimpleNamespace(web=None),
        ],
    )
    client = FakeClient(_response("FINAL: 11", grounding=grounding))
    row = ask.ask_model(client, "some-model", "Question?", search=True)
    assert row["search"] == {
        "queries": ["delta air lines 10-k 2025 interest rate"],
        "sources": 4,
        "sites": ["sec.gov", "ir.delta.com"],
    }
    tools = client.calls[0]["config"].tools
    assert len(tools) == 1 and tools[0].google_search is not None


def test_ask_model_tries_again_after_a_failure(no_sleep: list[float]) -> None:
    client = FakeClient(
        RuntimeError("429 quota"),
        RuntimeError("503 unavailable"),
        _response("FINAL: 1"),
    )
    row = ask.ask_model(client, "some-model", "Question?", search=False)
    assert (
        row["answer"] == "FINAL: 1"
        and row["attempts"] == 3
        and row["error"] == ""
    )
    assert len(no_sleep) == 2
    assert 0.0 <= no_sleep[0] <= 1.0 and 0.0 <= no_sleep[1] <= 2.0


def test_ask_model_never_raises_and_records_the_last_failure(
    no_sleep: list[float],
) -> None:
    # Permanent errors fail fast without retrying.
    client = FakeClient(RuntimeError("permission denied on project"))
    row = ask.ask_model(client, "some-model", "Question?", search=False)
    assert row["answer"] == "" and row["attempts"] == 1
    assert row["error"] == "RuntimeError: permission denied on project"
    assert len(client.calls) == 1
    assert no_sleep == []

    # Transient errors retry up to ATTEMPTS and record the final failure.
    transient = FakeClient(RuntimeError("503 unavailable"))
    row_t = ask.ask_model(transient, "some-model", "Question?", search=False)
    assert row_t["answer"] == "" and row_t["attempts"] == ask.ATTEMPTS
    assert row_t["error"] == "RuntimeError: 503 unavailable"
    assert len(transient.calls) == ask.ATTEMPTS
    assert len(no_sleep) == ask.ATTEMPTS - 1
    assert sum(no_sleep) <= 7.0


def test_an_empty_reply_is_stored_as_an_empty_answer(
    no_sleep: list[float],
) -> None:
    client = FakeClient(SimpleNamespace(candidates=[], usage_metadata=None))
    row = ask.ask_model(client, "some-model", "Question?", search=True)
    assert row["answer"] == "" and row["error"] == ""
    assert row["search"] == {"queries": [], "sources": 0, "sites": []}


def test_run_model_writes_one_row_per_question(
    tmp_path: Path, no_sleep: list[float]
) -> None:
    out = tmp_path / "answers.jsonl"
    args = argparse.Namespace(
        system=ask.SYSTEM_WEB_SEARCH,
        model="some-model",
        project="p",
        location="global",
        workers=2,
        timeout=30,
    )
    pending = [{"id": "Q1", "prompt": "One?"}, {"id": "Q2", "prompt": "Two?"}]
    client = FakeClient(_response("FINAL: 1"))
    ask.run_model(args, pending, ask.Sink(out), client=client)
    rows = sorted(_read_rows(out), key=lambda row: row["id"])
    assert [
        (row["id"], row["system"], row["model"], row["answer"]) for row in rows
    ] == [
        ("Q1", ask.SYSTEM_WEB_SEARCH, "some-model", "FINAL: 1"),
        ("Q2", ask.SYSTEM_WEB_SEARCH, "some-model", "FINAL: 1"),
    ]
    assert sorted(call["contents"] for call in client.calls) == ["One?", "Two?"]
    assert all(call["config"].tools for call in client.calls)
    assert {call["config"].http_options.timeout for call in client.calls} == {
        30_000
    }


# --------------------------------------------------------------------------- asking the skill's agent


class _FakeEvent:
    def __init__(
        self, text: str, *, final: bool, calls: tuple[str, ...] = ()
    ) -> None:
        self.content = (
            SimpleNamespace(parts=[SimpleNamespace(text=text)])
            if text
            else None
        )
        self._final = final
        self._calls = calls

    def get_function_calls(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self._calls]

    def is_final_response(self) -> bool:
        return self._final


class _FakeRunner:
    """Stands in for the ADK in-memory runner: one tool call, then a final answer; fails or stalls on request."""

    sessions = 0

    def __init__(self, agent: Any, app_name: str) -> None:
        assert app_name == ask.APP_NAME
        self.agent = agent
        self.session_service = SimpleNamespace(
            create_session=self._create_session
        )

    async def _create_session(
        self, app_name: str, user_id: str
    ) -> SimpleNamespace:
        type(self).sessions += 1
        return SimpleNamespace(id=f"session-{type(self).sessions}")

    async def run_async(
        self, user_id: str, session_id: str, new_message: Any
    ) -> Any:
        prompt = new_message.parts[0].text
        if "fail" in prompt:
            raise RuntimeError("model unavailable")
        if "stall" in prompt:
            await asyncio.sleep(30)
        yield _FakeEvent(
            "", final=False, calls=("run_portfolio_shock_analysis",)
        )
        yield _FakeEvent(
            "The filing states this figure.\nFINAL: 3700", final=True
        )


def test_the_agent_run_stores_the_final_text_the_tool_calls_and_any_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from google.adk import runners

    from scripts import sec_lookup

    monkeypatch.setattr(runners, "InMemoryRunner", _FakeRunner)
    _FakeRunner.sessions = 0
    out = tmp_path / "answers.jsonl"
    args = argparse.Namespace(
        system=ask.SYSTEM_PLUGIN_AGENT, model="some-model", workers=3, timeout=1
    )
    pending = [
        {"id": "Q1", "prompt": "A stated move?"},
        {"id": "Q2", "prompt": "Please fail."},
        {"id": "Q3", "prompt": "Please stall."},
    ]
    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "true")
    asyncio.run(ask._run_plugin_agent(args, pending, ask.Sink(out)))

    rows = {row["id"]: row for row in _read_rows(out)}
    assert rows["Q1"]["answer"] == "The filing states this figure.\nFINAL: 3700"
    assert rows["Q1"]["tool_calls"] == ["run_portfolio_shock_analysis"]
    assert (
        rows["Q1"]["error"] == ""
        and rows["Q1"]["system"] == ask.SYSTEM_PLUGIN_AGENT
    )
    assert (
        rows["Q2"]["answer"] == ""
        and rows["Q2"]["error"] == "RuntimeError: model unavailable"
    )
    assert (
        rows["Q3"]["answer"] == ""
        and rows["Q3"]["error"] == "TimeoutError: no reply within 1 s"
    )
    # Every question ran in a session of its own, and the run left the SEC lookup switch as it found it.
    assert _FakeRunner.sessions == 3
    assert ask.os.environ[sec_lookup.LIVE_LOOKUP_ENV] == "true"
    assert rows["Q1"]["usage"] == {
        "prompt_token_count": 0,
        "candidates_token_count": 0,
        "thoughts_token_count": 0,
        "total_token_count": 0,
    }
    assert rows["Q1"]["tool_payload_bytes"] == 0
    assert rows["Q1"]["retry_count"] == 0
    assert rows["Q1"]["rule1_prose_math_flags"] == []
    assert rows["Q1"]["rule1_nudged"] is False


def test_the_agent_run_records_telemetry_and_strips_thought_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from google.adk import runners

    from scripts import llm_retry

    class _TelemetryEvent:
        def __init__(
            self,
            *,
            parts: list[Any] | None = None,
            final: bool = False,
            partial: bool = False,
            calls: tuple[str, ...] = (),
            responses: tuple[tuple[str, dict[str, Any]], ...] = (),
            usage: Any = None,
        ) -> None:
            self.content = (
                SimpleNamespace(parts=parts) if parts is not None else None
            )
            self._final = final
            self.partial = partial
            self._calls = calls
            self._responses = responses
            self.usage_metadata = usage

        def get_function_calls(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in self._calls]

        def get_function_responses(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(name=name, response=resp)
                for name, resp in self._responses
            ]

        def is_final_response(self) -> bool:
            return self._final

    class _TelemetryRunner:
        def __init__(self, agent: Any, app_name: str) -> None:
            self.session_service = SimpleNamespace(
                create_session=self._create_session
            )

        async def _create_session(
            self, app_name: str, user_id: str
        ) -> SimpleNamespace:
            return SimpleNamespace(id="s-telemetry")

        async def run_async(
            self, user_id: str, session_id: str, new_message: Any
        ) -> Any:
            active = llm_retry._ACTIVE_RETRY_STATS.get()
            if active is not None:
                active.retries += 2
            # Partial event usage must be ignored so streaming tokens are never double-counted.
            yield _TelemetryEvent(
                partial=True,
                usage=SimpleNamespace(
                    prompt_token_count=999,
                    candidates_token_count=999,
                    thoughts_token_count=999,
                    total_token_count=999,
                ),
            )
            yield _TelemetryEvent(
                calls=("get_reported_financials",),
                responses=(
                    (
                        "get_reported_financials",
                        {"status": "ok", "revenue": "63364"},
                    ),
                ),
                usage=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=20,
                    thoughts_token_count=5,
                    total_token_count=125,
                ),
            )
            yield _TelemetryEvent(
                parts=[
                    SimpleNamespace(
                        text="internal chain of thought", thought=True
                    ),
                    SimpleNamespace(text="FINAL: 63364", thought=False),
                ],
                final=True,
                usage=SimpleNamespace(
                    prompt_token_count=150,
                    candidates_token_count=30,
                    thoughts_token_count=10,
                    total_token_count=190,
                ),
            )

    monkeypatch.setattr(runners, "InMemoryRunner", _TelemetryRunner)
    out = tmp_path / "telemetry.jsonl"
    args = argparse.Namespace(
        system=ask.SYSTEM_PLUGIN_AGENT, model="some-model", workers=1, timeout=5
    )
    asyncio.run(
        ask._run_plugin_agent(
            args, [{"id": "T1", "prompt": "Revenue?"}], ask.Sink(out)
        )
    )

    rows = _read_rows(out)
    assert len(rows) == 1
    row = rows[0]
    assert row["answer"] == "FINAL: 63364"
    assert "internal chain" not in row["answer"]
    assert row["usage"] == {
        "prompt_token_count": 250,
        "candidates_token_count": 50,
        "thoughts_token_count": 15,
        "total_token_count": 315,
    }
    assert row["tool_payload_bytes"] == len(
        json.dumps({"status": "ok", "revenue": "63364"}).encode("utf-8")
    )
    assert row["retry_count"] == 2
    assert row["rule1_prose_math_flags"] == [] and row["rule1_nudged"] is False


# --------------------------------------------------------------------------- command line


def test_main_needs_a_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(SystemExit) as raised:
        ask.main(
            [
                "--system",
                ask.SYSTEM_CLOSED_BOOK,
                "--questions",
                str(_questions(tmp_path)),
                "--out",
                str(tmp_path / "a.jsonl"),
            ]
        )
    assert raised.value.code == 2
    assert (
        "--project (or GOOGLE_CLOUD_PROJECT) is required"
        in capsys.readouterr().err
    )
    argv = [
        "--system",
        ask.SYSTEM_CLOSED_BOOK,
        "--questions",
        "q.jsonl",
        "--out",
        "a.jsonl",
        "--project",
        "p",
    ]
    for extra, message in (
        (["--workers", "0"], "--workers must be at least 1"),
        (["--timeout", "0"], "--timeout must be at least 1 second"),
    ):
        with pytest.raises(SystemExit):
            ask.main([*argv, *extra])
        assert message in capsys.readouterr().err


def test_main_asks_the_pending_questions_and_prints_a_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in VERTEX_ENV:
        monkeypatch.setenv(
            name, "set-by-the-test"
        )  # restored after the test; main() overwrites these
    seen: dict[str, Any] = {}

    def fake_run_model(
        args: argparse.Namespace,
        pending: list[dict[str, Any]],
        sink: ask.Sink,
        client: Any | None = None,
    ) -> None:
        seen["environment"] = {
            name: ask.os.environ[name] for name in VERTEX_ENV
        }
        for question in pending:
            failed = question["id"] == "Q3"
            sink.write(
                {
                    "id": question["id"],
                    "answer": "" if failed else "FINAL: 1",
                    "error": "boom" if failed else "",
                }
            )

    monkeypatch.setattr(ask, "run_model", fake_run_model)
    out = _write_rows(
        tmp_path / "answers.jsonl",
        [{"id": "Q1", "answer": "FINAL: 1", "error": ""}],
    )
    argv = [
        "--system",
        ask.SYSTEM_WEB_SEARCH,
        "--questions",
        str(_questions(tmp_path)),
        "--out",
        str(out),
    ]
    assert (
        ask.main(
            [
                *argv,
                "--project",
                "my-project",
                "--location",
                "global",
                "--model",
                "some-model",
            ]
        )
        == 0
    )

    summary = json.loads(capsys.readouterr().out)
    assert (
        summary["system"] == ask.SYSTEM_WEB_SEARCH
        and summary["project"] == "my-project"
    )
    assert (summary["asked_now"], summary["stored"], summary["errors"]) == (
        2,
        3,
        1,
    )
    assert seen["environment"] == {
        "GOOGLE_GENAI_USE_VERTEXAI": "True",
        "GOOGLE_CLOUD_PROJECT": "my-project",
        "GOOGLE_CLOUD_LOCATION": "global",
        "GEMINI_MODEL": "some-model",
    }


def test_parser_defaults_follow_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    args = ask.build_parser().parse_args(
        [
            "--system",
            ask.SYSTEM_PLUGIN_AGENT,
            "--questions",
            "q.jsonl",
            "--out",
            "a.jsonl",
        ]
    )
    assert (args.project, args.location, args.model) == (
        "env-project",
        ask.DEFAULT_LOCATION,
        ask.DEFAULT_MODEL,
    )
    assert (args.workers, args.limit, args.timeout) == (
        6,
        0,
        ask.DEFAULT_TIMEOUT_S,
    )
    with pytest.raises(SystemExit):
        ask.build_parser().parse_args(
            [
                "--system",
                "some_other_system",
                "--questions",
                "q.jsonl",
                "--out",
                "a.jsonl",
            ]
        )


def test_plugin_agent_rule1_telemetry_and_nudge_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_run_plugin_agent populates rule1_prose_math_flags and honors guarded FSI_RULE1_NUDGE."""
    from google.adk import runners

    from scripts import agent as agent_module

    class _Ev:
        def __init__(
            self,
            *,
            text: str = "",
            final: bool = False,
            calls: list[str] | None = None,
            responses: list[tuple[str, dict[str, Any]]] | None = None,
            usage: Any = None,
        ) -> None:
            self.content = (
                SimpleNamespace(
                    parts=[SimpleNamespace(text=text, thought=False)]
                )
                if text
                else None
            )
            self._final = final
            self._calls = [SimpleNamespace(name=n) for n in (calls or [])]
            self._responses = [
                SimpleNamespace(name=n, response=r)
                for n, r in (responses or [])
            ]
            self.usage_metadata = usage
            self.partial = False

        def get_function_calls(self) -> list[Any]:
            return self._calls

        def get_function_responses(self) -> list[Any]:
            return self._responses

        def is_final_response(self) -> bool:
            return self._final

    class _FakeRunner:
        calls: ClassVar[list[str]] = []
        mode: str = "nudge"

        def __init__(self, *, agent: Any, app_name: str) -> None:
            self.session_service = self

        async def create_session(self, *, app_name: str, user_id: str) -> Any:
            return SimpleNamespace(id="sess-1")

        async def run_async(
            self, *, user_id: str, session_id: str, new_message: Any
        ) -> Any:
            text = new_message.parts[0].text
            _FakeRunner.calls.append(text)
            if _FakeRunner.mode == "side_effect":
                yield _Ev(
                    calls=["export_reported_workbook"],
                    responses=[
                        (
                            "export_reported_workbook",
                            {"status": "ok", "path": "a.xlsx"},
                        )
                    ],
                )
                yield _Ev(text="Exported; computed 254.45%.", final=True)
                return
            if len(_FakeRunner.calls) == 1:
                yield _Ev(
                    calls=["get_reported_financials"],
                    responses=[
                        (
                            "get_reported_financials",
                            {"status": "ok", "revenue": "60922"},
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_token_count=100,
                        candidates_token_count=10,
                        thoughts_token_count=5,
                        total_token_count=115,
                    ),
                )
                yield _Ev(
                    text="NVIDIA grew 254.45%.",
                    final=True,
                    usage=SimpleNamespace(
                        prompt_token_count=120,
                        candidates_token_count=15,
                        thoughts_token_count=5,
                        total_token_count=140,
                    ),
                )
            else:
                yield _Ev(
                    calls=["compute_decimal"],
                    responses=[
                        (
                            "compute_decimal",
                            {
                                "status": "ok",
                                "results": {"g": {"value": "254.45"}},
                            },
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_token_count=80,
                        candidates_token_count=10,
                        thoughts_token_count=0,
                        total_token_count=90,
                    ),
                )
                yield _Ev(
                    text="FINAL: 254.45%",
                    final=True,
                    usage=SimpleNamespace(
                        prompt_token_count=90,
                        candidates_token_count=10,
                        thoughts_token_count=0,
                        total_token_count=100,
                    ),
                )

    monkeypatch.setattr(runners, "InMemoryRunner", _FakeRunner)
    monkeypatch.setattr(
        agent_module,
        "build_root_agent",
        lambda *a, **kw: SimpleNamespace(name="fake"),
    )
    args = argparse.Namespace(
        system=ask.SYSTEM_PLUGIN_AGENT,
        model="m",
        project="p",
        location="global",
        workers=1,
        timeout=30,
    )

    # 1. Opt-in FSI_RULE1_NUDGE=true runs 1-shot follow-up and sums usage.
    monkeypatch.setenv("FSI_RULE1_NUDGE", "true")
    _FakeRunner.mode = "nudge"
    _FakeRunner.calls.clear()
    out = tmp_path / "nudge.jsonl"
    asyncio.run(
        ask._run_plugin_agent(
            args, [{"id": "H08", "prompt": "NVDA growth?"}], ask.Sink(out)
        )
    )
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["answer"] == "FINAL: 254.45%"
    assert row["rule1_nudged"] is True
    assert row["rule1_prose_math_flags"] == []
    assert row["tool_calls"] == ["get_reported_financials", "compute_decimal"]
    assert row["usage"]["total_token_count"] == 445
    assert len(_FakeRunner.calls) == 2

    # 2. Side-effect tool suppresses nudge even with FSI_RULE1_NUDGE=true.
    _FakeRunner.mode = "side_effect"
    _FakeRunner.calls.clear()
    out_se = tmp_path / "se.jsonl"
    asyncio.run(
        ask._run_plugin_agent(
            args, [{"id": "H08", "prompt": "Export?"}], ask.Sink(out_se)
        )
    )
    row_se = json.loads(out_se.read_text(encoding="utf-8").splitlines()[0])
    assert row_se["rule1_nudged"] is False
    assert row_se["rule1_prose_math_flags"] == ["254.45%"]
    assert len(_FakeRunner.calls) == 1

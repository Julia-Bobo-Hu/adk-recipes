"""Put the questions of the answer key to a system and store its replies. Calls Vertex AI.

Systems:
    closed_book   a Gemini model with no tools
    web_search    the same model with Google Search grounding
    plugin_agent  this skill's ADK agent with its tools, on the bundled data only

Replies are appended to a JSON-lines file as they arrive, and a rerun skips the questions already
answered, so an interrupted run can be resumed. A question that ended in an error is asked again
on the next run. Scoring is a separate, offline step: ``scripts/answer_key.py score``.

Needs Application Default Credentials and a project with Vertex AI enabled. The key
(``scripts/answer_key.py``) needs neither.

Usage (from the skill directory):
    python3 scripts/answer_key_ask.py --system plugin_agent --questions _output/answer_key/questions.jsonl \\
        --out _output/answer_key/plugin_agent.jsonl [--project <project>] [--location global] \\
        [--model gemini-3.8-flash] [--workers 6] [--limit 0]
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import answer_key, llm_retry  # noqa: E402

SYSTEM_CLOSED_BOOK = "closed_book"
SYSTEM_WEB_SEARCH = "web_search"
SYSTEM_PLUGIN_AGENT = "plugin_agent"
SYSTEMS = (SYSTEM_CLOSED_BOOK, SYSTEM_WEB_SEARCH, SYSTEM_PLUGIN_AGENT)
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_LOCATION = "global"
SYSTEM_INSTRUCTION = (
    "You are a financial research assistant. Answer from what the company has reported in its SEC filings. "
    "Keep the answer short and follow the output format the user asks for."
)
ATTEMPTS = 4
BACKOFF_SECONDS = (2, 6, 15)
APP_NAME = "answer_key"
DEFAULT_TIMEOUT_S = 180


def load_pending(
    questions_path: Path, out_path: Path, limit: int
) -> list[dict[str, Any]]:
    """Questions still to ask. Rows of an earlier run that ended in an error are dropped and asked again."""
    questions = answer_key.read_rows(questions_path)
    if limit:
        questions = questions[:limit]
    kept: list[dict[str, Any]] = []
    if out_path.is_file():
        kept = [
            row
            for row in answer_key.read_rows(out_path)
            if not row.get("error")
        ]
        with out_path.open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    done = {row["id"] for row in kept}
    return [question for question in questions if question["id"] not in done]


class Sink:
    """Appends one reply per line; safe to call from several threads."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> None:
        """Append ``row`` as one JSON line."""
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _reply_text(response: Any) -> str:
    candidates = response.candidates or []
    if not candidates or candidates[0].content is None:
        return ""
    return "".join(
        part.text or ""
        for part in (candidates[0].content.parts or [])
        if not getattr(part, "thought", False)
    )


def _search_record(response: Any) -> dict[str, Any]:
    """Which searches the model ran and which sites it was given, when grounding was used."""
    candidates = response.candidates or []
    metadata = (
        getattr(candidates[0], "grounding_metadata", None)
        if candidates
        else None
    )
    if metadata is None:
        return {"queries": [], "sources": 0, "sites": []}
    chunks = getattr(metadata, "grounding_chunks", None) or []
    sites: list[str] = []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        label = (
            (
                getattr(web, "title", None)
                or urlparse(getattr(web, "uri", "") or "").netloc
            )
            if web
            else ""
        )
        if label and label not in sites:
            sites.append(label)
    return {
        "queries": list(getattr(metadata, "web_search_queries", None) or []),
        "sources": len(chunks),
        "sites": sites[:8],
    }


def _usage(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage_metadata", None)
    names = (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "total_token_count",
    )
    return {name: getattr(usage, name, None) for name in names}


def ask_model(
    client: Any,
    model: str,
    prompt: str,
    *,
    search: bool,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """One model call, retried on transient failures. Never raises: a final failure is returned in ``error``.

    Args:
        client: A ``google.genai`` client, or a stand-in with ``models.generate_content``.
        model: Model id.
        prompt: The question, with the final-line rule.
        search: Whether the model may use Google Search grounding.
        timeout_s: Seconds one attempt may take (clamped to 45 s per attempt).
    """
    from google.genai import (
        types,
    )

    attempt_timeout_s = min(timeout_s, 45)
    config = types.GenerateContentConfig(
        temperature=0,
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[types.Tool(google_search=types.GoogleSearch())]
        if search
        else None,
        # In milliseconds. Without it one request that never returns would stall the whole run.
        http_options=types.HttpOptions(
            timeout=attempt_timeout_s * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    stats = llm_retry.RetryStats()
    started = time.monotonic()
    try:
        response, _ = llm_retry.call_with_retry(
            lambda: client.models.generate_content(
                model=model, contents=prompt, config=config
            ),
            max_attempts=ATTEMPTS,
            sleep_fn=time.sleep,
            stats=stats,
            logger_context={"caller": "answer_key_ask", "model": model},
        )
        return {
            "answer": _reply_text(response),
            "latency_s": round(time.monotonic() - started, 2),
            "attempts": stats.retries + 1,
            "usage": _usage(response),
            "search": _search_record(response),
            "error": "",
        }
    except Exception as exc:
        return {
            "answer": "",
            "latency_s": None,
            "attempts": stats.retries + 1,
            "usage": {},
            "search": {},
            "error": f"{type(exc).__name__}: {exc}"[:400],
        }


def run_model(
    args: argparse.Namespace,
    pending: list[dict[str, Any]],
    sink: Sink,
    client: Any | None = None,
) -> None:
    """Ask a bare model, with or without Google Search grounding.

    Args:
        args: Parsed command-line arguments (``system``, ``model``, ``project``, ``location``, ``workers``,
            ``timeout``).
        pending: The questions to ask.
        sink: Where each reply is appended.
        client: Replaces the Vertex AI client, for tests.
    """
    if client is None:
        from google import (
            genai,
        )

        client = genai.Client(
            vertexai=True, project=args.project, location=args.location
        )
    search = args.system == SYSTEM_WEB_SEARCH

    def one(question: dict[str, Any]) -> None:
        row = ask_model(
            client,
            args.model,
            question["prompt"],
            search=search,
            timeout_s=args.timeout,
        )
        sink.write(
            {
                "id": question["id"],
                "system": args.system,
                "model": args.model,
                **row,
            }
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        list(pool.map(one, pending))


async def _run_plugin_agent(
    args: argparse.Namespace, pending: list[dict[str, Any]], sink: Sink
) -> None:
    """Ask this skill's agent, one fresh session per question, on the bundled data only."""
    from google.adk.runners import (
        InMemoryRunner,
    )
    from google.genai import types

    from scripts import agent as agent_module
    from scripts import answer_review, eval_runner

    # Built without the second-model review: the key scores the agent's own final line. Built without the
    # opt-in live-lookup tools: the agent is asked on the bundled data only.
    agent = agent_module.build_root_agent(
        args.model,
        review=False,
        filing_text=False,
        ltm_financials=False,
        market_data=False,
    )
    gate = asyncio.Semaphore(args.workers)

    async def ask(
        question: dict[str, Any], tool_calls: list[str], metrics: dict[str, Any]
    ) -> str:
        """Run the agent on one question in a fresh session; return its final text."""
        runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
        session = await runner.session_service.create_session(
            app_name=APP_NAME, user_id="key"
        )
        tool_results: list[dict[str, Any]] = []

        async def consume_turn(prompt_text: str) -> str:
            turn_answer = ""
            message = types.Content(
                role="user", parts=[types.Part(text=prompt_text)]
            )
            async for event in runner.run_async(
                user_id="key", session_id=session.id, new_message=message
            ):
                tool_calls.extend(
                    call.name for call in event.get_function_calls()
                )
                get_responses = getattr(event, "get_function_responses", None)
                if callable(get_responses):
                    for resp in get_responses():
                        resp_dict = dict(getattr(resp, "response", None) or {})
                        tool_results.append(
                            {
                                "name": getattr(resp, "name", ""),
                                "response": resp_dict,
                            }
                        )
                        metrics["tool_payload_bytes"] += len(
                            json.dumps(
                                resp_dict, ensure_ascii=False, default=str
                            ).encode("utf-8")
                        )
                usage_meta = (
                    None
                    if getattr(event, "partial", False)
                    else getattr(event, "usage_metadata", None)
                )
                if usage_meta is not None:
                    for key in (
                        "prompt_token_count",
                        "candidates_token_count",
                        "thoughts_token_count",
                        "total_token_count",
                    ):
                        metrics["usage"][key] += int(
                            getattr(usage_meta, key, None) or 0
                        )
                if (
                    event.is_final_response()
                    and event.content
                    and event.content.parts
                ):
                    text = "".join(
                        part.text or ""
                        for part in event.content.parts
                        if not getattr(part, "thought", False)
                    )
                    if text.strip() and not answer_review.is_review_note(text):
                        turn_answer = text
            return turn_answer

        answer = await consume_turn(question["prompt"])
        if tool_results:
            flags = answer_review.detect_ungrounded_prose_numbers(
                answer, tool_results, question["prompt"]
            )
            metrics["rule1_prose_math_flags"] = flags
            has_side_effect = any(
                name in answer_review.SIDE_EFFECT_TOOLS for name in tool_calls
            )
            if (
                answer_review.rule1_nudge_enabled()
                and flags
                and not has_side_effect
            ):
                metrics["rule1_nudged"] = True
                prev_answer = answer
                try:
                    nudge_text = answer_review.rule1_nudge_prompt(flags)
                    revised = await consume_turn(nudge_text)
                    if revised.strip():
                        answer = revised
                except Exception:
                    answer = prev_answer
                metrics["rule1_prose_math_flags"] = (
                    answer_review.detect_ungrounded_prose_numbers(
                        answer, tool_results, question["prompt"]
                    )
                )
        return answer

    async def one(question: dict[str, Any]) -> None:
        async with gate:
            started = time.monotonic()
            answer, error = "", ""
            tool_calls: list[str] = []
            metrics: dict[str, Any] = {
                "usage": {
                    "prompt_token_count": 0,
                    "candidates_token_count": 0,
                    "thoughts_token_count": 0,
                    "total_token_count": 0,
                },
                "tool_payload_bytes": 0,
                "rule1_prose_math_flags": [],
                "rule1_nudged": False,
            }
            with llm_retry.scoped_retry_counter() as retry_stats:
                try:
                    answer = await asyncio.wait_for(
                        ask(question, tool_calls, metrics), timeout=args.timeout
                    )
                except TimeoutError:
                    error = f"TimeoutError: no reply within {args.timeout} s"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:400]
                retry_count = retry_stats.retries
            sink.write(
                {
                    "id": question["id"],
                    "system": args.system,
                    "model": args.model,
                    "answer": answer,
                    "latency_s": round(time.monotonic() - started, 2),
                    "tool_calls": tool_calls,
                    "usage": metrics["usage"],
                    "tool_payload_bytes": metrics["tool_payload_bytes"],
                    "retry_count": retry_count,
                    "rule1_prose_math_flags": metrics["rule1_prose_math_flags"],
                    "rule1_nudged": metrics["rule1_nudged"],
                    "error": error,
                }
            )

    # The same switch the skill's evaluation uses: bundled data only, no SEC lookups, no Google Sheet.
    with eval_runner.bundled_data_only():
        await asyncio.gather(*(one(question) for question in pending))


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser."""
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument(
        "--questions",
        required=True,
        help="questions file written by answer_key.py generate",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="answers file (.jsonl); replies are appended",
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        help="default: $GOOGLE_CLOUD_PROJECT",
    )
    parser.add_argument(
        "--location",
        default=os.environ.get("GOOGLE_CLOUD_LOCATION") or DEFAULT_LOCATION,
        help=f"default: $GOOGLE_CLOUD_LOCATION or {DEFAULT_LOCATION}",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
        help=f"default: $GEMINI_MODEL or {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="questions asked at the same time",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="ask only the first N questions; 0 asks all",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help="seconds allowed per question for plugin_agent, and per attempt for a model call (clamped to 45 s per bare-model attempt)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ask every pending question of one system and append the replies to ``--out``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.project:
        parser.error("--project (or GOOGLE_CLOUD_PROJECT) is required")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")

    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    os.environ["GOOGLE_CLOUD_PROJECT"] = args.project
    os.environ["GOOGLE_CLOUD_LOCATION"] = args.location
    os.environ["GEMINI_MODEL"] = args.model

    out = Path(args.out)
    pending = load_pending(Path(args.questions), out, args.limit)
    sink = Sink(out)
    started = time.monotonic()
    if args.system == SYSTEM_PLUGIN_AGENT:
        asyncio.run(_run_plugin_agent(args, pending, sink))
    else:
        run_model(args, pending, sink)
    rows = answer_key.read_rows(out) if out.is_file() else []
    print(
        json.dumps(
            {
                "system": args.system,
                "model": args.model,
                "project": args.project,
                "location": args.location,
                "asked_now": len(pending),
                "stored": len(rows),
                "errors": sum(1 for row in rows if row.get("error")),
                "seconds": round(time.monotonic() - started, 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

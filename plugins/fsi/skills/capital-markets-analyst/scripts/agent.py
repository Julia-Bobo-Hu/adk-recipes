"""ADK agent definition for the Capital Markets Analyst skill.

Exposes ``root_agent`` (and ``app``) for ``adk web`` / ``adk run`` and for
``scripts/eval_runner.py --live``. Importing this module does not contact Google
Cloud: the model is only called when the agent runs. ``google-adk`` is a hard
dependency, so a missing install fails here with an import error rather than
producing a stand-in object.
"""

from __future__ import annotations

from typing import Any

from google.adk import agents, apps

from scripts import answer_review, llm_retry, sec_lookup, tools
from scripts import market_data as market_data_module

# Re-exported from zero-ADK scripts/tools.py so existing imports stay intact.
DEFAULT_GEMINI_MODEL = tools.DEFAULT_GEMINI_MODEL
INSTRUCTION = tools.INSTRUCTION
FILING_TEXT_INSTRUCTION = tools.FILING_TEXT_INSTRUCTION
LTM_INSTRUCTION = tools.LTM_INSTRUCTION
MARKET_DATA_INSTRUCTION = tools.MARKET_DATA_INSTRUCTION


def _rule1_after_model_callback(
    callback_context: Any, llm_response: Any
) -> Any:
    """Observe-only Rule 1 telemetry callback logging ungrounded prose numbers to stderr."""
    if getattr(llm_response, "partial", False):
        return None
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) or []
    if not parts:
        return None
    if any(getattr(part, "function_call", None) is not None for part in parts):
        return None
    text = "".join(
        getattr(part, "text", None) or ""
        for part in parts
        if not getattr(part, "thought", False)
    )
    if not text.strip() or answer_review.is_review_note(text):
        return None

    events: list[Any] = []
    invocation_id = ""
    user_content: Any = None
    get_inv = getattr(callback_context, "get_invocation_context", None)
    if callable(get_inv):
        inv = get_inv()
        session = getattr(inv, "session", None)
        events = list(getattr(session, "events", None) or [])
        invocation_id = str(getattr(inv, "invocation_id", "") or "")
        user_content = getattr(inv, "user_content", None)
    else:
        session = getattr(callback_context, "session", None)
        events = list(getattr(session, "events", None) or [])
        invocation_id = str(
            getattr(callback_context, "invocation_id", "") or ""
        )
        user_content = getattr(callback_context, "user_content", None)

    question = "".join(
        getattr(p, "text", None) or ""
        for p in (getattr(user_content, "parts", None) or [])
    )
    current_results: list[dict[str, Any]] = []
    prior_results: list[dict[str, Any]] = []
    for event in events:
        if getattr(event, "author", None) == "user":
            continue
        get_resps = getattr(event, "get_function_responses", None)
        if not callable(get_resps):
            continue
        bucket = (
            current_results
            if invocation_id
            and getattr(event, "invocation_id", None) == invocation_id
            else prior_results
        )
        for resp in get_resps() or []:
            bucket.append(
                {
                    "name": getattr(resp, "name", ""),
                    "response": dict(getattr(resp, "response", None) or {}),
                }
            )
    tool_results = [*prior_results, *current_results]
    if not tool_results:
        return None

    flags = answer_review.detect_ungrounded_prose_numbers(
        text, tool_results, question
    )
    if flags:
        llm_retry.log_event(
            "rule1_prose_math",
            level="WARNING",
            invocation_id=invocation_id,
            flag_count=len(flags),
            flags=flags[:12],
        )
    return None


def build_root_agent(
    model: Any | None = None,
    *,
    review: bool | None = None,
    reviewer: answer_review.AnswerReviewer | None = None,
    filing_text: bool | None = None,
    ltm_financials: bool | None = None,
    market_data: bool | None = None,
) -> agents.LlmAgent:
    """Build the analyst agent.

    Args:
        model: Model id or ADK ``BaseLlm`` instance. Defaults to ``GEMINI_MODEL`` from the
            environment, then ``DEFAULT_GEMINI_MODEL``.
        review: Whether a second model reviews the figures and statements of each answer
            that used a tool and appends its note under the answer. ``None`` follows ``FSI_ANSWER_REVIEW``
            at each turn (on unless set to false), ``True`` always reviews, ``False``
            builds the agent without the review; the evaluation does that, because it
            runs the same review as a gate.
        reviewer: Replaces the Gemini reviewer, for tests.
        filing_text: Whether the agent also gets the two tools that read filing text from SEC
            EDGAR (``tools.FILING_TEXT_TOOLS``). ``None`` follows ``FSI_SEC_LIVE_LOOKUP``.
        ltm_financials: Whether the agent also gets ``get_ltm_financials`` (``tools.LTM_TOOLS``).
            ``None`` follows ``FSI_SEC_LIVE_LOOKUP``.
        market_data: Whether the agent also gets ``get_market_move`` (``tools.MARKET_DATA_TOOLS``).
            ``None`` follows ``FSI_MARKET_LIVE_LOOKUP``.
    """
    callback = (
        None
        if review is False
        else answer_review.make_review_callback(reviewer, always=review is True)
    )
    with_filing_text = (
        sec_lookup.live_lookup_enabled() if filing_text is None else filing_text
    )
    with_ltm = (
        sec_lookup.live_lookup_enabled()
        if ltm_financials is None
        else ltm_financials
    )
    with_market_data = (
        market_data_module.live_lookup_enabled()
        if market_data is None
        else market_data
    )
    instruction = (
        INSTRUCTION
        + (FILING_TEXT_INSTRUCTION if with_filing_text else "")
        + (LTM_INSTRUCTION if with_ltm else "")
        + (MARKET_DATA_INSTRUCTION if with_market_data else "")
    )
    agent_tools = [
        *tools.AGENT_TOOLS,
        *(tools.FILING_TEXT_TOOLS if with_filing_text else []),
        *(tools.LTM_TOOLS if with_ltm else []),
        *(tools.MARKET_DATA_TOOLS if with_market_data else []),
    ]
    if model is None or isinstance(model, str):
        resolved_name = tools.resolve_default_model(model)
        resolved_model: Any = llm_retry.make_retrying_gemini(resolved_name)
    else:
        resolved_model = model
    return agents.LlmAgent(
        name="fsi_capital_markets_analyst",
        model=resolved_model,
        instruction=instruction,
        tools=agent_tools,
        after_model_callback=_rule1_after_model_callback,
        after_agent_callback=callback,
    )


root_agent = build_root_agent()

# `adk web` names the app after the directory that holds this module ("scripts"); the App
# name has to match or session creation fails.
app = apps.App(root_agent=root_agent, name="scripts")

"""Second-model review of an answer: its figures, and its statements that have no source.

After the analyst agent has answered, a second model is given the user's question, the
tool calls, the full tool outputs and the answer. It reports every number it cannot find
in the tool outputs or the question, and every number attached to the wrong company,
metric or period. It also lists every statement of fact about a named company (its
business, an event, the reason for a change in its results, a plan, a risk) that neither
the tool outputs nor the question support. In the chat the review is appended under the
answer (``make_review_callback``). In the live evaluation the figures are a gate (the
``response_figures_reviewed`` assertion in ``EVAL.yaml``); the statements are listed in
the detail of that check and do not gate.

Two rules hold everywhere. A review that could not run is reported as not run, never as
a pass. And a pass is a model's opinion, not proof: the README gives what the reviewer
caught and missed in the planted-error tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Protocol

from scripts import llm_retry

STATUS_PASS = "pass"  # noqa: S105 - review verdict label, not a password
STATUS_FAIL = "fail"
STATUS_NOT_RUN = "not_run"

REVIEWER_MODEL_ENV = "FSI_REVIEWER_MODEL"
REVIEW_SWITCH_ENV = "FSI_ANSWER_REVIEW"
RULE1_NUDGE_ENV = "FSI_RULE1_NUDGE"
# The model the planted-error test was run with. A reviewer other than the agent's own model is preferable.
DEFAULT_REVIEWER_MODEL = "gemini-3.7-flash"
REVIEW_HEADING = "Second-model review"
MAX_PROBLEMS_SHOWN = 8
SIDE_EFFECT_TOOLS = frozenset(
    {
        "write_scenario_to_sheet",
        "write_reported_figures_to_sheet",
        "export_formula_workbook",
        "export_reported_workbook",
    }
)

REVIEW_SYSTEM = (
    "You review an answer written by a financial analysis assistant. You are given the user's question, "
    "the tool calls the assistant made, the full tool outputs, and the answer. Do two things.\n\n"
    "1. Figures. Check every number in the answer. A number is supported when it appears in the tool "
    "outputs or in the question (rounding, and a change of unit such as millions to billions, are fine) "
    "and it is attached to the right company, metric and period. Numeric arguments passed to tools "
    "(including compute_decimal values and numeric literals inside compute_decimal expressions) are NOT "
    "self-supporting evidence: every non-constant numeric operand passed to a tool must trace back to an "
    "earlier data-tool output or the user's question (standard math and scaling constants such as 0, 1, "
    "2, 100, 1000, and compounding period counts are exempt). If a tool was called with an unsupported "
    "or mistyped operand, report both that operand and any derived figure that depends on it under "
    '"problems". Also report every other number in the answer that is unsupported or attached to the '
    "wrong thing. Do not report a number that is supported.\n\n"
    '2. Statements. Under "unsourced_statements" report every statement of fact about a named company '
    "that neither the tool outputs nor the question support: what its business is, an event, the reason "
    "for a change in its results, a plan, a risk it faces. Copy the statement from the answer word for "
    "word. Do not report a statement that the tool outputs or the question support, even when it is "
    "reworded. Do not report a company's name, ticker or sector, a statement about what the tools or the "
    "data cover, a warning or a note that a tool returned, or a general explanation of a method, an "
    "accounting term or how markets behave that is not about one named company.\n\n"
    'Return verdict "fail" if you report at least one number under "problems", otherwise "pass". '
    "Statements do not change the verdict."
)
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": [STATUS_PASS, STATUS_FAIL]},
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["number", "reason"],
            },
        },
        "unsourced_statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["statement", "reason"],
            },
        },
    },
    "required": ["verdict", "problems", "unsourced_statements"],
}

_EMPHASIS_RE = re.compile(r"[*_`]+")
_OFF = ("0", "false", "no", "off")
_ON = ("1", "true", "yes", "on")

# Precompiled regexes for deterministic Rule 1 prose-math detection.
_URL_RE = re.compile(r"https?://[^\s\)\]>]+", re.IGNORECASE)
_ACCESSION_RE = re.compile(r"\b\d{8,10}-\d{2}-\d{6}\b|\b\d{18}\b")
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)?\b"
)
_WRITTEN_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{4}\b",
    re.IGNORECASE,
)
_CIK_RE = re.compile(r"\bCIK\s*[:#]?\s*\d{4,10}\b|\b0\d{9}\b", re.IGNORECASE)
_HEX_HASH_RE = re.compile(
    r"\b(?=[0-9a-fA-F]{12,64}\b)(?=.*[a-fA-F])(?=.*\d)[0-9a-fA-F]+\b"
)
_FY_RANGE_RE = re.compile(
    r"\bFY\s*\d{2,4}(?:\s*[-\u2013/]\s*(?:FY)?\d{2,4})?\b", re.IGNORECASE
)
_QUARTER_RE = re.compile(r"\bQ[1-4](?:\s*(?:FY)?\d{2,4})?\b", re.IGNORECASE)
_FORM_RE = re.compile(
    r"\b(?:Form\s+)?(?:10-K(?:/A)?|10-KT|10-Q(?:/A)?|8-K(?:/A)?|20-F|S-[13]|DEF\s*14A)\b",
    re.IGNORECASE,
)
_LABEL_NUM_RE = re.compile(
    r"\b(?:Item|Rule|Note|ASC|ASU|Part|Section|Exhibit|Table|Tier|Hop|Order|Step|Case)\s+\d+[A-Za-z]?(?:-\d+)?\b",
    re.IGNORECASE,
)
_INDEX_NAME_RE = re.compile(
    r"\b(?:S&P\s*500|Fortune\s*500|Russell\s*\d{3,4}|G20)\b", re.IGNORECASE
)
_ORDINAL_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
_LIST_MARKER_RE = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
_IDENT_WITH_DIGIT_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*\b"
)
_MASK_RE = re.compile(
    "|".join(
        [
            _URL_RE.pattern,
            _ACCESSION_RE.pattern,
            _ISO_TIMESTAMP_RE.pattern,
            _WRITTEN_DATE_RE.pattern,
            _CIK_RE.pattern,
            _HEX_HASH_RE.pattern,
            _FY_RANGE_RE.pattern,
            _QUARTER_RE.pattern,
            _FORM_RE.pattern,
            _LABEL_NUM_RE.pattern,
            _INDEX_NAME_RE.pattern,
            _ORDINAL_RE.pattern,
            _LIST_MARKER_RE.pattern,
            _IDENT_WITH_DIGIT_RE.pattern,
        ]
    ),
    re.IGNORECASE | re.MULTILINE,
)

_HAS_DIGIT_RE = re.compile(r"\d")
_PROSE_TOKEN_RE = re.compile(
    r"(?:"
    r"(?P<acct_open>\(\s*)(?P<acct_curr>\$)(?P<acct_num>\d{1,3}(?:,\d{3})+|\d+)(?P<acct_frac>\.\d+)?"
    r"(?P<acct_scale>\s*(?:trillions?|billions?|millions?|thousands?)|[KMBT](?![A-Za-z]))?\s*\)"
    r"|"
    r"(?<![A-Za-z0-9_.])"
    r"(?:"
    r"(?P<sign_pre>[+-])?\s*(?P<curr_pre>\$|USD\s+)(?P<sign_mid>[+-])?"
    r"|"
    r"(?P<sign_bare>[+-])?"
    r")"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
    r"(?:"
    r"(?P<pct>\s*%(?!\w)|\s+percent\b|\s+percentage\s+points?\b|\s+pp\b)"
    r"|(?P<bps>\s*bps?\b|\s+basis\s+points?\b)"
    r"|(?P<mult>x\b)"
    r"|(?P<scale>\s+(?:trillions?|billions?|millions?|thousands?)\b|[KMBT](?![A-Za-z]))"
    r")?"
    r"(?![A-Za-z0-9_])"
    r")",
    re.IGNORECASE,
)

_SCALE_TO_MULT: dict[str, tuple[str, Decimal]] = {
    "k": ("K", Decimal("1000")),
    "thousand": ("K", Decimal("1000")),
    "thousands": ("K", Decimal("1000")),
    "m": ("M", Decimal("1000000")),
    "million": ("M", Decimal("1000000")),
    "millions": ("M", Decimal("1000000")),
    "b": ("B", Decimal("1000000000")),
    "billion": ("B", Decimal("1000000000")),
    "billions": ("B", Decimal("1000000000")),
    "t": ("T", Decimal("1000000000000")),
    "trillion": ("T", Decimal("1000000000000")),
    "trillions": ("T", Decimal("1000000000000")),
}

_METADATA_KEYS = frozenset(
    {
        "cik",
        "accession_number",
        "excerpt_sha256",
        "facts_sha256",
        "filing_doc_id",
        "url",
        "source_url",
        "sheet_url",
        "comparison_tab_url",
        "retrieved_at_utc",
        "sha256",
        "doc_id",
        "path",
        "period_start",
        "period_end",
        "as_of",
        "filing_date",
        "fiscal_year",
    }
)
_ZERO_WORD_RE = re.compile(
    r"\b(?:unchanged|zero|flat|no\s+change)\b", re.IGNORECASE
)
_DOWN_WORD_RE = re.compile(
    r"\b(?:cut|cuts|fall|falls|fell|drop|drops|dropped|decline|declines|declined|decrease|decreases|decreased|lower|down|negative)\b",
    re.IGNORECASE,
)
_ONE_MILLION = Decimal("1000000")
_ONE_HUNDRED = Decimal("100")
_TEN_THOUSAND = Decimal("10000")


@dataclass(frozen=True)
class Review:
    """Outcome of one review.

    ``status`` is about the figures: ``pass``, ``fail`` with the figures at fault, or
    ``not_run`` with the reason. ``unsourced`` lists the statements about a company for
    which the reviewer found no source; it never changes the status.
    """

    status: str
    model: str
    problems: tuple[dict[str, str], ...] = ()
    detail: str = ""
    unsourced: tuple[dict[str, str], ...] = ()
    usage: dict[str, int | None] = field(default_factory=dict, hash=False)
    retry_count: int = 0


class AnswerReviewer(Protocol):
    """Reviews the figures and statements of one answer against the tool outputs of the same turn."""

    model_name: str

    def review(
        self,
        *,
        question: str,
        tool_calls: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
        answer: str,
    ) -> Review:
        """Return the review. Must not raise: a failure to review is ``not_run``."""


def review_enabled() -> bool:
    """True unless ``FSI_ANSWER_REVIEW`` switches the chat-time review off."""
    return os.environ.get(REVIEW_SWITCH_ENV, "").strip().lower() not in _OFF


def rule1_nudge_enabled() -> bool:
    """True only when ``FSI_RULE1_NUDGE`` explicitly opts into the 1-shot runner follow-up turn."""
    return os.environ.get(RULE1_NUDGE_ENV, "").strip().lower() in _ON


def rule1_nudge_prompt(flagged_tokens: Sequence[str]) -> str:
    """Deterministic corrective follow-up prompt listing ungrounded prose numbers for ``compute_decimal``."""
    shown = ", ".join(str(tok) for tok in list(flagged_tokens)[:12])
    return (
        f"Your previous answer contained numeric figure(s) not returned directly by a tool: {shown}. "
        "Under Rule 1, never do arithmetic or unit conversions in prose. Call compute_decimal "
        "(using reported(), col(), fact(), or explicit values from earlier tool outputs) to compute "
        "every derived figure, or remove any ungrounded figure, and return a corrected final answer "
        "preserving all required citations and warnings."
    )


@dataclass(frozen=True)
class _ParsedToken:
    raw: str
    value: Decimal
    decimals: int
    kind: str  # "plain", "x", "pct", "bps", "currency", "currency_scaled", "scaled"
    scale_label: str  # "", "K", "M", "B", "T"
    scale_mult: Decimal | None
    explicit_negative: bool
    explicit_positive: bool


def _mask_non_numeric_spans(text: str) -> str:
    """Replace URLs, dates, accession numbers, CIKs, hashes, labels, and ordinals with spaces."""
    return _MASK_RE.sub(" ", text)


def _extract_prose_tokens(
    text: str, *, apply_prose_exclusions: bool
) -> list[_ParsedToken]:
    masked = _mask_non_numeric_spans(_plain(text))
    tokens: list[_ParsedToken] = []
    for match in _PROSE_TOKEN_RE.finditer(masked):
        raw = match.group(0).strip()
        if match.group("acct_open"):
            num_str = match.group("acct_num").replace(",", "")
            frac_str = match.group("acct_frac") or ""
            scale_raw = (match.group("acct_scale") or "").strip().lower()
            explicit_negative = True
            explicit_positive = False
            is_currency = True
            pct_hit = False
            bps_hit = False
            mult_hit = False
        else:
            num_str = match.group("num").replace(",", "")
            frac_str = match.group("frac") or ""
            sign_raw = (
                match.group("sign_pre")
                or match.group("sign_mid")
                or match.group("sign_bare")
                or ""
            )
            explicit_negative = sign_raw == "-"
            explicit_positive = sign_raw == "+"
            is_currency = bool(match.group("curr_pre"))
            pct_hit = bool(match.group("pct"))
            bps_hit = bool(match.group("bps"))
            mult_hit = bool(match.group("mult"))
            scale_raw = (match.group("scale") or "").strip().lower()

        digits = f"{num_str}{frac_str}"
        try:
            magnitude = Decimal(digits)
        except InvalidOperation:
            continue
        if not magnitude.is_finite():
            continue
        value = -magnitude if explicit_negative else magnitude
        decimals = len(frac_str) - 1 if frac_str else 0

        scale_label = ""
        scale_mult: Decimal | None = None
        if scale_raw and scale_raw in _SCALE_TO_MULT:
            scale_label, scale_mult = _SCALE_TO_MULT[scale_raw]

        if pct_hit:
            kind = "pct"
        elif bps_hit:
            kind = "bps"
        elif mult_hit:
            kind = "x"
        elif is_currency and scale_mult is not None:
            kind = "currency_scaled"
        elif is_currency:
            kind = "currency"
        elif scale_mult is not None:
            kind = "scaled"
        else:
            kind = "plain"

        if apply_prose_exclusions and kind == "plain" and decimals == 0:
            # Exclude standalone calendar years (2000-2035) and small bare integers (0-30).
            if (
                not explicit_negative
                and not explicit_positive
                and (0 <= magnitude <= 30 or 2000 <= magnitude <= 2035)
            ):
                continue
        tokens.append(
            _ParsedToken(
                raw=raw,
                value=value,
                decimals=decimals,
                kind=kind,
                scale_label=scale_label,
                scale_mult=scale_mult,
                explicit_negative=explicit_negative,
                explicit_positive=explicit_positive,
            )
        )
    return tokens


def _harvest_free_text(
    text: str,
    grounded_scalars: set[Decimal],
    verbatim_scaled: set[tuple[Decimal, str, str]],
    *,
    is_question: bool = False,
) -> None:
    """Harvest numeric literals from free-text excerpts and questions without converting units."""
    if is_question and _ZERO_WORD_RE.search(text):
        grounded_scalars.add(Decimal("0"))
    if not _HAS_DIGIT_RE.search(text):
        return
    has_down_word = is_question and bool(_DOWN_WORD_RE.search(text))
    for tok in _extract_prose_tokens(text, apply_prose_exclusions=False):
        verbatim_scaled.add((tok.value, tok.kind, tok.scale_label))
        if tok.kind in ("plain", "x", "pct", "bps", "currency"):
            grounded_scalars.add(tok.value)
            if has_down_word and tok.kind in ("bps", "pct") and tok.value > 0:
                grounded_scalars.add(-tok.value)
                verbatim_scaled.add((-tok.value, tok.kind, tok.scale_label))
        elif (
            tok.kind in ("currency_scaled", "scaled") and tok.scale_label == "M"
        ):
            # Amounts already stated in millions match USD-millions structured scale directly.
            grounded_scalars.add(tok.value)


def _harvest_object(
    obj: Any,
    grounded_scalars: set[Decimal],
    verbatim_scaled: set[tuple[Decimal, str, str]],
) -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        grounded_scalars.add(Decimal(obj))
        return
    if isinstance(obj, float):
        try:
            d = Decimal(str(obj))
        except InvalidOperation:
            return
        if d.is_finite():
            grounded_scalars.add(d)
        return
    if isinstance(obj, Decimal):
        if obj.is_finite():
            grounded_scalars.add(obj)
        return
    if isinstance(obj, str):
        stripped = obj.strip()
        if not stripped or not _HAS_DIGIT_RE.search(stripped):
            return
        compact = stripped.replace(",", "")
        try:
            d = Decimal(compact)
            if d.is_finite():
                grounded_scalars.add(d)
                return
        except InvalidOperation:
            pass
        _harvest_free_text(stripped, grounded_scalars, verbatim_scaled)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _METADATA_KEYS:
                continue
            _harvest_object(v, grounded_scalars, verbatim_scaled)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _harvest_object(item, grounded_scalars, verbatim_scaled)


def _matches_quantized(
    candidate: Decimal,
    target: Decimal,
    quant: Decimal,
    *,
    require_sign: bool,
    want_positive: bool,
) -> bool:
    if require_sign:
        comp = candidate
    elif want_positive:
        if candidate < 0:
            return False
        comp = candidate
    else:
        comp = abs(candidate)
    try:
        if comp.quantize(quant, rounding=ROUND_HALF_UP) == target:
            return True
        if comp.quantize(quant, rounding=ROUND_HALF_EVEN) == target:
            return True
    except InvalidOperation:
        return False
    return False


def _token_is_grounded(
    tok: _ParsedToken,
    grounded_scalars: set[Decimal],
    grounded_abs: set[Decimal],
    verbatim_scaled: set[tuple[Decimal, str, str]],
) -> bool:
    target = tok.value
    require_sign = tok.explicit_negative
    want_pos = tok.explicit_positive

    # O(1) exact fast path before quantization scan.
    if tok.kind in ("plain", "x", "pct", "bps", "currency"):
        if require_sign:
            if target in grounded_scalars:
                return True
        elif want_pos:
            if target >= 0 and target in grounded_scalars:
                return True
        elif target in grounded_abs:
            return True
    elif tok.kind in ("currency_scaled", "scaled") and tok.scale_label == "M":
        if (require_sign and target in grounded_scalars) or (
            not require_sign and not want_pos and target in grounded_abs
        ):
            return True
    if (target, tok.kind, tok.scale_label) in verbatim_scaled:
        return True

    quant = Decimal(1).scaleb(-tok.decimals)

    # Direct match against verbatim excerpts/question tokens of the same scale/kind (protects Rule 18 quotes).
    for v_val, v_kind, v_scale in verbatim_scaled:
        same_unit = (tok.scale_label == v_scale) and (
            tok.kind == v_kind
            or (
                tok.kind in ("currency_scaled", "scaled")
                and v_kind in ("currency_scaled", "scaled")
            )
            or (
                tok.kind in ("plain", "currency", "x")
                and v_kind in ("plain", "currency", "x")
            )
        )
        if same_unit and _matches_quantized(
            v_val,
            target,
            quant,
            require_sign=require_sign,
            want_positive=want_pos,
        ):
            return True

    # Unit-scale-aware matching against structured tool scalars (convert grounded g into prose unit before quantizing).
    for g in grounded_scalars:
        candidates: tuple[Decimal, ...]
        if tok.kind in ("plain", "x"):
            candidates = (g,)
        elif tok.kind == "pct":
            candidates = (g, g * _ONE_HUNDRED)
        elif tok.kind == "bps":
            candidates = (g, g * _TEN_THOUSAND)
        elif tok.kind == "currency":
            candidates = (g, g * _ONE_MILLION)
        elif (
            tok.kind in ("currency_scaled", "scaled")
            and tok.scale_mult is not None
        ):
            candidates = (g * _ONE_MILLION / tok.scale_mult, g / tok.scale_mult)
        else:
            candidates = (g,)
        for cand in candidates:
            if _matches_quantized(
                cand,
                target,
                quant,
                require_sign=require_sign,
                want_positive=want_pos,
            ):
                return True
    return False


def detect_ungrounded_prose_numbers(
    answer: str,
    tool_results: Sequence[Mapping[str, Any]],
    question: str,
) -> list[str]:
    """Return deduplicated prose numeric tokens not grounded in ``tool_results`` or ``question``.

    Pure deterministic check (target ``< 5 ms``) converting grounded values into each prose
    token's unit scale prior to rounding under ``ROUND_HALF_UP`` or ``ROUND_HALF_EVEN``.
    """
    if not answer or not answer.strip():
        return []
    grounded_scalars: set[Decimal] = set()
    verbatim_scaled: set[tuple[Decimal, str, str]] = set()

    if question:
        _harvest_free_text(
            question, grounded_scalars, verbatim_scaled, is_question=True
        )
    for entry in tool_results:
        if not isinstance(entry, Mapping):
            continue
        resp = entry.get("response") if "response" in entry else entry
        if not isinstance(resp, Mapping) or resp.get("status") == "error":
            continue
        _harvest_object(resp, grounded_scalars, verbatim_scaled)

    grounded_abs = {abs(g) for g in grounded_scalars}
    flagged: list[str] = []
    seen: set[str] = set()
    for tok in _extract_prose_tokens(answer, apply_prose_exclusions=True):
        if _token_is_grounded(
            tok, grounded_scalars, grounded_abs, verbatim_scaled
        ):
            continue
        if tok.raw not in seen:
            seen.add(tok.raw)
            flagged.append(tok.raw)
    return flagged


def _plain(text: str) -> str:
    """The answer without Markdown emphasis, so that a bold marker is not read as part of a number."""
    cleaned = _EMPHASIS_RE.sub("", text).replace("{,}", ",")
    for dash in ("\u2212", "\u2013", "\u2014"):
        cleaned = cleaned.replace(dash, "-")
    return cleaned


def _unwrapped(args: dict[str, Any]) -> dict[str, Any]:
    """ADK wraps a tool's single parameter object in ``{"params": {...}}``."""
    inner = args.get("params") if isinstance(args, dict) else None
    return inner if isinstance(inner, dict) else args


def review_request(
    question: str,
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    answer: str,
) -> str:
    """The text the reviewer reads: question, tool calls, full tool outputs, answer."""
    calls = [
        {"tool": call["name"], "args": _unwrapped(call.get("args") or {})}
        for call in tool_calls
    ]
    results = [
        {"tool": result["name"], "result": result.get("response")}
        for result in tool_results
    ]
    return (
        f"QUESTION:\n{question}\n\n"
        f"TOOL CALLS:\n{json.dumps(calls, ensure_ascii=False, default=str)}\n\n"
        f"TOOL OUTPUTS (JSON):\n{json.dumps(results, ensure_ascii=False, default=str)}\n\n"
        f"ANSWER:\n{_plain(answer)}"
    )


class GeminiAnswerReviewer:
    """Reviewer: one structured-output Gemini call per answer through ``google-genai`` on Vertex AI."""

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        *,
        timeout_s: float = 30.0,
    ) -> None:
        self.model_name = (
            model
            or os.environ.get(REVIEWER_MODEL_ENV, "").strip()
            or DEFAULT_REVIEWER_MODEL
        )
        self._client = client
        self.timeout_s = float(timeout_s)

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                vertexai=True,
                project=os.environ.get("GOOGLE_CLOUD_PROJECT") or None,
                location=os.environ.get("GOOGLE_CLOUD_LOCATION") or None,
            )
        return self._client

    def review(
        self,
        *,
        question: str,
        tool_calls: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
        answer: str,
    ) -> Review:
        """Ask the model for a verdict. Any failure, including malformed output, is ``not_run``."""
        stats = llm_retry.RetryStats()
        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                system_instruction=REVIEW_SYSTEM,
                response_mime_type="application/json",
                response_json_schema=REVIEW_SCHEMA,
                temperature=0.0,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_s * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            payload = review_request(question, tool_calls, tool_results, answer)
            result, _ = llm_retry.call_with_retry(
                lambda: self._get_client().models.generate_content(
                    model=self.model_name,
                    contents=payload,
                    config=config,
                ),
                max_attempts=2,
                max_timeout_attempts=2,
                max_total_sleep_s=3.0,
                stats=stats,
                logger_context={
                    "caller": "answer_reviewer",
                    "model": self.model_name,
                },
            )
            usage_meta = getattr(result, "usage_metadata", None)
            usage: dict[str, int | None] = {}
            if usage_meta is not None:
                for key in (
                    "prompt_token_count",
                    "candidates_token_count",
                    "thoughts_token_count",
                    "total_token_count",
                ):
                    usage[key] = getattr(usage_meta, key, None)
            parsed = json.loads(result.text or "")
            verdict = parsed["verdict"]
            problems = tuple(
                {
                    "number": str(problem["number"]),
                    "reason": str(problem["reason"]),
                }
                for problem in parsed["problems"]
            )
            # A reply without the statements list did not review the statements, so it is not read as a review.
            unsourced = tuple(
                {
                    "statement": str(item["statement"]),
                    "reason": str(item["reason"]),
                }
                for item in parsed["unsourced_statements"]
            )
            if verdict not in (STATUS_PASS, STATUS_FAIL):
                raise ValueError(f"unknown verdict {verdict!r}")
        except Exception as exc:
            return Review(
                STATUS_NOT_RUN,
                self.model_name,
                detail=f"{type(exc).__name__}: {exc}"[:300],
                retry_count=stats.retries,
            )
        # A listed problem always fails the review, whatever verdict came with it.
        status = (
            STATUS_FAIL if problems or verdict == STATUS_FAIL else STATUS_PASS
        )
        return Review(
            status,
            self.model_name,
            problems,
            unsourced=unsourced,
            usage=usage,
            retry_count=stats.retries,
        )


def _unsourced_lines(review: Review) -> list[str]:
    """The part of the note that lists the statements without a source; empty when there are none."""
    if not review.unsourced:
        return []
    lines = [
        f"{len(review.unsourced)} statement(s) about a company in the answer above have no source in the "
        "tool output. Read them as the model's own background, not as filing content."
    ]
    for item in review.unsourced[:MAX_PROBLEMS_SHOWN]:
        lines.append(f"- {item['statement']} ({item['reason']})")
    if len(review.unsourced) > MAX_PROBLEMS_SHOWN:
        lines.append(f"- and {len(review.unsourced) - MAX_PROBLEMS_SHOWN} more")
    return lines


def format_review(review: Review) -> str:
    """The note shown under an answer in the chat."""
    if review.status == STATUS_NOT_RUN:
        return (
            f"**{REVIEW_HEADING} did not run** ({review.detail or 'no reason given'}). "
            "The figures and statements in the answer above were not reviewed."
        )
    caveat = "This is a second model's check, not a guarantee."
    statements = _unsourced_lines(review)
    if review.status == STATUS_PASS:
        figures = (
            f"**{REVIEW_HEADING} ({review.model}):** no figure in the answer above was found to differ from "
            "the tool output"
        )
        if not statements:
            return f"{figures}, and no statement about a company was found without a source in it. {caveat}"
        return "\n".join(
            [f"{figures}. {statements[0]}", *statements[1:], "", caveat]
        )
    lines = [
        f"**{REVIEW_HEADING} ({review.model}):** {len(review.problems) or 'some'} figure(s) in the answer "
        "above could not be matched to the tool output. Check them before use."
    ]
    for problem in review.problems[:MAX_PROBLEMS_SHOWN]:
        lines.append(f"- `{problem['number']}`: {problem['reason']}")
    if len(review.problems) > MAX_PROBLEMS_SHOWN:
        lines.append(f"- and {len(review.problems) - MAX_PROBLEMS_SHOWN} more")
    if statements:
        lines.extend(["", *statements])
    return "\n".join(lines)


def is_review_note(text: str) -> bool:
    """True for the note the chat-time review appends, so that nothing mistakes it for the answer."""
    return text.lstrip().startswith(f"**{REVIEW_HEADING}")


def turn_from_events(
    events: list[Any], invocation_id: str, user_content: Any
) -> dict[str, Any]:
    """Collect one turn from ADK session events: the question, tool calls, tool results and the answer."""
    question = "".join(
        part.text or "" for part in (getattr(user_content, "parts", None) or [])
    )
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    answer = ""
    for event in events:
        if event.invocation_id != invocation_id or event.author == "user":
            continue
        for call in event.get_function_calls():
            tool_calls.append(
                {"name": call.name, "args": dict(call.args or {})}
            )
        for result in event.get_function_responses():
            tool_results.append(
                {"name": result.name, "response": dict(result.response or {})}
            )
        if event.partial or not event.content or not event.content.parts:
            continue
        text = "".join(
            part.text or ""
            for part in event.content.parts
            if not getattr(part, "thought", False)
        )
        if text.strip() and not is_review_note(text):
            answer = text
    return {
        "question": question,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "answer": answer,
    }


def make_review_callback(
    reviewer: AnswerReviewer | None = None, *, always: bool = False
) -> Callable[[Any], Awaitable[Any]]:
    """Build the ADK after-agent callback that appends a review under an answer that used a tool.

    Args:
        reviewer: The reviewer to use; a ``GeminiAnswerReviewer`` is created on first use otherwise.
        always: Review even when ``FSI_ANSWER_REVIEW`` switches the review off.
    """
    state: dict[str, AnswerReviewer | None] = {"reviewer": reviewer}

    async def review_after_answer(context: Any) -> Any:
        if not always and not review_enabled():
            return None
        invocation = context.get_invocation_context()
        turn = turn_from_events(
            invocation.session.events,
            invocation.invocation_id,
            invocation.user_content,
        )
        # Without a tool result there is nothing to compare the answer with (a refusal, a clarification).
        if not turn["tool_results"] or not turn["answer"].strip():
            return None
        active_reviewer = state["reviewer"]
        if active_reviewer is None:
            active_reviewer = GeminiAnswerReviewer()
            state["reviewer"] = active_reviewer
        try:
            review = await asyncio.to_thread(
                active_reviewer.review,
                question=turn["question"],
                tool_calls=turn["tool_calls"],
                tool_results=turn["tool_results"],
                answer=turn["answer"],
            )
        except Exception as exc:
            model = str(getattr(active_reviewer, "model_name", "reviewer"))
            review = Review(
                STATUS_NOT_RUN,
                model,
                detail=f"{type(exc).__name__}: {exc}"[:300],
            )
        from google.genai import types

        return types.Content(
            role="model", parts=[types.Part(text=format_review(review))]
        )

    return review_after_answer

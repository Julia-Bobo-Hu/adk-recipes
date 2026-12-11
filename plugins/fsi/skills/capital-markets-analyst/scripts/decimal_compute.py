"""In-process bounded AST Decimal calculator and read-only session-event selector indexer.

Evaluates ordered batches of named financial expressions in a private ``ROUND_HALF_UP``
``Decimal`` context using only Python's standard library. Supports explicit named inputs
(for offline/stateless calls and golden replay) and four read-only semantic selectors
(``reported``, ``col``, ``fact``, ``prev``) indexed from ADK ``session.events`` without
mutating session state.
"""

from __future__ import annotations

import ast
import decimal
import keyword
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

MAX_EXPRESSIONS = 32
MAX_EXPR_LEN = 512
MAX_AST_NODES = 128
MAX_AST_DEPTH = 16
MAX_COLLECTION_LEN = 256
MAX_VALUES = 256
MAX_DECIMAL_STR_LEN = 64
MAX_ABS_EXPONENT = 100
MAX_OUTPUT_CHARS = 128
MAX_RESOLVED_INPUTS = 256
MIN_ROUND_DIGITS = -6
MAX_ROUND_DIGITS = 12

DECIMAL_PREC = 28
DECIMAL_EMAX = 999
DECIMAL_EMIN = -999

PURE_MATH_FUNCTIONS = frozenset(
    {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "count",
        "abs",
        "round",
        "pct_change",
        "cagr",
        "ratio",
        "weighted_avg",
    }
)
SEMANTIC_SELECTORS = frozenset({"reported", "col", "fact", "prev"})
ALLOWLISTED_FUNCTIONS = PURE_MATH_FUNCTIONS | SEMANTIC_SELECTORS

_FY_STR_RE = re.compile(r"^(?:FY)?(\d{4})$", re.IGNORECASE)
_MIN_FY = 1900
_MAX_FY = 2100


class _ComputeError(Exception):
    """Structured domain failure mapped to ``{"status": "error", ...}``."""

    def __init__(
        self, error_code: str, message: str, expression_name: str = ""
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.expression_name = expression_name


@dataclass(frozen=True)
class KeyedSeries:
    """Ticker-keyed Decimal series returned by ``col()`` for sparse-safe alignment."""

    items: tuple[tuple[str, Decimal], ...]
    skipped: tuple[str, ...] = ()
    skip_missing: bool = False
    field: str = ""
    fy: str = "latest"

    @property
    def values(self) -> tuple[Decimal, ...]:
        """Ordered ``Decimal`` values without ticker keys."""
        return tuple(value for _, value in self.items)


def _normalize_zero(value: Decimal) -> Decimal:
    return Decimal("0") if value == 0 else value


def _parse_decimal_strict(
    raw: Any, *, label: str, error_code: str, expression_name: str = ""
) -> Decimal:
    """Parse a finite ``Decimal`` from a string or non-bool numeric value within length bounds."""
    if isinstance(raw, bool) or raw is None:
        raise _ComputeError(
            error_code,
            f"{label} must be a finite decimal number.",
            expression_name,
        )
    if isinstance(raw, Decimal):
        text = str(raw)
        val = raw
    elif isinstance(raw, int):
        text = str(raw)
        if len(text) > MAX_DECIMAL_STR_LEN:
            raise _ComputeError(
                error_code,
                f"{label} exceeds {MAX_DECIMAL_STR_LEN} characters.",
                expression_name,
            )
        val = Decimal(text)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise _ComputeError(
                error_code, f"{label} must be finite.", expression_name
            )
        text = str(raw)
        if len(text) > MAX_DECIMAL_STR_LEN:
            raise _ComputeError(
                error_code,
                f"{label} exceeds {MAX_DECIMAL_STR_LEN} characters.",
                expression_name,
            )
        val = Decimal(text)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text or len(text) > MAX_DECIMAL_STR_LEN:
            raise _ComputeError(
                error_code,
                f"{label} must be a decimal string between 1 and {MAX_DECIMAL_STR_LEN} characters.",
                expression_name,
            )
        try:
            val = Decimal(text)
        except decimal.InvalidOperation as exc:
            raise _ComputeError(
                error_code,
                f"{label} is not a valid decimal number: {raw!r}.",
                expression_name,
            ) from exc
    else:
        raise _ComputeError(
            error_code,
            f"{label} must be a decimal string or number.",
            expression_name,
        )

    if not val.is_finite():
        raise _ComputeError(
            error_code,
            f"{label} must be finite (NaN/Infinity not allowed).",
            expression_name,
        )
    return _normalize_zero(val)


def _fixed_point_char_length(value: Decimal) -> int:
    """Compute exact fixed-point string length without calling ``format(value, 'f')``."""
    val = _normalize_zero(value)
    if val == 0:
        return 1
    normalized = val.normalize()
    sign_len = 1 if normalized.is_signed() else 0
    tup = normalized.as_tuple()
    exp = tup.exponent
    if not isinstance(exp, int):
        return MAX_OUTPUT_CHARS + 1
    ndigits = len(tup.digits)
    adjusted = ndigits - 1 + exp
    if exp >= 0:
        return sign_len + adjusted + 1
    if adjusted >= 0:
        return sign_len + ndigits + 1
    return sign_len + 2 + (-exp)


def _format_exact(value: Decimal, *, expression_name: str = "") -> str:
    """Format a finite ``Decimal`` as fixed-point with trailing fractional zeros stripped."""
    val = _normalize_zero(value)
    if not val.is_finite():
        raise _ComputeError(
            "invalid_expression", "Result is not finite.", expression_name
        )
    if _fixed_point_char_length(val) > MAX_OUTPUT_CHARS:
        raise _ComputeError(
            "invalid_expression",
            f"Formatted output exceeds {MAX_OUTPUT_CHARS} characters.",
            expression_name,
        )
    if val == 0:
        return "0"
    normalized = val.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    if len(text) > MAX_OUTPUT_CHARS:
        raise _ComputeError(
            "invalid_expression",
            f"Formatted output exceeds {MAX_OUTPUT_CHARS} characters.",
            expression_name,
        )
    return text


def _format_rounded(
    value: Decimal, round_digits: int | None, *, expression_name: str = ""
) -> tuple[str, str]:
    """Return ``(display_value, exact_value)`` enforcing ``MAX_OUTPUT_CHARS`` before formatting."""
    exact_str = _format_exact(value, expression_name=expression_name)
    if round_digits is None:
        return exact_str, exact_str
    quant = Decimal(1).scaleb(-round_digits)
    try:
        rounded = value.quantize(quant, rounding=decimal.ROUND_HALF_UP)
    except (decimal.InvalidOperation, decimal.Overflow) as exc:
        raise _ComputeError(
            "invalid_expression", f"Rounding failed: {exc}", expression_name
        ) from exc
    if rounded == 0:
        rounded = (
            Decimal("0").quantize(quant) if round_digits > 0 else Decimal("0")
        )
    if _fixed_point_char_length(rounded) > MAX_OUTPUT_CHARS:
        raise _ComputeError(
            "invalid_expression",
            f"Formatted output exceeds {MAX_OUTPUT_CHARS} characters.",
            expression_name,
        )
    text = format(rounded, "f")
    if round_digits <= 0 and "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", "-0." + "0" * max(round_digits, 0)):
        text = "0" if round_digits <= 0 else "0." + "0" * round_digits
    if len(text) > MAX_OUTPUT_CHARS:
        raise _ComputeError(
            "invalid_expression",
            f"Formatted output exceeds {MAX_OUTPUT_CHARS} characters.",
            expression_name,
        )
    return text, exact_str


def _validate_identifier(
    name: Any, *, label: str, error_code: str, expression_name: str = ""
) -> str:
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or keyword.iskeyword(name)
    ):
        raise _ComputeError(
            error_code,
            f"{label} {name!r} must be a valid non-keyword Python identifier.",
            expression_name,
        )
    if name in ALLOWLISTED_FUNCTIONS:
        raise _ComputeError(
            error_code,
            f"{label} {name!r} collides with a built-in function name.",
            expression_name,
        )
    return name


def _iter_function_responses(event: Any) -> list[tuple[str, dict[str, Any]]]:
    """Extract ``(tool_name, response_dict)`` pairs from an ADK event without mutating it."""
    out: list[tuple[str, dict[str, Any]]] = []
    getter = getattr(event, "get_function_responses", None)
    if callable(getter):
        for resp in getter() or []:
            name = getattr(resp, "name", "")
            payload = getattr(resp, "response", None)
            if isinstance(name, str) and isinstance(payload, Mapping):
                out.append((name, dict(payload)))
        return out
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    for part in parts:
        fr = getattr(part, "function_response", None)
        if fr is not None:
            name = getattr(fr, "name", "")
            payload = getattr(fr, "response", None)
            if isinstance(name, str) and isinstance(payload, Mapping):
                out.append((name, dict(payload)))
    return out


def _index_event_responses(
    responses: Sequence[tuple[str, dict[str, Any]]],
    reported_map: dict[str, dict[int, dict[str, Decimal]]],
    latest_fy_map: dict[str, int],
    facts_map: dict[str, dict[str, Decimal]],
    prev_map: dict[str, Decimal],
    last_tickers_box: list[list[str]],
) -> None:
    """Fold ``status == 'ok'`` responses into the turn index maps (latest write wins)."""
    for tool_name, resp in responses:
        if resp.get("status") != "ok":
            continue
        if tool_name == "get_reported_financials":
            companies = resp.get("companies")
            if not isinstance(companies, list):
                continue
            batch_tickers: list[str] = []
            seen_batch: set[str] = set()
            for comp in companies:
                if not isinstance(comp, Mapping):
                    continue
                raw_ticker = comp.get("ticker")
                if not isinstance(raw_ticker, str) or not raw_ticker.strip():
                    continue
                ticker = raw_ticker.strip().upper()
                if ticker not in seen_batch:
                    seen_batch.add(ticker)
                    batch_tickers.append(ticker)
                fy_entries = comp.get("fiscal_years")
                if not isinstance(fy_entries, list):
                    continue
                ticker_fys = reported_map.setdefault(ticker, {})
                max_fy: int | None = latest_fy_map.get(ticker)
                for fy_entry in fy_entries:
                    if not isinstance(fy_entry, Mapping):
                        continue
                    raw_fy = fy_entry.get("fiscal_year")
                    if isinstance(raw_fy, bool) or not isinstance(raw_fy, int):
                        continue
                    if max_fy is None or raw_fy > max_fy:
                        max_fy = raw_fy
                    fields_for_fy = ticker_fys.setdefault(raw_fy, {})
                    # Check computed first, then reported so reported values always take priority
                    # when a key appears in both.
                    computed = fy_entry.get("computed")
                    if isinstance(computed, Mapping):
                        for field_key, raw_val in computed.items():
                            if raw_val is None or not isinstance(
                                field_key, str
                            ):
                                continue
                            try:
                                fields_for_fy[field_key.strip().lower()] = (
                                    _parse_decimal_strict(
                                        raw_val,
                                        label=field_key,
                                        error_code="invalid_input",
                                    )
                                )
                            except _ComputeError:
                                continue
                    reported = fy_entry.get("reported")
                    if isinstance(reported, Mapping):
                        for field_key, raw_item in reported.items():
                            if not isinstance(field_key, str):
                                continue
                            raw_val = (
                                raw_item.get("value")
                                if isinstance(raw_item, Mapping)
                                else raw_item
                            )
                            if raw_val is None:
                                continue
                            try:
                                fields_for_fy[field_key.strip().lower()] = (
                                    _parse_decimal_strict(
                                        raw_val,
                                        label=field_key,
                                        error_code="invalid_input",
                                    )
                                )
                            except _ComputeError:
                                continue
                if max_fy is not None:
                    latest_fy_map[ticker] = max_fy
            if batch_tickers:
                last_tickers_box[0] = batch_tickers

        elif tool_name == "lookup_statutory_filing_facts":
            single_ticker = resp.get("ticker")
            single_xbrl = resp.get("xbrl")
            if (
                isinstance(single_ticker, str)
                and single_ticker.strip()
                and isinstance(single_xbrl, Mapping)
            ):
                ticker = single_ticker.strip().upper()
                tmap = facts_map.setdefault(ticker, {})
                for metric, raw_val in single_xbrl.items():
                    if raw_val is None or not isinstance(metric, str):
                        continue
                    try:
                        tmap[metric.strip().lower()] = _parse_decimal_strict(
                            raw_val, label=metric, error_code="invalid_input"
                        )
                    except _ComputeError:
                        continue
            companies = resp.get("companies")
            if isinstance(companies, list):
                for comp in companies:
                    if not isinstance(comp, Mapping):
                        continue
                    cticker = comp.get("ticker")
                    cxbrl = comp.get("xbrl")
                    if (
                        isinstance(cticker, str)
                        and cticker.strip()
                        and isinstance(cxbrl, Mapping)
                    ):
                        ticker = cticker.strip().upper()
                        tmap = facts_map.setdefault(ticker, {})
                        for metric, raw_val in cxbrl.items():
                            if raw_val is None or not isinstance(metric, str):
                                continue
                            try:
                                tmap[metric.strip().lower()] = (
                                    _parse_decimal_strict(
                                        raw_val,
                                        label=metric,
                                        error_code="invalid_input",
                                    )
                                )
                            except _ComputeError:
                                continue

        elif tool_name == "compute_decimal":
            results = resp.get("results")
            if isinstance(results, Mapping):
                for expr_name, entry in results.items():
                    if not isinstance(expr_name, str) or not isinstance(
                        entry, Mapping
                    ):
                        continue
                    raw_val = (
                        entry.get("exact")
                        if entry.get("exact") is not None
                        else entry.get("value")
                    )
                    if raw_val is None:
                        continue
                    try:
                        prev_map[expr_name] = _parse_decimal_strict(
                            raw_val, label=expr_name, error_code="invalid_input"
                        )
                    except _ComputeError:
                        continue


def extract_turn_index(
    events: Sequence[Any], invocation_id: str
) -> dict[str, Any]:
    """Build a read-only lookup index from ADK ``session.events`` for semantic selectors.

    Prior ``status == 'ok'`` session events are scanned chronologically first and then
    overlaid with events from ``invocation_id`` so current-turn outputs take precedence
    while follow-up turns (including ``FSI_RULE1_NUDGE``) still resolve prior tool outputs.
    """
    reported_map: dict[str, dict[int, dict[str, Decimal]]] = {}
    latest_fy_map: dict[str, int] = {}
    facts_map: dict[str, dict[str, Decimal]] = {}
    prev_map: dict[str, Decimal] = {}
    last_tickers_box: list[list[str]] = [[]]

    prior_responses: list[tuple[str, dict[str, Any]]] = []
    current_responses: list[tuple[str, dict[str, Any]]] = []
    for event in events:
        responses = _iter_function_responses(event)
        if not responses:
            continue
        if (
            invocation_id
            and getattr(event, "invocation_id", None) == invocation_id
        ):
            current_responses.extend(responses)
        else:
            prior_responses.extend(responses)

    # Prior events chronologically first, then current invocation on top so current invocation wins.
    _index_event_responses(
        prior_responses,
        reported_map,
        latest_fy_map,
        facts_map,
        prev_map,
        last_tickers_box,
    )
    _index_event_responses(
        current_responses,
        reported_map,
        latest_fy_map,
        facts_map,
        prev_map,
        last_tickers_box,
    )

    return {
        "reported": reported_map,
        "latest_fy": latest_fy_map,
        "facts": facts_map,
        "prev": prev_map,
        "last_reported_tickers": list(last_tickers_box[0]),
    }


def _validate_ast(tree: ast.AST, *, expression_name: str) -> None:
    """Validate AST node types, counts, depth, and call allowlist before evaluation."""
    node_count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise _ComputeError(
                "invalid_expression",
                f"Expression exceeds maximum of {MAX_AST_NODES} AST nodes.",
                expression_name,
            )
        if depth > MAX_AST_DEPTH:
            raise _ComputeError(
                "invalid_expression",
                f"Expression exceeds maximum AST depth of {MAX_AST_DEPTH}.",
                expression_name,
            )

        if isinstance(node, ast.Expression):
            walk(node.body, depth + 1)
            return
        if isinstance(node, ast.Constant):
            if node.value is None or isinstance(
                node.value, (bool, int, float, str)
            ):
                return
            raise _ComputeError(
                "invalid_expression",
                f"Unsupported literal type {type(node.value).__name__!r}.",
                expression_name,
            )
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise _ComputeError(
                    "invalid_expression",
                    "Only read-only names are allowed.",
                    expression_name,
                )
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise _ComputeError(
                    "invalid_expression",
                    f"Unsupported unary operator {type(node.op).__name__}.",
                    expression_name,
                )
            walk(node.operand, depth + 1)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
            ):
                raise _ComputeError(
                    "invalid_expression",
                    f"Unsupported binary operator {type(node.op).__name__}.",
                    expression_name,
                )
            walk(node.left, depth + 1)
            walk(node.right, depth + 1)
            return
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > MAX_COLLECTION_LEN:
                raise _ComputeError(
                    "invalid_expression",
                    f"Collection literal exceeds maximum of {MAX_COLLECTION_LEN} items.",
                    expression_name,
                )
            for elt in node.elts:
                walk(elt, depth + 1)
            return
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in ALLOWLISTED_FUNCTIONS
            ):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else type(node.func).__name__
                )
                raise _ComputeError(
                    "invalid_expression",
                    f"Function {func_name!r} is not allowlisted.",
                    expression_name,
                )
            if node.keywords and node.func.id not in SEMANTIC_SELECTORS:
                raise _ComputeError(
                    "invalid_expression",
                    f"Keyword arguments are only allowed on semantic selectors, not {node.func.id!r}.",
                    expression_name,
                )
            for arg in node.args:
                walk(arg, depth + 1)
            for kw in node.keywords:
                if kw.arg is None:
                    raise _ComputeError(
                        "invalid_expression",
                        "**kwargs unpacking is not allowed.",
                        expression_name,
                    )
                walk(kw.value, depth + 1)
            return
        raise _ComputeError(
            "invalid_expression",
            f"Disallowed syntax element {type(node).__name__}.",
            expression_name,
        )

    walk(tree, 1)


def _require_decimal(
    value: Any, *, label: str, expression_name: str
) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise _ComputeError(
            "invalid_expression",
            f"{label} must be a numeric Decimal value.",
            expression_name,
        )
    if not value.is_finite():
        raise _ComputeError(
            "invalid_expression", f"{label} must be finite.", expression_name
        )
    return value


def _parse_fy_arg(
    raw_fy: Any, *, expression_name: str
) -> tuple[int | None, str]:
    """Validate ``fy`` argument; returns ``(int_year_or_None_for_latest, label)``."""
    if isinstance(raw_fy, bool):
        raise _ComputeError(
            "invalid_expression", "fy cannot be a boolean.", expression_name
        )
    if isinstance(raw_fy, str):
        cleaned = raw_fy.strip()
        if cleaned.lower() == "latest":
            return None, "latest"
        match = _FY_STR_RE.match(cleaned)
        if not match:
            raise _ComputeError(
                "invalid_expression",
                f"Invalid fy {raw_fy!r}; use 'latest', an integer year (1900-2100), or 'FY2026'.",
                expression_name,
            )
        year = int(match.group(1))
    elif isinstance(raw_fy, int):
        year = raw_fy
    elif isinstance(raw_fy, Decimal):
        if raw_fy != raw_fy.to_integral_value():
            raise _ComputeError(
                "invalid_expression",
                f"fy must be an integer year, got {raw_fy}.",
                expression_name,
            )
        year = int(raw_fy)
    else:
        raise _ComputeError(
            "invalid_expression",
            f"Invalid fy type {type(raw_fy).__name__}.",
            expression_name,
        )
    if not (_MIN_FY <= year <= _MAX_FY):
        raise _ComputeError(
            "invalid_expression",
            f"fy year {year} out of supported range {_MIN_FY}-{_MAX_FY}.",
            expression_name,
        )
    return year, str(year)


def _extract_decimal_sequence(
    arg: Any, *, label: str, expression_name: str
) -> tuple[Decimal, ...]:
    if isinstance(arg, KeyedSeries):
        return arg.values
    if isinstance(arg, (list, tuple)):
        if len(arg) > MAX_COLLECTION_LEN:
            raise _ComputeError(
                "invalid_expression",
                f"{label} exceeds maximum of {MAX_COLLECTION_LEN} items.",
                expression_name,
            )
        return tuple(
            _require_decimal(item, label=label, expression_name=expression_name)
            for item in arg
        )
    raise _ComputeError(
        "invalid_expression",
        f"{label} must be a sequence of numbers.",
        expression_name,
    )


def _extract_variadic_or_sequence(
    args: list[Any], *, func_name: str, expression_name: str
) -> tuple[Decimal, ...]:
    if not args:
        raise _ComputeError(
            "invalid_expression",
            f"{func_name}() requires at least one argument.",
            expression_name,
        )
    if len(args) == 1 and isinstance(args[0], (list, tuple, KeyedSeries)):
        vals = _extract_decimal_sequence(
            args[0],
            label=f"{func_name}() input",
            expression_name=expression_name,
        )
        if not vals:
            raise _ComputeError(
                "invalid_expression",
                f"{func_name}() cannot operate on an empty sequence.",
                expression_name,
            )
        return vals
    if len(args) > MAX_COLLECTION_LEN:
        raise _ComputeError(
            "invalid_expression",
            f"{func_name}() exceeds maximum of {MAX_COLLECTION_LEN} arguments.",
            expression_name,
        )
    return tuple(
        _require_decimal(
            arg,
            label=f"{func_name}() argument",
            expression_name=expression_name,
        )
        for arg in args
    )


def _bind_selector_args(
    func_name: str,
    param_names: tuple[str, ...],
    defaults: Mapping[str, Any],
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    expression_name: str,
) -> dict[str, Any]:
    if len(args) > len(param_names):
        raise _ComputeError(
            "invalid_expression",
            f"{func_name}() takes at most {len(param_names)} positional argument(s).",
            expression_name,
        )
    bound: dict[str, Any] = {}
    for pname, val in zip(param_names, args, strict=False):
        bound[pname] = val
    for k, val in kwargs.items():
        if k not in param_names:
            raise _ComputeError(
                "invalid_expression",
                f"{func_name}() got unexpected keyword argument {k!r}.",
                expression_name,
            )
        if k in bound:
            raise _ComputeError(
                "invalid_expression",
                f"{func_name}() got multiple values for argument {k!r}.",
                expression_name,
            )
        bound[k] = val
    for pname in param_names:
        if pname not in bound:
            if pname in defaults:
                bound[pname] = defaults[pname]
            else:
                raise _ComputeError(
                    "invalid_expression",
                    f"{func_name}() missing required argument {pname!r}.",
                    expression_name,
                )
    return bound


def evaluate_batch(
    expressions: Sequence[Mapping[str, Any]],
    values: Sequence[Mapping[str, Any]] = (),
    turn_index: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate an ordered batch of named Decimal expressions with hard safety bounds.

    Args:
        expressions: Ordered list of dicts with ``name``, ``expr``, optional ``round_digits``
            (``None`` or int in ``[-6, 12]``), and optional ``unit``.
        values: Optional list of explicit named inputs (each dict with ``name`` and XOR of
            ``value`` string or ``series`` list of strings).
        turn_index: Optional read-only index produced by ``extract_turn_index()`` enabling
            ``reported()``, ``col()``, ``fact()``, and ``prev()`` selectors.

    Returns:
        Structured result dict with ``status == "ok"`` or ``status == "error"``.
    """
    try:
        return _evaluate_batch_inner(expressions, values, turn_index)
    except _ComputeError as exc:
        return {
            "status": "error",
            "error_code": exc.error_code,
            "expression_name": exc.expression_name,
            "message": exc.message,
        }


def _evaluate_batch_inner(
    expressions: Sequence[Mapping[str, Any]],
    values: Sequence[Mapping[str, Any]],
    turn_index: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if (
        not isinstance(expressions, Sequence)
        or isinstance(expressions, (str, bytes))
        or not expressions
    ):
        raise _ComputeError(
            "invalid_input", "expressions must be a non-empty list."
        )
    if len(expressions) > MAX_EXPRESSIONS:
        raise _ComputeError(
            "invalid_input",
            f"At most {MAX_EXPRESSIONS} expressions are allowed per call.",
        )
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise _ComputeError("invalid_input", "values must be a list.")
    if len(values) > MAX_VALUES:
        raise _ComputeError(
            "invalid_input",
            f"At most {MAX_VALUES} named values are allowed per call.",
        )

    env: dict[str, Decimal | list[Decimal]] = {}
    value_names: set[str] = set()
    for item in values:
        if not isinstance(item, Mapping):
            raise _ComputeError(
                "invalid_input", "Each entry in values must be an object."
            )
        vname = _validate_identifier(
            item.get("name"), label="Value name", error_code="invalid_input"
        )
        if vname in value_names:
            raise _ComputeError(
                "invalid_input", f"Duplicate value name {vname!r}."
            )
        raw_val = item.get("value", "")
        raw_series = item.get("series", [])
        if raw_val is None:
            raw_val = ""
        if raw_series is None:
            raw_series = []
        if not isinstance(raw_val, str):
            raise _ComputeError(
                "invalid_input", f"Value {vname!r}.value must be a string."
            )
        if not isinstance(raw_series, Sequence) or isinstance(
            raw_series, (str, bytes)
        ):
            raise _ComputeError(
                "invalid_input",
                f"Value {vname!r}.series must be a list of decimal strings.",
            )
        has_val = bool(raw_val.strip())
        has_series = len(raw_series) > 0
        if has_val == has_series:
            raise _ComputeError(
                "invalid_input",
                f"Value {vname!r} must set exactly one of 'value' or non-empty 'series'.",
            )
        if has_val:
            env[vname] = _parse_decimal_strict(
                raw_val, label=f"Value {vname!r}", error_code="invalid_input"
            )
        else:
            if len(raw_series) > MAX_COLLECTION_LEN:
                raise _ComputeError(
                    "invalid_input",
                    f"Value {vname!r}.series exceeds maximum of {MAX_COLLECTION_LEN} items.",
                )
            parsed_series: list[Decimal] = []
            for idx, elem in enumerate(raw_series):
                if not isinstance(elem, str):
                    raise _ComputeError(
                        "invalid_input",
                        f"Value {vname!r}.series[{idx}] must be a decimal string.",
                    )
                parsed_series.append(
                    _parse_decimal_strict(
                        elem,
                        label=f"Value {vname!r}.series[{idx}]",
                        error_code="invalid_input",
                    )
                )
            env[vname] = parsed_series
        value_names.add(vname)

    resolved_inputs: dict[str, str] = {}
    resolved_inputs_truncated = False
    skipped_references: list[str] = []
    skipped_seen: set[str] = set()

    def record_resolved(key: str, val: Decimal, expr_name: str) -> None:
        nonlocal resolved_inputs_truncated
        if key in resolved_inputs:
            return
        if len(resolved_inputs) >= MAX_RESOLVED_INPUTS:
            resolved_inputs_truncated = True
            return
        resolved_inputs[key] = _format_exact(val, expression_name=expr_name)

    def record_skipped(key: str) -> None:
        if key not in skipped_seen:
            skipped_seen.add(key)
            skipped_references.append(key)

    results_out: dict[str, dict[str, str]] = {}
    expr_names_seen: set[str] = set()

    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.Emax = DECIMAL_EMAX
        ctx.Emin = DECIMAL_EMIN
        ctx.rounding = decimal.ROUND_HALF_UP

        for entry in expressions:
            if not isinstance(entry, Mapping):
                raise _ComputeError(
                    "invalid_input", "Each expression entry must be an object."
                )
            raw_name = entry.get("name")
            ename_hint = raw_name if isinstance(raw_name, str) else ""
            ename = _validate_identifier(
                raw_name,
                label="Expression name",
                error_code="invalid_expression",
                expression_name=ename_hint,
            )
            if ename in value_names:
                raise _ComputeError(
                    "invalid_expression",
                    f"Expression name {ename!r} collides with a value name.",
                    ename,
                )
            if ename in expr_names_seen:
                raise _ComputeError(
                    "invalid_expression",
                    f"Duplicate expression name {ename!r}.",
                    ename,
                )
            expr_names_seen.add(ename)

            raw_expr = entry.get("expr")
            if not isinstance(raw_expr, str) or not raw_expr.strip():
                raise _ComputeError(
                    "invalid_expression",
                    "Expression must be a non-empty string.",
                    ename,
                )
            if len(raw_expr) > MAX_EXPR_LEN:
                raise _ComputeError(
                    "invalid_expression",
                    f"Expression exceeds maximum of {MAX_EXPR_LEN} characters.",
                    ename,
                )

            round_digits = entry.get("round_digits")
            if round_digits is not None:
                if (
                    isinstance(round_digits, bool)
                    or not isinstance(round_digits, int)
                    or not (
                        MIN_ROUND_DIGITS <= round_digits <= MAX_ROUND_DIGITS
                    )
                ):
                    raise _ComputeError(
                        "invalid_expression",
                        f"round_digits must be an integer between {MIN_ROUND_DIGITS} and {MAX_ROUND_DIGITS} or null.",
                        ename,
                    )
            unit = entry.get("unit", "")
            if unit is None:
                unit = ""
            if not isinstance(unit, str):
                raise _ComputeError(
                    "invalid_expression", "unit must be a string.", ename
                )

            try:
                tree = ast.parse(raw_expr, mode="eval")
            except SyntaxError as exc:
                raise _ComputeError(
                    "invalid_expression",
                    f"Syntax error in expression: {exc.msg}.",
                    ename,
                ) from exc
            _validate_ast(tree, expression_name=ename)

            val = _eval_node(
                tree.body,
                env=env,
                turn_index=turn_index,
                expression_name=ename,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            )
            scalar = _require_decimal(
                val, label=f"Expression {ename!r} result", expression_name=ename
            )
            scalar = _normalize_zero(scalar)
            display_str, exact_str = _format_rounded(
                scalar, round_digits, expression_name=ename
            )
            env[ename] = scalar
            results_out[ename] = {
                "value": display_str,
                "exact": exact_str,
                "unit": unit,
                "expr": raw_expr,
            }

    return {
        "status": "ok",
        "rounding": "ROUND_HALF_UP",
        "results": results_out,
        "resolved_inputs": resolved_inputs,
        "skipped_references": skipped_references,
        "resolved_inputs_truncated": resolved_inputs_truncated,
    }


def _eval_node(
    node: ast.AST,
    *,
    env: Mapping[str, Decimal | list[Decimal]],
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
    record_skipped: Any,
) -> Any:
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or isinstance(v, (bool, str)):
            return v
        return _parse_decimal_strict(
            v,
            label="Numeric literal",
            error_code="invalid_expression",
            expression_name=expression_name,
        )

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise _ComputeError(
                "invalid_expression",
                f"Unknown identifier {node.id!r}.",
                expression_name,
            )
        return env[node.id]

    if isinstance(node, (ast.List, ast.Tuple)):
        items = [
            _eval_node(
                elt,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            )
            for elt in node.elts
        ]
        return items

    if isinstance(node, ast.UnaryOp):
        operand = _require_decimal(
            _eval_node(
                node.operand,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            ),
            label="Unary operand",
            expression_name=expression_name,
        )
        res = +operand if isinstance(node.op, ast.UAdd) else -operand
        return _normalize_zero(res)

    if isinstance(node, ast.BinOp):
        left = _require_decimal(
            _eval_node(
                node.left,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            ),
            label="Left operand",
            expression_name=expression_name,
        )
        right = _require_decimal(
            _eval_node(
                node.right,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            ),
            label="Right operand",
            expression_name=expression_name,
        )
        try:
            if isinstance(node.op, ast.Add):
                res = left + right
            elif isinstance(node.op, ast.Sub):
                res = left - right
            elif isinstance(node.op, ast.Mult):
                res = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise _ComputeError(
                        "division_by_zero", "Division by zero.", expression_name
                    )
                res = left / right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > MAX_ABS_EXPONENT:
                    raise _ComputeError(
                        "invalid_expression",
                        f"Exponent magnitude {abs(right)} exceeds maximum of {MAX_ABS_EXPONENT}.",
                        expression_name,
                    )
                res = left**right
            else:
                raise _ComputeError(
                    "invalid_expression",
                    "Unsupported operator.",
                    expression_name,
                )
        except (decimal.DivisionByZero, ZeroDivisionError) as exc:
            raise _ComputeError(
                "division_by_zero", "Division by zero.", expression_name
            ) from exc
        except (decimal.InvalidOperation, decimal.Overflow) as exc:
            raise _ComputeError(
                "invalid_expression",
                f"Decimal operation failed: {exc}",
                expression_name,
            ) from exc
        if not res.is_finite():
            raise _ComputeError(
                "invalid_expression", "Result is not finite.", expression_name
            )
        return _normalize_zero(res)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _ComputeError(
                "invalid_expression",
                "Indirect calls are not allowed.",
                expression_name,
            )
        fname = node.func.id
        args = [
            _eval_node(
                arg,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            )
            for arg in node.args
        ]
        kwargs = {
            str(kw.arg): _eval_node(
                kw.value,
                env=env,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            )
            for kw in node.keywords
        }
        return _eval_call(
            fname,
            args,
            kwargs,
            turn_index=turn_index,
            expression_name=expression_name,
            record_resolved=record_resolved,
            record_skipped=record_skipped,
        )

    raise _ComputeError(
        "invalid_expression",
        f"Unsupported expression node {type(node).__name__}.",
        expression_name,
    )


def _eval_call(
    fname: str,
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
    record_skipped: Any,
) -> Any:
    try:
        if fname == "sum":
            vals = _extract_variadic_or_sequence(
                args, func_name="sum", expression_name=expression_name
            )
            total = Decimal("0")
            for v in vals:
                total += v
            return _normalize_zero(total)

        if fname == "mean":
            vals = _extract_variadic_or_sequence(
                args, func_name="mean", expression_name=expression_name
            )
            total = Decimal("0")
            for v in vals:
                total += v
            return _normalize_zero(total / Decimal(len(vals)))

        if fname == "median":
            ordered = sorted(
                _extract_variadic_or_sequence(
                    args, func_name="median", expression_name=expression_name
                )
            )
            n = len(ordered)
            mid = n // 2
            if n % 2 == 1:
                return _normalize_zero(ordered[mid])
            return _normalize_zero(
                (ordered[mid - 1] + ordered[mid]) / Decimal(2)
            )

        if fname == "min":
            vals = _extract_variadic_or_sequence(
                args, func_name="min", expression_name=expression_name
            )
            return _normalize_zero(min(vals))

        if fname == "max":
            vals = _extract_variadic_or_sequence(
                args, func_name="max", expression_name=expression_name
            )
            return _normalize_zero(max(vals))

        if fname == "count":
            if len(args) != 1 or not isinstance(
                args[0], (list, tuple, KeyedSeries)
            ):
                raise _ComputeError(
                    "invalid_expression",
                    "count() requires a single sequence argument.",
                    expression_name,
                )
            vals = _extract_decimal_sequence(
                args[0], label="count() input", expression_name=expression_name
            )
            return Decimal(len(vals))

        if fname == "abs":
            if len(args) != 1:
                raise _ComputeError(
                    "invalid_expression",
                    "abs() requires exactly 1 argument.",
                    expression_name,
                )
            return _normalize_zero(
                abs(
                    _require_decimal(
                        args[0],
                        label="abs() argument",
                        expression_name=expression_name,
                    )
                )
            )

        if fname == "round":
            if len(args) not in (1, 2):
                raise _ComputeError(
                    "invalid_expression",
                    "round() requires 1 or 2 arguments.",
                    expression_name,
                )
            val = _require_decimal(
                args[0], label="round() value", expression_name=expression_name
            )
            if len(args) == 1:
                ndigits = 0
            else:
                raw_n = args[1]
                if (
                    isinstance(raw_n, bool)
                    or not isinstance(raw_n, Decimal)
                    or raw_n != raw_n.to_integral_value()
                ):
                    raise _ComputeError(
                        "invalid_expression",
                        "round() ndigits must be an integer between -6 and 12.",
                        expression_name,
                    )
                ndigits = int(raw_n)
                if not (MIN_ROUND_DIGITS <= ndigits <= MAX_ROUND_DIGITS):
                    raise _ComputeError(
                        "invalid_expression",
                        f"round() ndigits must be between {MIN_ROUND_DIGITS} and {MAX_ROUND_DIGITS}.",
                        expression_name,
                    )
            quant = Decimal(1).scaleb(-ndigits)
            return _normalize_zero(
                val.quantize(quant, rounding=decimal.ROUND_HALF_UP)
            )

        if fname == "pct_change":
            if len(args) != 2:
                raise _ComputeError(
                    "invalid_expression",
                    "pct_change(new, old) requires 2 arguments.",
                    expression_name,
                )
            new_val = _require_decimal(
                args[0],
                label="pct_change() new",
                expression_name=expression_name,
            )
            old_val = _require_decimal(
                args[1],
                label="pct_change() old",
                expression_name=expression_name,
            )
            if old_val == 0:
                raise _ComputeError(
                    "division_by_zero",
                    "pct_change() old value cannot be zero.",
                    expression_name,
                )
            return _normalize_zero((new_val - old_val) / old_val)

        if fname == "cagr":
            if len(args) != 3:
                raise _ComputeError(
                    "invalid_expression",
                    "cagr(end_val, start_val, periods) requires 3 arguments.",
                    expression_name,
                )
            end_val = _require_decimal(
                args[0], label="cagr() end_val", expression_name=expression_name
            )
            start_val = _require_decimal(
                args[1],
                label="cagr() start_val",
                expression_name=expression_name,
            )
            periods = _require_decimal(
                args[2], label="cagr() periods", expression_name=expression_name
            )
            if (
                start_val <= 0
                or end_val <= 0
                or periods <= 0
                or periods > MAX_ABS_EXPONENT
            ):
                raise _ComputeError(
                    "invalid_expression",
                    f"cagr() requires end_val > 0, start_val > 0, and 0 < periods <= {MAX_ABS_EXPONENT}.",
                    expression_name,
                )
            res = (end_val / start_val) ** (Decimal(1) / periods) - Decimal(1)
            if not res.is_finite():
                raise _ComputeError(
                    "invalid_expression",
                    "cagr() result is not finite.",
                    expression_name,
                )
            return _normalize_zero(res)

        if fname == "ratio":
            if len(args) != 2:
                raise _ComputeError(
                    "invalid_expression",
                    "ratio(num, den) requires 2 arguments.",
                    expression_name,
                )
            num = _require_decimal(
                args[0], label="ratio() num", expression_name=expression_name
            )
            den = _require_decimal(
                args[1], label="ratio() den", expression_name=expression_name
            )
            if den == 0:
                raise _ComputeError(
                    "division_by_zero",
                    "ratio() denominator cannot be zero.",
                    expression_name,
                )
            return _normalize_zero(num / den)

        if fname == "weighted_avg":
            if len(args) != 2:
                raise _ComputeError(
                    "invalid_expression",
                    "weighted_avg(values_list, weights_list) requires 2 arguments.",
                    expression_name,
                )
            return _eval_weighted_avg(
                args[0],
                args[1],
                expression_name=expression_name,
                record_skipped=record_skipped,
            )

        if fname == "reported":
            return _eval_reported(
                args,
                kwargs,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
            )

        if fname == "col":
            return _eval_col(
                args,
                kwargs,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
                record_skipped=record_skipped,
            )

        if fname == "fact":
            return _eval_fact(
                args,
                kwargs,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
            )

        if fname == "prev":
            return _eval_prev(
                args,
                kwargs,
                turn_index=turn_index,
                expression_name=expression_name,
                record_resolved=record_resolved,
            )
    except (decimal.DivisionByZero, ZeroDivisionError) as exc:
        raise _ComputeError(
            "division_by_zero", "Division by zero.", expression_name
        ) from exc
    except (decimal.InvalidOperation, decimal.Overflow) as exc:
        raise _ComputeError(
            "invalid_expression",
            f"Decimal operation failed: {exc}",
            expression_name,
        ) from exc

    raise _ComputeError(
        "invalid_expression", f"Unknown function {fname!r}.", expression_name
    )


def _eval_weighted_avg(
    values_arg: Any,
    weights_arg: Any,
    *,
    expression_name: str,
    record_skipped: Any,
) -> Decimal:
    if isinstance(values_arg, KeyedSeries) and isinstance(
        weights_arg, KeyedSeries
    ):
        val_map = dict(values_arg.items)
        wt_map = dict(weights_arg.items)
        val_keys = [t for t, _ in values_arg.items]
        wt_keys = [t for t, _ in weights_arg.items]
        allow_skip = values_arg.skip_missing or weights_arg.skip_missing
        if set(val_keys) != set(wt_keys):
            only_vals = [t for t in val_keys if t not in wt_map]
            only_wts = [t for t in wt_keys if t not in val_map]
            if not allow_skip:
                raise _ComputeError(
                    "missing_reference",
                    f"weighted_avg() series tickers do not match: missing weights for {only_vals}, "
                    f"missing values for {only_wts}.",
                    expression_name,
                )
            for t in only_vals:
                record_skipped(f"{t}:{weights_arg.field}:{weights_arg.fy}")
            for t in only_wts:
                record_skipped(f"{t}:{values_arg.field}:{values_arg.fy}")
        paired = [(val_map[t], wt_map[t]) for t in val_keys if t in wt_map]
        if not paired:
            raise _ComputeError(
                "missing_reference" if allow_skip else "invalid_expression",
                "weighted_avg() has no overlapping ticker entries.",
                expression_name,
            )
    else:
        vals = _extract_decimal_sequence(
            values_arg,
            label="weighted_avg() values",
            expression_name=expression_name,
        )
        wts = _extract_decimal_sequence(
            weights_arg,
            label="weighted_avg() weights",
            expression_name=expression_name,
        )
        if not vals or len(vals) != len(wts):
            raise _ComputeError(
                "invalid_expression",
                "weighted_avg() requires non-empty sequences of equal length.",
                expression_name,
            )
        paired = list(zip(vals, wts, strict=True))

    num = Decimal("0")
    den = Decimal("0")
    for v, w in paired:
        num += v * w
        den += w
    if den == 0:
        raise _ComputeError(
            "division_by_zero",
            "weighted_avg() weights sum to zero.",
            expression_name,
        )
    return _normalize_zero(num / den)


def _eval_reported(
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
) -> Decimal:
    bound = _bind_selector_args(
        "reported",
        ("ticker", "field", "fy"),
        {"fy": "latest"},
        args,
        kwargs,
        expression_name=expression_name,
    )
    raw_ticker = bound["ticker"]
    raw_field = bound["field"]
    if not isinstance(raw_ticker, str) or not raw_ticker.strip():
        raise _ComputeError(
            "invalid_expression",
            "reported() ticker must be a non-empty string.",
            expression_name,
        )
    if not isinstance(raw_field, str) or not raw_field.strip():
        raise _ComputeError(
            "invalid_expression",
            "reported() field must be a non-empty string.",
            expression_name,
        )
    fy_int, fy_label = _parse_fy_arg(
        bound["fy"], expression_name=expression_name
    )

    ticker = raw_ticker.strip().upper()
    field = raw_field.strip().lower()
    if turn_index is None:
        raise _ComputeError(
            "missing_reference",
            f"No session tool outputs available to resolve reported({ticker!r}, {field!r}, {fy_label!r}).",
            expression_name,
        )
    reported_map = turn_index.get("reported") or {}
    latest_fy_map = turn_index.get("latest_fy") or {}
    ticker_fys = reported_map.get(ticker)
    if not ticker_fys:
        raise _ComputeError(
            "missing_reference",
            f"Ticker {ticker!r} was not retrieved via get_reported_financials in this session.",
            expression_name,
        )
    target_fy = latest_fy_map.get(ticker) if fy_int is None else fy_int
    if target_fy is None or target_fy not in ticker_fys:
        raise _ComputeError(
            "missing_reference",
            f"Fiscal year {fy_label!r} not available for {ticker!r}.",
            expression_name,
        )
    fy_fields = ticker_fys[target_fy]
    if field not in fy_fields:
        raise _ComputeError(
            "missing_reference",
            f"Field {field!r} not available for {ticker!r} FY{target_fy}.",
            expression_name,
        )
    val = fy_fields[field]
    record_resolved(
        f"reported({ticker},{field},{target_fy})", val, expression_name
    )
    return val


def _eval_col(
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
    record_skipped: Any,
) -> KeyedSeries:
    bound = _bind_selector_args(
        "col",
        ("field", "fy", "tickers", "skip_missing"),
        {"fy": "latest", "tickers": None, "skip_missing": False},
        args,
        kwargs,
        expression_name=expression_name,
    )
    raw_field = bound["field"]
    if not isinstance(raw_field, str) or not raw_field.strip():
        raise _ComputeError(
            "invalid_expression",
            "col() field must be a non-empty string.",
            expression_name,
        )
    fy_int, fy_label = _parse_fy_arg(
        bound["fy"], expression_name=expression_name
    )
    skip_missing = bound["skip_missing"]
    if not isinstance(skip_missing, bool):
        raise _ComputeError(
            "invalid_expression",
            "col() skip_missing must be a boolean.",
            expression_name,
        )

    raw_tickers = bound["tickers"]
    explicit_tickers: list[str] | None = None
    if raw_tickers is not None:
        if not isinstance(raw_tickers, (list, tuple)) or not raw_tickers:
            raise _ComputeError(
                "invalid_expression",
                "col() tickers must be a non-empty list of strings.",
                expression_name,
            )
        if len(raw_tickers) > MAX_COLLECTION_LEN:
            raise _ComputeError(
                "invalid_expression",
                f"col() tickers exceeds maximum of {MAX_COLLECTION_LEN} items.",
                expression_name,
            )
        explicit_tickers = []
        seen: set[str] = set()
        for item in raw_tickers:
            if not isinstance(item, str) or not item.strip():
                raise _ComputeError(
                    "invalid_expression",
                    "col() tickers must contain non-empty strings.",
                    expression_name,
                )
            sym = item.strip().upper()
            if sym not in seen:
                seen.add(sym)
                explicit_tickers.append(sym)

    field = raw_field.strip().lower()
    if turn_index is None:
        raise _ComputeError(
            "missing_reference",
            f"No session tool outputs available to resolve col({field!r}, {fy_label!r}).",
            expression_name,
        )
    target_tickers = (
        explicit_tickers
        if explicit_tickers is not None
        else list(turn_index.get("last_reported_tickers") or [])
    )
    if not target_tickers:
        raise _ComputeError(
            "missing_reference",
            "No companies from get_reported_financials are available in this session.",
            expression_name,
        )
    if len(target_tickers) > MAX_COLLECTION_LEN:
        raise _ComputeError(
            "invalid_expression",
            f"col() resolved more than {MAX_COLLECTION_LEN} tickers.",
            expression_name,
        )

    reported_map = turn_index.get("reported") or {}
    latest_fy_map = turn_index.get("latest_fy") or {}
    items: list[tuple[str, Decimal]] = []
    skipped_local: list[str] = []
    for ticker in target_tickers:
        ticker_fys = reported_map.get(ticker)
        target_fy = latest_fy_map.get(ticker) if fy_int is None else fy_int
        val = (
            ticker_fys.get(target_fy, {}).get(field)
            if (ticker_fys and target_fy is not None)
            else None
        )
        if val is None:
            skip_key = f"{ticker}:{field}:{fy_label}"
            if skip_missing:
                skipped_local.append(skip_key)
                record_skipped(skip_key)
                continue
            raise _ComputeError(
                "missing_reference",
                f"Missing {field!r} for {ticker!r} (fy={fy_label!r}); pass skip_missing=True to omit sparse issuers.",
                expression_name,
            )
        if target_fy is None:
            raise _ComputeError(
                "missing_reference",
                f"Missing fiscal year for {ticker!r} (fy={fy_label!r}).",
                expression_name,
            )
        items.append((ticker, val))
        record_resolved(
            f"reported({ticker},{field},{target_fy})", val, expression_name
        )

    if not items:
        raise _ComputeError(
            "missing_reference",
            f"No issuers had a value for {field!r} (fy={fy_label!r}).",
            expression_name,
        )
    return KeyedSeries(
        items=tuple(items),
        skipped=tuple(skipped_local),
        skip_missing=skip_missing,
        field=field,
        fy=fy_label,
    )


def _eval_fact(
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
) -> Decimal:
    bound = _bind_selector_args(
        "fact",
        ("ticker", "metric"),
        {},
        args,
        kwargs,
        expression_name=expression_name,
    )
    raw_ticker = bound["ticker"]
    raw_metric = bound["metric"]
    if not isinstance(raw_ticker, str) or not raw_ticker.strip():
        raise _ComputeError(
            "invalid_expression",
            "fact() ticker must be a non-empty string.",
            expression_name,
        )
    if not isinstance(raw_metric, str) or not raw_metric.strip():
        raise _ComputeError(
            "invalid_expression",
            "fact() metric must be a non-empty string.",
            expression_name,
        )
    ticker = raw_ticker.strip().upper()
    metric = raw_metric.strip().lower()
    if turn_index is None:
        raise _ComputeError(
            "missing_reference",
            f"No session tool outputs available to resolve fact({ticker!r}, {metric!r}).",
            expression_name,
        )
    facts_map = turn_index.get("facts") or {}
    val = (facts_map.get(ticker) or {}).get(metric)
    if val is None:
        raise _ComputeError(
            "missing_reference",
            f"Fact {metric!r} for {ticker!r} was not retrieved via lookup_statutory_filing_facts in this session.",
            expression_name,
        )
    record_resolved(f"fact({ticker},{metric})", val, expression_name)
    return val


def _eval_prev(
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    turn_index: Mapping[str, Any] | None,
    expression_name: str,
    record_resolved: Any,
) -> Decimal:
    bound = _bind_selector_args(
        "prev", ("name",), {}, args, kwargs, expression_name=expression_name
    )
    raw_name = bound["name"]
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise _ComputeError(
            "invalid_expression",
            "prev() name must be a non-empty string.",
            expression_name,
        )
    name = raw_name.strip()
    if turn_index is None:
        raise _ComputeError(
            "missing_reference",
            f"No prior compute_decimal results available to resolve prev({name!r}).",
            expression_name,
        )
    prev_map = turn_index.get("prev") or {}
    if name not in prev_map:
        raise _ComputeError(
            "missing_reference",
            f"Prior compute_decimal result {name!r} was not found in this session.",
            expression_name,
        )
    val = prev_map[name]
    record_resolved(f"prev({name})", val, expression_name)
    return val

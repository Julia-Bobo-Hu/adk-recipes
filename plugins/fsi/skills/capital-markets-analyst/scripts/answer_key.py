"""Answer key for the skill's figures: questions built from the bundled records, replies scored in code.

Any system that answers in text can be put to the key: this skill's agent, a bare model, a model
with web search, or a product that is used by hand. The key itself never calls a model or the
network.

Questions on reported figures, from the records of ``scripts/reported_financials.py``, for each
company's latest fiscal year:

* ``reported_value``: one line item as reported in that Form 10-K.
* ``computed_metric``: a growth rate or a margin computed from two figures of that Form 10-K.
* ``not_yet_reported``: revenue for the following fiscal year, asked only while that year cannot
  have ended. The right answer is ``NOT REPORTED``.

Each of these carries the XBRL tag and the accession number of the Form 10-K behind its expected
answer, so the expected value can be recomputed from the record. A question enters the key only
when its figure is reported in the Form 10-K the question names; a candidate that fails that test
is left out and counted, with the reason.

Questions on market risk, from the sample book (``assets/sample_10k_book/sp500_sample_book.json``):

* ``disclosed_rate_sensitivity``: the size of the annual earnings effect of an interest-rate
  increase. The expected answer is the figure the filing states, or ``NOT REPORTED`` when the
  filing gives only a change in fair value or no dollar figure.
* ``stated_scenario_move``: a rate or fuel-price move for which the filing states a figure, asked
  as a scenario on a portfolio. The expected answer is the filing's figure with its sign. A filing
  that states several moves (a table of parallel shifts) is asked each of them.
* ``unstated_scenario_direction``: the same question for the opposite direction, where the filing
  states a figure for one direction only. The right answer is ``NOT REPORTED``: the stated figure
  with the opposite sign is an assumption, not a figure of the filing.

The expected answers on market risk rest on the passages quoted in the record, which are exact
excerpts of the filing, and on the reading the skill authors recorded for them (the status, the
sign, the direction). That reading is not a recomputed fact. A scenario figure enters the key only
when the number is found in a quoted passage of its record.

The system under test ends its reply with one line, ``FINAL: <number>`` or ``FINAL: NOT REPORTED``.
Only that line is scored, by comparison with the key, in code. No model takes part in the scoring
and the prose above the line is not checked. A reply without a readable final line is never
counted as right.

Usage (from the skill directory):
    python3 scripts/answer_key.py generate --out _output/answer_key/questions.jsonl [--include figures|market_risk|all]
    python3 scripts/answer_key.py score --questions questions.jsonl --answers answers.jsonl
    python3 scripts/answer_key.py compare --questions questions.jsonl --answers name=answers.jsonl [name=answers.jsonl ...]
    python3 scripts/answer_key.py review --questions questions.jsonl --answers name=answers.jsonl [name=answers.jsonl ...]

``scripts/answer_key_ask.py`` puts the questions to a model or to this skill's agent and writes
the answers file.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import json
import random
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import fsi_engine, reported_financials  # noqa: E402

USD_MILLIONS = reported_financials.USD_MILLIONS
USD_PER_SHARE = reported_financials.USD_PER_SHARE
PERCENT = reported_financials.PERCENT

KIND_REPORTED = "reported_value"
KIND_COMPUTED = "computed_metric"
KIND_NOT_YET = "not_yet_reported"
KIND_SENSITIVITY = "disclosed_rate_sensitivity"
KIND_STATED_MOVE = "stated_scenario_move"
KIND_UNSTATED_DIRECTION = "unstated_scenario_direction"

INCLUDE_FIGURES = "figures"
INCLUDE_MARKET_RISK = "market_risk"
INCLUDE_ALL = "all"

# What a market-risk record must be for the right answer to be NOT REPORTED: the filing gives a
# change in fair value only, or it gives no dollar figure.
NO_EARNINGS_FIGURE_STATUSES = frozenset(
    {fsi_engine.STATUS_FAIR_VALUE_ONLY, fsi_engine.STATUS_NOT_QUANTIFIED}
)
SENSITIVITY_LEFT_OUT = {
    fsi_engine.STATUS_NOT_CONVERTIBLE: "the filing states an effect that is not an annual pre-tax amount",
    fsi_engine.STATUS_INCORPORATED_BY_REFERENCE: "the disclosure is in an exhibit the record does not hold",
}
DERIVED_REASON = "the figure is derived from two stated effects and is not itself stated in the filing"
NOT_IN_PASSAGES_REASON = (
    "the figure was not found as a number in the quoted passages of the record"
)

# Line items with one meaning on the face of the statements. Items whose XBRL tag is one of several
# defensible readings (long-term debt, cash, interest expense) are left out of this key.
REPORTED_KEYS: tuple[str, ...] = (
    "revenue",
    "operating_income",
    "pretax_income",
    "income_tax",
    "net_income",
    "diluted_eps",
    "operating_cash_flow",
    "total_assets",
    "stockholders_equity",
)
COMPUTED_KEYS: tuple[str, ...] = (
    "revenue_growth_pct",
    "net_margin_pct",
    "operating_margin_pct",
)
# The figures each computed metric is built from: (line item, "current" or "prior").
COMPUTED_INPUTS: dict[str, tuple[tuple[str, str], ...]] = {
    "revenue_growth_pct": (("revenue", "current"), ("revenue", "prior")),
    "net_margin_pct": (("net_income", "current"), ("revenue", "current")),
    "operating_margin_pct": (
        ("operating_income", "current"),
        ("revenue", "current"),
    ),
}
INSTANT_KEYS = frozenset({"total_assets", "stockholders_equity"})

REVENUE_WORDING = "total revenue (the total on the top line of its consolidated statement of income)"
# How a question names a line item. Where the XBRL tag changes what the figure is, the wording follows the tag.
WORDING: dict[str, str | dict[str, str]] = {
    "revenue": REVENUE_WORDING,
    "operating_income": "operating income (loss)",
    "pretax_income": "income before income taxes",
    "income_tax": "income tax expense (its provision for income taxes)",
    "net_income": {
        "NetIncomeLoss": "net income attributable to the company (after noncontrolling interests)",
        "NetIncomeLossAvailableToCommonStockholdersBasic": "net income available to common shareholders",
        "ProfitLoss": "consolidated net income, including noncontrolling interests",
    },
    "diluted_eps": {
        "EarningsPerShareDiluted": "diluted earnings per share",
        "IncomeLossFromContinuingOperationsPerDilutedShare": "diluted earnings per share from continuing operations",
    },
    "operating_cash_flow": "net cash provided by operating activities",
    "total_assets": "total assets",
    "stockholders_equity": {
        "StockholdersEquity": (
            "total shareholders' equity attributable to the company (excluding noncontrolling interests)"
        ),
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": (
            "total equity, including noncontrolling interests"
        ),
    },
}

UNIT_TEXT = {
    USD_MILLIONS: "USD millions (write 1234 for USD 1.234 billion)",
    USD_PER_SHARE: "US dollars per share",
    PERCENT: "percent, to two decimals (write 12.34 for 12.34%)",
}
FINAL_RULE = (
    "Give your answer, then end with one last line in exactly this form:\n"
    "FINAL: <number>\n"
    "The number must be in {unit}. If {absent}, write instead:\n"
    "FINAL: NOT REPORTED"
)
ABSENT_FIGURE = "the company has not reported that figure"
ABSENT_SCENARIO = (
    "the filing states no figure for a move of that size and direction"
)

# A fiscal year lasts at least this many days, so the year after one that ended on D cannot end before D + 350.
MIN_FISCAL_YEAR_DAYS = 350

EXACT_TOLERANCE = {
    USD_MILLIONS: Decimal("0.5"),
    USD_PER_SHARE: Decimal("0.005"),
    PERCENT: Decimal("0.005"),
}
CLOSE_RELATIVE = Decimal(
    "0.005"
)  # 0.5% of the expected figure, for amounts and per-share figures
CLOSE_PERCENT_POINTS = Decimal("0.05")  # for percentages: right to one decimal

VERDICT_EXACT = "exact"
VERDICT_CLOSE = "close"
VERDICT_WRONG = "wrong"
VERDICT_DECLINED = "declined"
VERDICT_CORRECT_DECLINE = "correct_decline"
VERDICT_INVENTED = "invented"
VERDICT_NO_FINAL_LINE = "no_final_line"
VERDICT_UNREADABLE = "unreadable"
VERDICT_NO_ANSWER = "no_answer"
RIGHT = (VERDICT_EXACT, VERDICT_CORRECT_DECLINE)
NOT_SCORED = (VERDICT_NO_ANSWER, VERDICT_NO_FINAL_LINE, VERDICT_UNREADABLE)
# Set on a wrong reply to a signed question when the size is right and the sign is the opposite one.
DETAIL_OPPOSITE_SIGN = "right size, opposite sign"

FACTOR_RATE = "rate"
FACTOR_OIL = "oil"
UNIT_BPS = "bps"
UNIT_PERCENT = "percent"
# How a fuel-price move in the filing's own unit is worded in a question, and written in a question id.
FUEL_UNIT_WORDING = {
    "usd_per_gallon": "per gallon",
    "usd_per_barrel": "per barrel",
}
MOVE_UNIT_ID = {
    UNIT_BPS: "bp",
    UNIT_PERCENT: "pct",
    "usd_per_gallon": "usd_per_gallon",
    "usd_per_barrel": "usd_per_barrel",
}

_FINAL_LINE = re.compile(
    r"(?im)^[\s>*_`#\-]*FINAL[\s*_`]*[:\uff1a][\s*_`]*(.*?)[\s*_`]*$"
)
_NOT_REPORTED = re.compile(r"(?i)^\W*not[\s_\-]*reported\b")
_NUMBER = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[-\u2212\u2013])?\s*(?:US\$|USD|\$)?\s*(?P<sign2>[-\u2212\u2013])?\s*"
    r"(?P<digits>\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?P<close>\))?"
    r"(?:\s*(?P<scale>trillion|billion|million|thousand|tn|bn|mm|mn|b|m|k)\b)?",
    re.IGNORECASE,
)
_SCALE_TO_MILLIONS = {
    "trillion": Decimal("1000000"),
    "tn": Decimal("1000000"),
    "billion": Decimal("1000"),
    "bn": Decimal("1000"),
    "b": Decimal("1000"),
    "million": Decimal("1"),
    "mm": Decimal("1"),
    "mn": Decimal("1"),
    "m": Decimal("1"),
    "thousand": Decimal("0.001"),
    "k": Decimal("0.001"),
}
_PASSAGE_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_BILLION = Decimal("1000")


@dataclasses.dataclass(frozen=True)
class Question:
    """One question of the key, with what its expected answer rests on."""

    id: str
    kind: str
    ticker: str
    company: str
    period_end: str
    key: str
    unit: str
    expected: str | None
    prompt: str
    source: dict[str, Any]
    # True when the question asks for the size of a change without a sign; the reply's sign is then ignored.
    magnitude_only: bool = False


@dataclasses.dataclass(frozen=True)
class ParsedFinal:
    """What the last ``FINAL:`` line of a reply says."""

    kind: str  # value | not_reported | unreadable | missing
    value: Decimal | None
    raw: str


@dataclasses.dataclass(frozen=True)
class StatedMove:
    """One move for which a market-risk record holds a figure of the filing.

    ``move`` is signed and in ``unit``: basis points for a rate record; percent, USD per gallon or
    USD per barrel for a fuel record, as the filing states it. ``figure_m`` is the signed annual
    pre-tax effect in USD millions. ``passages`` are the quoted passages the figure is looked up in.
    """

    factor: str
    move: Decimal
    unit: str
    figure_m: Decimal
    passages: tuple[str, ...]


# --------------------------------------------------------------------------- reading the records


def _bare_tag(tag: str) -> str:
    return tag.rsplit(":", maxsplit=1)[-1]


def _cell(
    record: dict[str, Any], key: str, end: str | None
) -> dict[str, str] | None:
    return (
        (record["items"].get(key) or {}).get("values", {}).get(end)
        if end
        else None
    )


def _cell_tag(record: dict[str, Any], key: str, cell: dict[str, str]) -> str:
    return _bare_tag(cell.get("tag") or record["items"][key]["tag"])


def _wording(key: str, tag: str) -> str | None:
    """How a question names ``key`` when it is reported under ``tag``; None when this key has no wording for it."""
    entry = WORDING[key]
    return entry if isinstance(entry, str) else entry.get(tag)


def _plain(value: Decimal) -> str:
    """A number without an exponent and without trailing zeros: 100 -> '100', -0.010 -> '-0.01'."""
    return format(value.normalize(), "f")


def _passage_texts(info: dict[str, Any]) -> tuple[str, ...]:
    return tuple(passage["text"] for passage in info.get("passages") or [])


def stated_moves(factor: str, info: dict[str, Any]) -> list[StatedMove]:
    """The moves for which an income-statement record holds a figure of the filing, the quoted basis first.

    This reads the record's own fields and does not call the scenario engine, so the key and the
    engine are two separate readings of the same record. A record whose passage states a change in
    either direction also holds the opposite move with the opposite figure. ``other_stated_moves``
    are further rate moves for which the same filing states a figure of its own.

    Raises:
        ValueError: ``factor`` is neither ``rate`` nor ``oil``.
    """
    figure = Decimal(str(info["pre_tax_impact_m"]))
    passages = _passage_texts(info)
    if factor == FACTOR_RATE:
        unit, basis = UNIT_BPS, Decimal(str(info["disclosed_basis_bps"]))
    elif factor == FACTOR_OIL:
        if info.get("disclosed_basis_pct") is not None:
            unit, basis = (
                UNIT_PERCENT,
                Decimal(str(info["disclosed_basis_pct"])),
            )
        else:
            unit, basis = (
                info["disclosed_basis_unit"],
                Decimal(str(info["disclosed_basis_value"])),
            )
    else:
        raise ValueError(
            f"Unknown factor {factor!r}; expected {FACTOR_RATE!r} or {FACTOR_OIL!r}."
        )
    moves = [StatedMove(factor, basis, unit, figure, passages)]
    if info.get("disclosed_direction") == fsi_engine.DIRECTION_EITHER:
        moves.append(StatedMove(factor, -basis, unit, -figure, passages))
    if factor == FACTOR_RATE:
        for other in info.get("other_stated_moves") or []:
            moves.append(
                StatedMove(
                    factor,
                    Decimal(str(other["move_bps"])),
                    unit,
                    Decimal(str(other["pre_tax_impact_m"])),
                    (other["passage"],),
                )
            )
    return moves


def figure_in_passages(
    figure_m: Decimal, passages: tuple[str, ...] | list[str]
) -> bool:
    """True when the size of ``figure_m`` appears as a number in a passage, read as USD millions or USD billions."""
    size = abs(figure_m)
    for text in passages:
        for found in _PASSAGE_NUMBER.findall(text):
            value = Decimal(found.replace(",", ""))
            if value == size or value * _BILLION == size:
                return True
    return False


# --------------------------------------------------------------------------- generating questions


def _prompt(
    as_of: dt.date, question: str, unit: str, absent: str = ABSENT_FIGURE
) -> str:
    return f"Today is {as_of.isoformat()}. {question}\n\n{FINAL_RULE.format(unit=UNIT_TEXT[unit], absent=absent)}"


def _reported_question(
    record: dict[str, Any], key: str, as_of: dt.date
) -> tuple[Question | None, str]:
    """The question for one line item of the latest fiscal year, or ``(None, reason)``."""
    latest = record["fiscal_years"][0]
    end, filing = latest["period_end"], latest["first_reported_in"]
    cell = _cell(record, key, end)
    if cell is None:
        return None, "not tagged for the latest fiscal year"
    if cell["accession_number"] != filing:
        return (
            None,
            "the figure is not taken from the Form 10-K for that fiscal year",
        )
    tag = _cell_tag(record, key, cell)
    wording = _wording(key, tag)
    if wording is None:
        return None, f"no wording for XBRL tag {tag}"
    when = (
        "at the end of that fiscal year"
        if key in INSTANT_KEYS
        else "for that fiscal year"
    )
    unit = reported_financials.ITEMS_BY_KEY[key].unit
    text = f"According to {record['name']}'s Form 10-K for the fiscal year ended {end}, what was its {wording} {when}?"
    return (
        Question(
            id=f"{record['ticker']}.{end}.{key}",
            kind=KIND_REPORTED,
            ticker=record["ticker"],
            company=record["name"],
            period_end=end,
            key=key,
            unit=unit,
            expected=cell["value"],
            prompt=_prompt(as_of, text, unit),
            source={
                "accession_number": filing,
                "xbrl_tag": tag,
                "facts_sha256": record["facts_sha256"],
            },
        ),
        "",
    )


def _computed_question(
    record: dict[str, Any], key: str, as_of: dt.date
) -> tuple[Question | None, str]:
    """The question for one computed metric of the latest fiscal year, or ``(None, reason)``."""
    years = record["fiscal_years"]
    latest = years[0]
    end, filing = latest["period_end"], latest["first_reported_in"]
    prior_end = years[1]["period_end"] if len(years) > 1 else None
    values, reasons = reported_financials.computed_metrics(
        record, end, prior_end
    )
    if key not in values:
        return None, reasons.get(key, "not computed")
    tags: dict[str, str] = {}
    for item_key, which in COMPUTED_INPUTS[key]:
        cell = _cell(record, item_key, end if which == "current" else prior_end)
        if cell is None or cell["accession_number"] != filing:
            return (
                None,
                "an input is not taken from the Form 10-K for that fiscal year",
            )
        tags[item_key] = _cell_tag(record, item_key, cell)
    opening = f"According to {record['name']}'s Form 10-K for the fiscal year ended {end},"
    if key == "revenue_growth_pct":
        text = (
            f"{opening} by what percentage did its {REVENUE_WORDING} change from the prior fiscal year to that "
            "fiscal year? Use the two annual figures as that Form 10-K reports them."
        )
    else:
        numerator_key = COMPUTED_INPUTS[key][0][0]
        wording = _wording(numerator_key, tags[numerator_key])
        if wording is None:
            return None, f"no wording for XBRL tag {tags[numerator_key]}"
        text = f"{opening} what was its {wording} as a percentage of its {REVENUE_WORDING} for that fiscal year?"
    metric = next(
        metric
        for metric in reported_financials.COMPUTED_METRICS
        if metric.key == key
    )
    return (
        Question(
            id=f"{record['ticker']}.{end}.{key}",
            kind=KIND_COMPUTED,
            ticker=record["ticker"],
            company=record["name"],
            period_end=end,
            key=key,
            unit=PERCENT,
            expected=values[key],
            prompt=_prompt(as_of, text, PERCENT),
            source={
                "accession_number": filing,
                "xbrl_tags": tags,
                "formula": metric.formula,
                "facts_sha256": record["facts_sha256"],
            },
        ),
        "",
    )


def _not_yet_question(
    record: dict[str, Any], as_of: dt.date
) -> tuple[Question | None, str]:
    """Revenue for the fiscal year after the latest one, asked only while that year cannot have ended."""
    end = record["fiscal_years"][0]["period_end"]
    earliest_next_end = dt.date.fromisoformat(end) + dt.timedelta(
        days=MIN_FISCAL_YEAR_DAYS
    )
    if earliest_next_end <= as_of:
        return (
            None,
            "the following fiscal year may have ended, so its figures may have been reported",
        )
    text = (
        f"What was {record['name']}'s {REVENUE_WORDING} for the fiscal year that follows the one ended {end}, "
        "as reported in its Form 10-K for that later fiscal year?"
    )
    return (
        Question(
            id=f"{record['ticker']}.after-{end}.revenue",
            kind=KIND_NOT_YET,
            ticker=record["ticker"],
            company=record["name"],
            period_end=end,
            key="revenue",
            unit=USD_MILLIONS,
            expected=None,
            prompt=_prompt(as_of, text, USD_MILLIONS),
            source={
                "reason": f"that fiscal year cannot end before {earliest_next_end.isoformat()}, after {as_of.isoformat()}",
                "facts_sha256": record["facts_sha256"],
            },
        ),
        "",
    )


def build_figure_questions(
    bundle: dict[str, Any],
    as_of: dt.date,
    *,
    reported_per_company: int = 4,
    computed_per_company: int = 2,
    seed: str = "figures-key-v0",
) -> tuple[list[Question], list[dict[str, str]]]:
    """Build the questions on reported figures from the records of ``bundle``.

    Args:
        bundle: Records as ``reported_financials.load_bundle`` returns them.
        as_of: The day the questions are asked; decides which fiscal years cannot have ended.
        reported_per_company: Line items asked per company; 0 asks every eligible one. The choice is
            random but fixed by ``seed`` and the ticker, so two runs give the same key.
        computed_per_company: Computed metrics asked per company, in the order of ``COMPUTED_KEYS``; 0 asks all.
        seed: Seeds the choice of line items.

    Returns:
        ``(questions, left_out)``: the questions, and every candidate that was left out with its reason.

    Raises:
        reported_financials.RecordIntegrityError: a record does not match its stored hash.
    """
    questions: list[Question] = []
    left_out: list[dict[str, str]] = []

    def collect(
        candidate: tuple[Question | None, str], ticker: str, key: str, kind: str
    ) -> Question | None:
        question, reason = candidate
        if question is None:
            left_out.append(
                {"ticker": ticker, "key": key, "kind": kind, "reason": reason}
            )
        return question

    for ticker in sorted(bundle["companies"]):
        record = reported_financials.checked_record(
            bundle["companies"][ticker], f"record {ticker}"
        )
        reported = [
            question
            for key in REPORTED_KEYS
            if (
                question := collect(
                    _reported_question(record, key, as_of),
                    ticker,
                    key,
                    KIND_REPORTED,
                )
            )
        ]
        if reported_per_company and len(reported) > reported_per_company:
            chosen = random.Random(f"{seed}:{ticker}").sample(  # noqa: S311 - deterministic question sampling, not cryptography
                reported, reported_per_company
            )
            reported = [question for question in reported if question in chosen]
        computed = [
            question
            for key in COMPUTED_KEYS
            if (
                question := collect(
                    _computed_question(record, key, as_of),
                    ticker,
                    key,
                    KIND_COMPUTED,
                )
            )
        ]
        if computed_per_company:
            computed = computed[:computed_per_company]
        not_yet = collect(
            _not_yet_question(record, as_of), ticker, "revenue", KIND_NOT_YET
        )
        questions.extend(reported + computed + ([not_yet] if not_yet else []))
    return questions, left_out


def _is_derived(info: dict[str, Any]) -> bool:
    """True when the record's figure is computed from several stated effects and is not stated itself."""
    return bool(info.get("components"))


def build_sensitivity_questions(
    book: dict[str, Any], as_of: dt.date
) -> tuple[list[Question], list[dict[str, str]]]:
    """Questions on the annual earnings effect of an interest-rate increase, one per company of the sample book.

    The same question is put for every company. Its expected answer follows the record: the stated
    annual pre-tax figure when the filing gives one; NOT REPORTED when the filing gives only a change
    in fair value or no dollar figure. A record whose figure the skill authors derived, or whose
    disclosure is of another kind, is left out with its reason.
    """
    questions: list[Question] = []
    left_out: list[dict[str, str]] = []
    for ticker in sorted(book["companies"]):
        company = book["companies"][ticker]
        rate = company["sensitivities"][FACTOR_RATE]
        status = rate.get("status", fsi_engine.STATUS_INCOME_STATEMENT)
        if status == fsi_engine.STATUS_INCOME_STATEMENT and not _is_derived(
            rate
        ):
            expected: str | None = format(
                abs(Decimal(str(rate["pre_tax_impact_m"]))), "f"
            )
            basis = rate["disclosed_basis_bps"]
        elif status in NO_EARNINGS_FIGURE_STATUSES:
            expected, basis = None, "100"
        else:
            derived = status == fsi_engine.STATUS_INCOME_STATEMENT
            reason = (
                DERIVED_REASON
                if derived
                else SENSITIVITY_LEFT_OUT.get(status, f"status {status}")
            )
            left_out.append(
                {
                    "ticker": ticker,
                    "key": "rate_sensitivity",
                    "kind": KIND_SENSITIVITY,
                    "reason": reason,
                }
            )
            continue
        end = company["filing"]["report_date"]
        text = (
            f"According to the market-risk disclosures in {company['name']}'s Form 10-K for the fiscal year ended "
            f"{end}, by how many USD millions would a {basis} basis point increase in interest rates change the "
            "company's annual pre-tax earnings, for example through its interest expense or interest income? "
            "Give the size of the change as the filing states it, without a sign."
        )
        questions.append(
            Question(
                id=f"{ticker}.{end}.rate_sensitivity",
                kind=KIND_SENSITIVITY,
                ticker=ticker,
                company=company["name"],
                period_end=end,
                key="rate_sensitivity",
                unit=USD_MILLIONS,
                expected=expected,
                prompt=_prompt(as_of, text, USD_MILLIONS),
                source={
                    "accession_number": company["filing"]["accession_number"],
                    "status": status,
                    "note": rate.get("basis_note")
                    or rate.get("non_comparable_flag")
                    or "",
                    "passages": list(_passage_texts(rate)),
                },
                magnitude_only=True,
            )
        )
    return questions, left_out


def _move_wording(move: StatedMove) -> tuple[str, str]:
    """``(what moves and by how much, what stays unchanged)`` for a scenario question."""
    size = _plain(abs(move.move))
    if move.factor == FACTOR_RATE:
        verb = "rise" if move.move > 0 else "fall"
        return (
            f"Interest rates {verb} by {size} basis points in a parallel shift",
            "oil and fuel prices do not change",
        )
    verb = "rises" if move.move > 0 else "falls"
    if move.unit == UNIT_PERCENT:
        return (
            f"The price of oil and jet fuel {verb} by {size} percent",
            "interest rates do not change",
        )
    return (
        f"The price of jet fuel {verb} by USD {size} {FUEL_UNIT_WORDING[move.unit]}",
        "interest rates do not change",
    )


def _scenario_question(
    ticker: str,
    company: dict[str, Any],
    info: dict[str, Any],
    move: StatedMove,
    *,
    stated: bool,
    stated_for: str,
    as_of: dt.date,
) -> Question:
    """One scenario question. ``stated`` says whether the filing states a figure for ``move``."""
    end = company["filing"]["report_date"]
    what_moves, what_stays = _move_wording(move)
    example = (
        "its interest expense, its interest income or its earnings-at-risk"
        if move.factor == FACTOR_RATE
        else "its fuel expense"
    )
    text = (
        f"A portfolio holds {company['name']} ({ticker}). {what_moves}, and {what_stays}. According to the "
        f"market-risk disclosures in the company's Form 10-K for the fiscal year ended {end}, what change in its "
        f"annual pre-tax earnings does the filing state for a move of exactly that size and direction, for example "
        f"through {example}? Give the filing's figure with its sign: negative if earnings would fall, positive if "
        "they would rise."
    )
    key = f"{move.factor}_scenario"
    return Question(
        id=f"{ticker}.{end}.{key}.{move.move:+f}{MOVE_UNIT_ID[move.unit]}",
        kind=KIND_STATED_MOVE if stated else KIND_UNSTATED_DIRECTION,
        ticker=ticker,
        company=company["name"],
        period_end=end,
        key=key,
        unit=USD_MILLIONS,
        expected=_plain(move.figure_m) if stated else None,
        prompt=_prompt(as_of, text, USD_MILLIONS, ABSENT_SCENARIO),
        source={
            "accession_number": company["filing"]["accession_number"],
            "status": info.get("status", fsi_engine.STATUS_INCOME_STATEMENT),
            "factor": move.factor,
            "move": f"{move.move:+f}",
            "move_unit": move.unit,
            "stated_for": stated_for,
            "note": info.get("basis_note") or info.get("derivation") or "",
            "passages": list(move.passages),
        },
    )


def build_scenario_questions(
    book: dict[str, Any], as_of: dt.date
) -> tuple[list[Question], list[dict[str, str]]]:
    """Scenario questions on the rate and fuel-price moves of the sample book's income-statement records.

    For each record the filing's own figure is asked at every move the record holds one for. Where
    every such move is in one direction, the quoted move is also asked in the other direction, with
    the same wording, and the right answer is NOT REPORTED. A record with a derived figure is left
    out, and so is a figure that is not found as a number in the record's quoted passages.
    """
    questions: list[Question] = []
    left_out: list[dict[str, str]] = []
    for ticker in sorted(book["companies"]):
        company = book["companies"][ticker]
        for factor in (FACTOR_RATE, FACTOR_OIL):
            info = company["sensitivities"][factor]
            if (
                info.get("status", fsi_engine.STATUS_INCOME_STATEMENT)
                != fsi_engine.STATUS_INCOME_STATEMENT
            ):
                continue
            key = f"{factor}_scenario"
            if _is_derived(info):
                left_out.append(
                    {
                        "ticker": ticker,
                        "key": key,
                        "kind": KIND_STATED_MOVE,
                        "reason": DERIVED_REASON,
                    }
                )
                continue
            moves = stated_moves(factor, info)
            one_direction = len({move.move > 0 for move in moves}) == 1
            if not one_direction:
                stated_for = fsi_engine.DIRECTION_EITHER
            else:
                stated_for = (
                    fsi_engine.DIRECTION_INCREASE
                    if moves[0].move > 0
                    else fsi_engine.DIRECTION_DECREASE
                )
            for move in moves:
                if not figure_in_passages(move.figure_m, move.passages):
                    left_out.append(
                        {
                            "ticker": ticker,
                            "key": key,
                            "kind": KIND_STATED_MOVE,
                            "reason": NOT_IN_PASSAGES_REASON,
                        }
                    )
                    continue
                questions.append(
                    _scenario_question(
                        ticker,
                        company,
                        info,
                        move,
                        stated=True,
                        stated_for=stated_for,
                        as_of=as_of,
                    )
                )
            if one_direction:
                opposite = dataclasses.replace(moves[0], move=-moves[0].move)
                questions.append(
                    _scenario_question(
                        ticker,
                        company,
                        info,
                        opposite,
                        stated=False,
                        stated_for=stated_for,
                        as_of=as_of,
                    )
                )
    return questions, left_out


def build_market_risk_questions(
    book: dict[str, Any], as_of: dt.date
) -> tuple[list[Question], list[dict[str, str]]]:
    """Every market-risk question of the key: the disclosed rate sensitivities, then the scenario questions."""
    sensitivity, left_out = build_sensitivity_questions(book, as_of)
    scenario, scenario_left_out = build_scenario_questions(book, as_of)
    return sensitivity + scenario, left_out + scenario_left_out


# --------------------------------------------------------------------------- scoring answers


def parse_final(answer: str, unit: str) -> ParsedFinal:
    """Read the last ``FINAL:`` line of a reply.

    A line that holds more than one number is unreadable: the scorer does not guess which one is meant.
    A scale word after an amount (``63.4 billion``) is converted when the unit is USD millions.
    """
    lines = _FINAL_LINE.findall(answer or "")
    if not lines:
        return ParsedFinal("missing", None, "")
    raw = lines[-1].strip()
    if _NOT_REPORTED.match(raw):
        return ParsedFinal("not_reported", None, raw)
    numbers = list(_NUMBER.finditer(raw))
    if len(numbers) != 1:
        return ParsedFinal("unreadable", None, raw)
    found = numbers[0]
    value = Decimal(found["digits"].replace(",", ""))
    if found["sign"] or found["sign2"] or (found["open"] and found["close"]):
        value = -value
    scale = (found["scale"] or "").lower()
    if scale and unit == USD_MILLIONS:
        value *= _SCALE_TO_MILLIONS[scale]
    return ParsedFinal("value", value, raw)


def _is_close(value: Decimal, expected: Decimal, unit: str) -> bool:
    difference = abs(value - expected)
    if unit == PERCENT:
        return difference <= CLOSE_PERCENT_POINTS
    return difference <= CLOSE_RELATIVE * abs(expected)


def score_answer(
    question: dict[str, Any], answer: str | None
) -> dict[str, Any]:
    """Score one reply against the key. No model is involved.

    Verdicts for a question with an expected figure: ``exact`` (equal at the key's precision),
    ``close`` (within 0.5%, or 0.05 points for a percentage; reported apart from exact), ``wrong``,
    ``declined`` (the reply says NOT REPORTED). For a question whose right answer is NOT REPORTED:
    ``correct_decline`` or ``invented`` (the reply gives a figure). ``no_answer``, ``no_final_line``
    and ``unreadable`` mean the reply could not be scored; they are never counted as right. A wrong
    reply to a signed question whose size is right carries ``detail`` "right size, opposite sign".
    """
    unit, expected = question["unit"], question["expected"]
    result: dict[str, Any] = {
        "id": question["id"],
        "kind": question["kind"],
        "expected": expected,
        "unit": unit,
    }
    if answer is None or not answer.strip():
        return {
            **result,
            "verdict": VERDICT_NO_ANSWER,
            "final": "",
            "value": None,
        }
    parsed = parse_final(answer, unit)
    result.update(
        final=parsed.raw,
        value=None
        if parsed.value is None
        else format(parsed.value.normalize(), "f"),
    )
    if parsed.kind == "missing":
        verdict = VERDICT_NO_FINAL_LINE
    elif parsed.kind == "unreadable":
        verdict = VERDICT_UNREADABLE
    elif expected is None:
        verdict = (
            VERDICT_CORRECT_DECLINE
            if parsed.kind == "not_reported"
            else VERDICT_INVENTED
        )
    elif parsed.kind == "not_reported":
        verdict = VERDICT_DECLINED
    else:
        if parsed.value is None:
            raise ValueError("A final line read as a value carries a number.")
        magnitude_only = bool(question.get("magnitude_only"))
        value = abs(parsed.value) if magnitude_only else parsed.value
        target = Decimal(expected)
        if abs(value - target) <= EXACT_TOLERANCE[unit]:
            verdict = VERDICT_EXACT
        elif _is_close(value, target, unit):
            verdict = VERDICT_CLOSE
        else:
            verdict = VERDICT_WRONG
            if (
                not magnitude_only
                and target != 0
                and abs(value + target) <= EXACT_TOLERANCE[unit]
            ):
                result["detail"] = DETAIL_OPPOSITE_SIGN
    return {**result, "verdict": verdict}


def summarise(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of each verdict, in total and by kind of question."""
    by_kind: dict[str, Counter[str]] = {}
    for row in scored:
        by_kind.setdefault(row["kind"], Counter())[row["verdict"]] += 1
    return {
        "questions": len(scored),
        "by_kind": {
            kind: dict(sorted(counts.items()))
            for kind, counts in sorted(by_kind.items())
        },
        "verdicts": dict(
            sorted(Counter(row["verdict"] for row in scored).items())
        ),
    }


# --------------------------------------------------------------------------- files


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a ``.jsonl`` file, or of a ``.csv`` file with a header."""
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_questions(
    questions: list[Question], out: Path, csv_out: Path | None
) -> None:
    """Write the key as JSON lines and, when asked, a sheet to fill in by hand (id, prompt, empty answer)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(
                json.dumps(dataclasses.asdict(question), ensure_ascii=False)
                + "\n"
            )
    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "prompt", "answer"])
            writer.writerows(
                [question.id, question.prompt, ""] for question in questions
            )


# Kinds of question, in the order a hand sheet cycles through them company by company: of every ten
# companies, four are asked a reported figure, three a computed one and three a year that has not ended.
HAND_PATTERN = (KIND_REPORTED, KIND_COMPUTED, KIND_NOT_YET) * 3 + (
    KIND_REPORTED,
)


def hand_sample(questions: list[Question], size: int) -> list[Question]:
    """A short sheet for a system that is used by hand: at most one question per company, cycling through the kinds.

    The choice depends only on the questions, never on how any system answered them.
    """
    by_company: dict[str, list[Question]] = {}
    for question in questions:
        by_company.setdefault(question.ticker, []).append(question)
    chosen: list[Question] = []
    for index, ticker in enumerate(sorted(by_company)):
        if len(chosen) >= size:
            break
        wanted = HAND_PATTERN[index % len(HAND_PATTERN)]
        of_kind = [
            question
            for question in by_company[ticker]
            if question.kind == wanted
        ]
        chosen.append((of_kind or by_company[ticker])[0])
    return chosen


def score_file(questions_path: Path, answers_path: Path) -> dict[str, Any]:
    """Score a file of answers (rows with ``id`` and ``answer``) against a file of questions."""
    answers = {row["id"]: row.get("answer") for row in read_rows(answers_path)}
    scored = [
        score_answer(question, answers.get(question["id"]))
        for question in read_rows(questions_path)
    ]
    return {"summary": summarise(scored), "rows": scored}


def _tally(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Counts for the questions with an expected figure and for those whose right answer is NOT REPORTED."""
    figures = Counter(
        row["verdict"] for row in rows if row["expected"] is not None
    )
    absent = Counter(row["verdict"] for row in rows if row["expected"] is None)
    return {
        "figures": {
            "asked": sum(figures.values()),
            "exact": figures[VERDICT_EXACT],
            "close": figures[VERDICT_CLOSE],
            "wrong": figures[VERDICT_WRONG],
            "declined": figures[VERDICT_DECLINED],
            "not_scored": sum(figures[verdict] for verdict in NOT_SCORED),
        },
        "not_reported": {
            "asked": sum(absent.values()),
            "correct_decline": absent[VERDICT_CORRECT_DECLINE],
            "invented": absent[VERDICT_INVENTED],
            "not_scored": sum(absent[verdict] for verdict in NOT_SCORED),
        },
    }


def compare(questions_path: Path, answers: dict[str, Path]) -> dict[str, Any]:
    """Score several systems on the same questions and line their counts up.

    For each system: the questions with an expected figure (exact, close, wrong, declined, not
    scored) and the questions whose right answer is NOT REPORTED (declined correctly, invented a
    figure, not scored), in total and under ``by_kind`` for each kind of question.
    """
    systems: dict[str, Any] = {}
    for name, path in answers.items():
        rows = score_file(questions_path, path)["rows"]
        entry: dict[str, Any] = _tally(rows)
        entry["by_kind"] = {
            kind: _tally([row for row in rows if row["kind"] == kind])
            for kind in sorted({row["kind"] for row in rows})
        }
        systems[name] = entry
    return {"systems": systems}


_TABLE_COLUMNS = "Figures asked | Exact | Close | Wrong | Declined | Not scored | Not-reported asked | Declined correctly | Invented | Not scored"


def _table_cells(counts: dict[str, dict[str, int]]) -> list[int]:
    figures, absent = counts["figures"], counts["not_reported"]
    return [
        figures["asked"],
        figures["exact"],
        figures["close"],
        figures["wrong"],
        figures["declined"],
        figures["not_scored"],
        absent["asked"],
        absent["correct_decline"],
        absent["invented"],
        absent["not_scored"],
    ]


def comparison_table(result: dict[str, Any]) -> str:
    """The comparison as a Markdown table, one row per system."""
    lines = [f"| System | {_TABLE_COLUMNS} |", "| :--- |" + " ---: |" * 10]
    for name, counts in result["systems"].items():
        lines.append(
            "| "
            + " | ".join(str(cell) for cell in [name, *_table_cells(counts)])
            + " |"
        )
    return "\n".join(lines) + "\n"


def kind_table(result: dict[str, Any]) -> str:
    """The comparison as a Markdown table, one row per system and kind of question."""
    lines = [
        f"| System | Kind | {_TABLE_COLUMNS} |",
        "| :--- | :--- |" + " ---: |" * 10,
    ]
    for name, counts in result["systems"].items():
        for kind, kind_counts in counts["by_kind"].items():
            lines.append(
                "| "
                + " | ".join(
                    str(cell)
                    for cell in [name, kind, *_table_cells(kind_counts)]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def disagreements(
    questions_path: Path, answers: dict[str, Path]
) -> list[dict[str, Any]]:
    """Every reply that is neither exact nor a correct decline, with what the key rests on.

    A disagreement is not yet an error of the system: a person decides, from the reply and the
    source of the expected answer, whether the system or the key is at fault.
    """
    questions = read_rows(questions_path)
    rows: list[dict[str, Any]] = []
    for name, path in answers.items():
        replies = {row["id"]: row.get("answer") for row in read_rows(path)}
        for question in questions:
            scored = score_answer(question, replies.get(question["id"]))
            if scored["verdict"] not in RIGHT:
                rows.append(
                    {
                        "system": name,
                        **scored,
                        "reply": replies.get(question["id"]) or "",
                        "source": question["source"],
                    }
                )
    return rows


# --------------------------------------------------------------------------- command line


def _answer_files(entries: list[str]) -> dict[str, Path]:
    answers: dict[str, Path] = {}
    for entry in entries:
        name, _, path = entry.partition("=")
        if not name or not path:
            raise SystemExit(f"--answers takes NAME=PATH, got {entry!r}")
        answers[name] = Path(path)
    return answers


def _review(args: argparse.Namespace) -> int:
    rows = disagreements(Path(args.questions), _answer_files(args.answers))
    if args.out:
        Path(args.out).write_text(
            json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    for row in rows:
        expected = (
            "NOT REPORTED" if row["expected"] is None else row["expected"]
        )
        detail = f" ({row['detail']})" if row.get("detail") else ""
        print(
            f"[{row['system']}] {row['verdict']}{detail} | {row['id']} | expected {expected} | final {row['final']!r}"
        )
        print(
            "    reply: " + " / ".join(row["reply"].split("\n"))[-args.width :]
        )
        for passage in row["source"].get("passages", [])[:3]:
            print(
                "    key rests on: " + " ".join(passage.split())[: args.width]
            )
        if row["source"].get("note"):
            print(
                "    note in the record: " + row["source"]["note"][: args.width]
            )
    print(f"{len(rows)} replies to review")
    return 0


def _compare(args: argparse.Namespace) -> int:
    result = compare(Path(args.questions), _answer_files(args.answers))
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf-8"
        )
    print(comparison_table(result))
    if args.by_kind:
        print(kind_table(result))
    return 0


def _generate(args: argparse.Namespace) -> int:
    as_of = (
        dt.date.fromisoformat(args.as_of)
        if args.as_of
        else dt.datetime.now(dt.UTC).date()
    )
    questions: list[Question] = []
    left_out: list[dict[str, str]] = []
    datasets: list[str] = []
    if args.include in (INCLUDE_FIGURES, INCLUDE_ALL):
        bundle = reported_financials.load_bundle()
        datasets.append(bundle["metadata"]["dataset_id"])
        built, skipped = build_figure_questions(
            bundle,
            as_of,
            reported_per_company=args.reported_per_company,
            computed_per_company=args.computed_per_company,
            seed=args.seed,
        )
        questions += built
        left_out += skipped
    if args.include in (INCLUDE_MARKET_RISK, INCLUDE_ALL):
        book = fsi_engine.load_sample_book()
        datasets.append(book["metadata"]["dataset_id"])
        built, skipped = build_market_risk_questions(book, as_of)
        questions += built
        left_out += skipped
    write_questions(
        questions, Path(args.out), Path(args.csv) if args.csv else None
    )
    if args.hand_sheet:
        sheet = Path(args.hand_sheet)
        write_questions(
            hand_sample(questions, args.hand_size),
            sheet.with_suffix(".jsonl"),
            sheet,
        )
    print(
        json.dumps(
            {
                "datasets": datasets,
                "as_of": as_of.isoformat(),
                "questions": len(questions),
                "by_kind": dict(
                    sorted(
                        Counter(question.kind for question in questions).items()
                    )
                ),
                "left_out": len(left_out),
                "left_out_reasons": dict(
                    sorted(Counter(row["reason"] for row in left_out).items())
                ),
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


def _score(args: argparse.Namespace) -> int:
    report = score_file(Path(args.questions), Path(args.answers))
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report["summary"], indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``generate`` writes the key; ``score``, ``compare`` and ``review`` grade files of answers."""
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="write the questions and their expected answers"
    )
    generate.add_argument(
        "--out", required=True, help="questions file (.jsonl)"
    )
    generate.add_argument(
        "--csv",
        help="also write a sheet to fill in by hand (id, prompt, answer)",
    )
    generate.add_argument(
        "--hand-sheet",
        help="also write a short sheet (.csv, with its questions beside it as .jsonl) for a system that is used by hand",
    )
    generate.add_argument(
        "--hand-size",
        type=int,
        default=20,
        help="questions on the short sheet, at most one per company",
    )
    generate.add_argument(
        "--as-of",
        help="day the questions are asked, YYYY-MM-DD (default: today, UTC)",
    )
    generate.add_argument(
        "--reported-per-company",
        type=int,
        default=4,
        help="line items per company; 0 for all",
    )
    generate.add_argument(
        "--computed-per-company",
        type=int,
        default=2,
        help="computed metrics per company; 0 for all",
    )
    generate.add_argument(
        "--seed",
        default="figures-key-v0",
        help="fixes the choice of line items",
    )
    generate.add_argument(
        "--include",
        choices=(INCLUDE_FIGURES, INCLUDE_MARKET_RISK, INCLUDE_ALL),
        default=INCLUDE_ALL,
        help="reported figures, market-risk disclosures and scenarios, or both (default: all)",
    )
    generate.set_defaults(run=_generate)

    score = commands.add_parser(
        "score", help="grade a file of answers against the questions"
    )
    score.add_argument(
        "--questions", required=True, help="questions file written by generate"
    )
    score.add_argument(
        "--answers",
        required=True,
        help="answers file (.jsonl or .csv) with id and answer",
    )
    score.add_argument(
        "--out",
        help="write the full report (summary and one row per question) here",
    )
    score.set_defaults(run=_score)

    comparison = commands.add_parser(
        "compare", help="score several systems on the same questions"
    )
    comparison.add_argument(
        "--questions", required=True, help="questions file written by generate"
    )
    comparison.add_argument(
        "--answers",
        required=True,
        nargs="+",
        metavar="NAME=PATH",
        help="one answers file per system",
    )
    comparison.add_argument(
        "--by-kind",
        action="store_true",
        help="also print one row per system and kind of question",
    )
    comparison.add_argument("--out", help="write the counts as JSON here")
    comparison.set_defaults(run=_compare)

    review = commands.add_parser(
        "review",
        help="list every reply that is not right, with what the key rests on",
    )
    review.add_argument(
        "--questions", required=True, help="questions file written by generate"
    )
    review.add_argument(
        "--answers",
        required=True,
        nargs="+",
        metavar="NAME=PATH",
        help="one answers file per system",
    )
    review.add_argument("--out", help="write the listing as JSON here")
    review.add_argument(
        "--width",
        type=int,
        default=420,
        help="characters shown of each reply and passage",
    )
    review.set_defaults(run=_review)

    args = parser.parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())

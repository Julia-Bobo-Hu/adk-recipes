"""Trailing-twelve-month (LTM) financials stitched from Form 10-K and Form 10-Q XBRL facts.

Applies the standard LTM reconciliation bridge in exact ``Decimal`` arithmetic::

    LTM = Latest Annual (Form 10-K) + Current YTD (Form 10-Q) - Prior-Year Comparative YTD (Form 10-Q)

Rules enforced in code:
- **Flow items only** (``DURATION`` items in ``USD millions``): revenue, expenses, operating
  income, net income, cash flow, capex, dividends and buybacks. All three legs of a stitched
  line item must come from the same US-GAAP XBRL tag, and the two YTD stubs must come from
  the same Form 10-Q filing and span the same fiscal months.
- **Non-additive duration items** (``diluted_eps``, ``diluted_shares``, ``effective_tax_rate``)
  are never summed across annual and YTD stubs; they are listed under ``not_stitched`` with
  their accounting reason.
- **Balance-sheet items** (``INSTANT``) are reported as of the latest period end (the Form
  10-Q balance-sheet date when a quarterly stub is newer than the Form 10-K, else the Form
  10-K period end), never summed.
- **When no Form 10-Q is newer than the latest Form 10-K**, ``ltm_status`` is
  ``"annual_is_latest"`` and the latest Form 10-K annual period is returned directly with a
  note, since it is already the company's most recent 12-month reported period.

Pre-fetch and store LTM records so the agent can read them with live lookups off::

    SEC_EDGAR_USER_AGENT="Your Organisation contact@your-domain" python scripts/ltm_financials.py AAPL DAL
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import (  # noqa: E402
    edgar_source,
    fsi_engine,
    reported_financials,
    sec_lookup,
)

LTM_STORE_DIR_ENV = "FSI_LTM_STORE_DIR"

LTM_STITCHED = "stitched_from_10k_and_10q"
LTM_ANNUAL_LATEST = "annual_is_latest"

# A YTD stub in a Form 10-Q covers Q1 (~90d), Q2 (~180d) or Q3 (~270d) and starts immediately
# after the prior fiscal year-end (within 7 days to allow 52/53-week retail calendars).
YTD_MIN_DAYS = 60
YTD_MAX_DAYS = 305
CALENDAR_ALIGNMENT_DAYS = 7

HUNDRED = Decimal("100")
MILLION = Decimal("1000000")
_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")

LTM_BASIS_NOTE = (
    "Trailing-twelve-month (LTM) figures under US GAAP from SEC EDGAR XBRL company facts. When a Form 10-Q "
    "has been filed for a period after the latest Form 10-K, each USD-million flow item is stitched in exact "
    "Decimal as latest Form 10-K annual + current Form 10-Q year-to-date - comparative prior-year-to-date from "
    "that same Form 10-Q, using a single XBRL tag across all three legs. Per-share figures, weighted-average "
    "share counts and tax-rate ratios are non-additive across periods and are listed under not_stitched. "
    "Balance-sheet items are reported as of the latest period end, never summed. When no Form 10-Q is newer "
    "than the latest Form 10-K, ltm_status is 'annual_is_latest' and the Form 10-K annual figures are returned."
)

NON_ADDITIVE_REASONS: dict[str, str] = {
    "diluted_eps": (
        "per-share earnings use period-specific weighted-average diluted share counts and cannot be summed "
        "across an annual filing and year-to-date stubs"
    ),
    "diluted_shares": "weighted-average diluted shares is a period average, not a cumulative flow",
    "effective_tax_rate": (
        "effective tax rate is a ratio, not a flow; see computed.effective_tax_rate_pct (LTM income_tax / LTM pretax_income)"
    ),
}

LTM_METRICS: tuple[reported_financials.Metric, ...] = (
    reported_financials.Metric(
        "gross_margin_pct",
        "LTM gross margin",
        reported_financials.PERCENT,
        "gross_profit / revenue x 100",
    ),
    reported_financials.Metric(
        "operating_margin_pct",
        "LTM operating margin",
        reported_financials.PERCENT,
        "operating_income / revenue x 100",
    ),
    reported_financials.Metric(
        "pretax_margin_pct",
        "LTM pre-tax margin",
        reported_financials.PERCENT,
        "pretax_income / revenue x 100",
    ),
    reported_financials.Metric(
        "net_margin_pct",
        "LTM net margin",
        reported_financials.PERCENT,
        "net_income / revenue x 100",
    ),
    reported_financials.Metric(
        "rd_pct_of_revenue",
        "LTM R&D as a share of revenue",
        reported_financials.PERCENT,
        "research_and_development / revenue x 100",
    ),
    reported_financials.Metric(
        "effective_tax_rate_pct",
        "LTM effective tax rate",
        reported_financials.PERCENT,
        "income_tax / pretax_income x 100",
    ),
    reported_financials.Metric(
        "free_cash_flow",
        "LTM free cash flow",
        reported_financials.USD_MILLIONS,
        "operating_cash_flow - capital_expenditure",
    ),
    reported_financials.Metric(
        "free_cash_flow_margin_pct",
        "LTM free cash flow margin",
        reported_financials.PERCENT,
        "(operating_cash_flow - capital_expenditure) / revenue x 100",
    ),
)


def store_dir() -> Path:
    """Directory that keeps reduced LTM records."""
    configured = os.environ.get(LTM_STORE_DIR_ENV, "").strip()
    return (
        Path(configured) if configured else SKILL_ROOT / "_output" / "ltm_store"
    )


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _filing_order(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("filed", "")), str(row.get("accn", ""))


def _is_10q(row: dict[str, Any]) -> bool:
    return str(row.get("form", "")).upper().startswith("10-Q")


def _is_10k(row: dict[str, Any]) -> bool:
    return str(row.get("form", "")).upper().startswith("10-K")


def _scaled_millions(raw: Any) -> Decimal:
    return Decimal(str(raw)) / MILLION


def _find_latest_ytd_stub(
    company_facts: dict[str, Any], fy_start: str, fy_end: str
) -> dict[str, str] | None:
    """Locate the newest Form 10-Q YTD stub after ``fy_end`` and its matching prior-year YTD stub in the same filing."""
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    candidates: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key in (
        "revenue",
        "net_income",
        "operating_cash_flow",
        "operating_income",
    ):
        item = reported_financials.ITEMS_BY_KEY[key]
        for tag in item.tags:
            for row in (
                us_gaap.get(tag, {}).get("units", {}).get(item.xbrl_unit, [])
            ):
                if (
                    not _is_10q(row)
                    or not row.get("accn")
                    or not row.get("start")
                    or not row.get("end")
                ):
                    continue
                start, end = str(row["start"]), str(row["end"])
                if end <= fy_end:
                    continue
                gap_after_fy = _days(fy_end, start)
                span = _days(start, end)
                if (
                    0 <= gap_after_fy <= CALENDAR_ALIGNMENT_DAYS
                    and YTD_MIN_DAYS <= span <= YTD_MAX_DAYS
                ):
                    bucket = (end, str(row.get("filed", "")), str(row["accn"]))
                    if bucket not in candidates:
                        candidates[bucket] = {
                            "start": start,
                            "end": end,
                            "accn": str(row["accn"]),
                            "filed": str(row.get("filed", "")),
                            "form": str(row.get("form", "10-Q")),
                        }

    for _, current in sorted(
        candidates.items(), key=lambda pair: pair[0], reverse=True
    ):
        cur_span = _days(current["start"], current["end"])
        # Find the matching comparative prior-YTD period in the SAME Form 10-Q accession.
        for key in (
            "revenue",
            "net_income",
            "operating_cash_flow",
            "operating_income",
        ):
            item = reported_financials.ITEMS_BY_KEY[key]
            for tag in item.tags:
                for row in (
                    us_gaap.get(tag, {})
                    .get("units", {})
                    .get(item.xbrl_unit, [])
                ):
                    if (
                        str(row.get("accn", "")) != current["accn"]
                        or not row.get("start")
                        or not row.get("end")
                    ):
                        continue
                    p_start, p_end = str(row["start"]), str(row["end"])
                    if p_end >= fy_end:
                        continue
                    if (
                        abs(_days(fy_start, p_start)) <= CALENDAR_ALIGNMENT_DAYS
                        and abs(_days(p_start, p_end) - cur_span)
                        <= CALENDAR_ALIGNMENT_DAYS
                    ):
                        return {
                            "accession_number": current["accn"],
                            "form": current["form"],
                            "filed": current["filed"],
                            "current_start": current["start"],
                            "current_end": current["end"],
                            "prior_start": p_start,
                            "prior_end": p_end,
                        }
    return None


def _unambiguous_val(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    ordered = sorted(rows, key=_filing_order)
    last = ordered[-1]
    same_accn = [row for row in ordered if row["accn"] == last["accn"]]
    if len({Decimal(str(row["val"])) for row in same_accn}) > 1:
        return None
    return last


def _annual_fact_for_tag(
    company_facts: dict[str, Any],
    tag: str,
    unit: str,
    fy_end: str,
    *,
    instant: bool,
) -> dict[str, Any] | None:
    rows = (
        company_facts.get("facts", {})
        .get("us-gaap", {})
        .get(tag, {})
        .get("units", {})
        .get(unit, [])
    )
    matching = [
        row
        for row in rows
        if _is_10k(row)
        and row.get("accn")
        and row.get("end") == fy_end
        and (
            ("start" not in row)
            if instant
            else (
                "start" in row and 350 <= _days(row["start"], row["end"]) <= 380
            )
        )
    ]
    return _unambiguous_val(matching)


def _stub_fact_for_tag(
    company_facts: dict[str, Any],
    tag: str,
    unit: str,
    *,
    accession: str,
    start: str | None,
    end: str,
) -> dict[str, Any] | None:
    rows = (
        company_facts.get("facts", {})
        .get("us-gaap", {})
        .get(tag, {})
        .get("units", {})
        .get(unit, [])
    )
    if start is None:
        matching = [
            row
            for row in rows
            if row.get("accn") == accession
            and "start" not in row
            and row.get("end") == end
        ]
    else:
        target_span = _days(start, end)
        matching = [
            row
            for row in rows
            if row.get("accn") == accession
            and row.get("start")
            and row.get("end") == end
            and abs(_days(str(row["start"]), str(row["end"])) - target_span)
            <= CALENDAR_ALIGNMENT_DAYS
            and abs(_days(start, str(row["start"]))) <= CALENDAR_ALIGNMENT_DAYS
        ]
    return _unambiguous_val(matching)


def _compute_ltm_metrics(
    flow_items: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    computed: dict[str, str] = {}
    not_computed: dict[str, str] = {}

    def val(key: str) -> Decimal | None:
        entry = flow_items.get(key)
        return Decimal(entry["value"]) if entry is not None else None

    revenue = val("revenue")

    def margin(metric_key: str, num_key: str) -> None:
        num = val(num_key)
        if num is None or revenue is None:
            missing = [
                k
                for k, v in ((num_key, num), ("revenue", revenue))
                if v is None
            ]
            not_computed[metric_key] = f"missing LTM {' and '.join(missing)}"
        elif revenue <= 0:
            not_computed[metric_key] = "LTM revenue is zero or negative"
        else:
            computed[metric_key] = fsi_engine.q2(num / revenue * HUNDRED)

    margin("gross_margin_pct", "gross_profit")
    margin("operating_margin_pct", "operating_income")
    margin("pretax_margin_pct", "pretax_income")
    margin("net_margin_pct", "net_income")
    margin("rd_pct_of_revenue", "research_and_development")

    income_tax = val("income_tax")
    pretax = val("pretax_income")
    if income_tax is None or pretax is None:
        missing = [
            k
            for k, v in (("income_tax", income_tax), ("pretax_income", pretax))
            if v is None
        ]
        not_computed["effective_tax_rate_pct"] = (
            f"missing LTM {' and '.join(missing)}"
        )
    elif pretax <= 0:
        not_computed["effective_tax_rate_pct"] = (
            "LTM pretax_income is zero or negative, so an effective tax rate is not meaningful"
        )
    else:
        computed["effective_tax_rate_pct"] = fsi_engine.q2(
            income_tax / pretax * HUNDRED
        )

    ocf = val("operating_cash_flow")
    capex = val("capital_expenditure")
    if ocf is None or capex is None:
        missing = [
            k
            for k, v in (
                ("operating_cash_flow", ocf),
                ("capital_expenditure", capex),
            )
            if v is None
        ]
        not_computed["free_cash_flow"] = f"missing LTM {' and '.join(missing)}"
        not_computed["free_cash_flow_margin_pct"] = (
            f"missing LTM {' and '.join(missing)}"
        )
    else:
        fcf = ocf - capex
        computed["free_cash_flow"] = edgar_source.decimal_text(fcf)
        if revenue is None:
            not_computed["free_cash_flow_margin_pct"] = "missing LTM revenue"
        elif revenue <= 0:
            not_computed["free_cash_flow_margin_pct"] = (
                "LTM revenue is zero or negative"
            )
        else:
            computed["free_cash_flow_margin_pct"] = fsi_engine.q2(
                fcf / revenue * HUNDRED
            )

    return computed, not_computed


def record_sha256(record: dict[str, Any]) -> str:
    """SHA-256 over the canonical LTM payload (period, flow_items, balance_sheet, not_stitched, not_tagged)."""
    core = {
        "ticker": record["ticker"],
        "cik": record["cik"],
        "ltm_status": record["ltm_status"],
        "period": record["period"],
        "flow_items": record["flow_items"],
        "balance_sheet": record["balance_sheet"],
        "not_stitched": record["not_stitched"],
        "not_tagged": record["not_tagged"],
    }
    canonical = json.dumps(
        core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def checked_ltm_record(record: dict[str, Any], where: str) -> dict[str, Any]:
    if record.get("facts_sha256") != record_sha256(record):
        raise reported_financials.RecordIntegrityError(
            f"{where}: the LTM record does not match its facts_sha256."
        )
    return record


def build_ltm_record(
    company_facts: dict[str, Any],
    *,
    ticker: str,
    name: str,
    cik: str,
    retrieved_at_utc: str,
) -> dict[str, Any]:
    """Build a verified LTM record for one company from its SEC EDGAR ``companyfacts`` JSON."""
    years = reported_financials.fiscal_years(company_facts)
    if not years:
        raise reported_financials.NoAnnualFacts(
            f"{ticker}: no Form 10-K annual periods in company facts."
        )
    latest_fy = years[0]
    fy_start = str(latest_fy["period_start"])
    fy_end = str(latest_fy["period_end"])
    stub = _find_latest_ytd_stub(company_facts, fy_start, fy_end)

    filings: dict[str, dict[str, str]] = {}

    def cite_filing(row: dict[str, Any]) -> str:
        accn = str(row["accn"])
        if accn not in filings:
            entry: dict[str, str] = {
                "form": str(row.get("form", "")),
                "filed": str(row.get("filed", "")),
            }
            if str(cik).isdigit() and _ACCESSION_RE.match(accn):
                entry["url"] = edgar_source.filing_index_url(cik, accn)
            filings[accn] = entry
        return accn

    flow_items: dict[str, dict[str, Any]] = {}
    balance_sheet: dict[str, dict[str, Any]] = {}
    not_stitched: dict[str, str] = dict(NON_ADDITIVE_REASONS)
    not_tagged: list[str] = []
    notes: list[str] = []

    if stub is None:
        ltm_status = LTM_ANNUAL_LATEST
        period = {
            "period_start": fy_start,
            "period_end": fy_end,
            "annual_fiscal_year": latest_fy["fiscal_year"],
            "annual_period_start": fy_start,
            "annual_period_end": fy_end,
            "current_ytd_start": None,
            "current_ytd_end": None,
            "prior_ytd_start": None,
            "prior_ytd_end": None,
        }
        notes.append(
            f"No Form 10-Q for a period ending after {fy_end} appears in SEC XBRL company facts, so the latest "
            f"Form 10-K (FY{latest_fy['fiscal_year']}, ended {fy_end}) is already the most recent 12-month period."
        )
        for item in reported_financials.LINE_ITEMS:
            if item.key in NON_ADDITIVE_REASONS:
                continue
            is_instant = item.period == reported_financials.INSTANT
            picked_row: dict[str, Any] | None = None
            picked_tag = ""
            for tag in item.tags:
                candidate = _annual_fact_for_tag(
                    company_facts,
                    tag,
                    item.xbrl_unit,
                    fy_end,
                    instant=is_instant,
                )
                if candidate is not None:
                    picked_row = candidate
                    picked_tag = tag
                    break
            if picked_row is None:
                not_tagged.append(item.key)
                continue
            accn = cite_filing(picked_row)
            scaled_text = edgar_source.decimal_text(
                _scaled_millions(picked_row["val"])
            )
            if is_instant:
                balance_sheet[item.key] = {
                    "value": scaled_text,
                    "as_of": fy_end,
                    "tag": f"us-gaap:{picked_tag}",
                    "accession_number": accn,
                }
            else:
                flow_items[item.key] = {
                    "value": scaled_text,
                    "annual_value": scaled_text,
                    "current_ytd_value": None,
                    "prior_ytd_value": None,
                    "tag": f"us-gaap:{picked_tag}",
                    "annual_accession": accn,
                    "quarterly_accession": None,
                }
    else:
        ltm_status = LTM_STITCHED
        q_accn = stub["accession_number"]
        filings[q_accn] = {
            "form": stub["form"],
            "filed": stub["filed"],
            **(
                {"url": edgar_source.filing_index_url(cik, q_accn)}
                if str(cik).isdigit() and _ACCESSION_RE.match(q_accn)
                else {}
            ),
        }
        # The stitched 12-month window runs from the day after prior_end through current_end.
        ltm_start = date.fromordinal(
            date.fromisoformat(stub["prior_end"]).toordinal() + 1
        ).isoformat()
        period = {
            "period_start": ltm_start,
            "period_end": stub["current_end"],
            "annual_fiscal_year": latest_fy["fiscal_year"],
            "annual_period_start": fy_start,
            "annual_period_end": fy_end,
            "current_ytd_start": stub["current_start"],
            "current_ytd_end": stub["current_end"],
            "prior_ytd_start": stub["prior_start"],
            "prior_ytd_end": stub["prior_end"],
        }
        for item in reported_financials.LINE_ITEMS:
            if item.key in NON_ADDITIVE_REASONS:
                continue
            if item.period == reported_financials.INSTANT:
                picked_q: dict[str, Any] | None = None
                picked_tag = ""
                for tag in item.tags:
                    candidate = _stub_fact_for_tag(
                        company_facts,
                        tag,
                        item.xbrl_unit,
                        accession=q_accn,
                        start=None,
                        end=stub["current_end"],
                    )
                    if candidate is not None:
                        picked_q = candidate
                        picked_tag = tag
                        break
                if picked_q is None:
                    not_tagged.append(item.key)
                else:
                    cite_filing(picked_q)
                    balance_sheet[item.key] = {
                        "value": edgar_source.decimal_text(
                            _scaled_millions(picked_q["val"])
                        ),
                        "as_of": stub["current_end"],
                        "tag": f"us-gaap:{picked_tag}",
                        "accession_number": q_accn,
                    }
                continue

            # Flow item in USD millions: require one tag that reports all three legs cleanly.
            stitched_entry: dict[str, Any] | None = None
            any_tag_seen = False
            for tag in item.tags:
                ann = _annual_fact_for_tag(
                    company_facts, tag, item.xbrl_unit, fy_end, instant=False
                )
                cur = _stub_fact_for_tag(
                    company_facts,
                    tag,
                    item.xbrl_unit,
                    accession=q_accn,
                    start=stub["current_start"],
                    end=stub["current_end"],
                )
                pri = _stub_fact_for_tag(
                    company_facts,
                    tag,
                    item.xbrl_unit,
                    accession=q_accn,
                    start=stub["prior_start"],
                    end=stub["prior_end"],
                )
                if ann is not None or cur is not None or pri is not None:
                    any_tag_seen = True
                if ann is not None and cur is not None and pri is not None:
                    ann_val = _scaled_millions(ann["val"])
                    cur_val = _scaled_millions(cur["val"])
                    pri_val = _scaled_millions(pri["val"])
                    ltm_val = ann_val + cur_val - pri_val
                    ann_accn = cite_filing(ann)
                    cite_filing(cur)
                    stitched_entry = {
                        "value": edgar_source.decimal_text(ltm_val),
                        "annual_value": edgar_source.decimal_text(ann_val),
                        "current_ytd_value": edgar_source.decimal_text(cur_val),
                        "prior_ytd_value": edgar_source.decimal_text(pri_val),
                        "tag": f"us-gaap:{tag}",
                        "annual_accession": ann_accn,
                        "quarterly_accession": q_accn,
                    }
                    break
            if stitched_entry is not None:
                flow_items[item.key] = stitched_entry
            elif any_tag_seen:
                not_stitched[item.key] = (
                    "reported in only part of the annual / current-YTD / prior-YTD bridge under a single XBRL tag "
                    "(for example disclosed quarterly only on a different tag or without a YTD total)"
                )
            else:
                not_tagged.append(item.key)

    computed, not_computed = _compute_ltm_metrics(flow_items)
    padded_cik = str(cik).zfill(10)
    record: dict[str, Any] = {
        "ticker": ticker,
        "name": name,
        "cik": padded_cik,
        "source": "SEC EDGAR company facts API (Form 10-K + Form 10-Q)",
        "source_url": reported_financials.COMPANYFACTS_URL.format(
            cik=padded_cik
        ),
        "source_posture": fsi_engine.POSTURE_AUTHORITATIVE,
        "retrieved_at_utc": retrieved_at_utc,
        "ltm_status": ltm_status,
        "period": period,
        "flow_items": flow_items,
        "balance_sheet": balance_sheet,
        "computed": computed,
        "not_computed": not_computed,
        "not_stitched": not_stitched,
        "not_tagged": not_tagged,
        "filings": {accn: filings[accn] for accn in sorted(filings)},
        "notes": notes,
    }
    record["facts_sha256"] = record_sha256(record)
    return record


def stored_ltm_record(ticker: str) -> dict[str, Any] | None:
    path = store_dir() / f"{ticker}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise sec_lookup.LookupUnavailable(
            sec_lookup.REASON_BAD_RECORD,
            f"The stored LTM record for {ticker} is damaged: {exc}",
        ) from exc
    try:
        return checked_ltm_record(raw, f"stored LTM record {ticker}")
    except (
        reported_financials.RecordIntegrityError,
        KeyError,
        TypeError,
    ) as exc:
        raise sec_lookup.LookupUnavailable(
            sec_lookup.REASON_BAD_RECORD,
            f"The stored LTM record for {ticker} failed its hash check: {exc}",
        ) from exc


def fetch_ltm_record(
    ticker: str,
    *,
    fetch: sec_lookup.Fetch = sec_lookup.http_get,
    now: datetime | None = None,
    allow_coalesce: bool = False,
) -> dict[str, Any]:
    """Fetch a company's SEC XBRL company facts, stitch its LTM record, store it and return it."""
    moment = now or sec_lookup.utc_now()
    symbol = sec_lookup.normalise_ticker(ticker)
    entry = sec_lookup.ticker_directory(fetch, moment).get(symbol)
    if entry is None:
        raise sec_lookup.LookupUnavailable(
            sec_lookup.REASON_UNKNOWN_TICKER,
            f"{symbol} is not in SEC's list of company tickers.",
        )
    url = reported_financials.COMPANYFACTS_URL.format(cik=entry["cik"])
    with sec_lookup.live_sec_parse_bulkhead():
        if allow_coalesce:
            cached = stored_ltm_record(symbol)
            if (
                cached is not None
                and sec_lookup._age_hours(cached["retrieved_at_utc"], moment)
                < sec_lookup.RECORD_MAX_AGE_HOURS
            ):
                return cached
        raw_bytes: bytes | None = None
        facts: Any = None
        try:
            raw_bytes = sec_lookup._get(
                fetch, url, f"XBRL company facts for {symbol}"
            )
            facts = json.loads(raw_bytes, parse_float=Decimal)
            try:
                record = build_ltm_record(
                    facts,
                    ticker=symbol,
                    name=entry["name"],
                    cik=entry["cik"],
                    retrieved_at_utc=sec_lookup._iso(moment),
                )
            except reported_financials.NoAnnualFacts as exc:
                raise sec_lookup.LookupUnavailable(
                    sec_lookup.REASON_NO_FACTS,
                    f"{symbol} has no Form 10-K figures under US GAAP in SEC company facts "
                    "(for example a foreign issuer that files Form 20-F, or a fund).",
                ) from exc
        finally:
            del raw_bytes, facts
        sec_lookup._write_json(store_dir() / f"{symbol}.json", record)
        return record


def lookup_ltm(
    ticker: str,
    *,
    fetch: sec_lookup.Fetch = sec_lookup.http_get,
    live: bool | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], str]:
    """Return ``(ltm_record, origin)`` from local store or live SEC EDGAR."""
    moment = now or sec_lookup.utc_now()
    symbol = sec_lookup.normalise_ticker(ticker)
    allowed = sec_lookup.live_lookup_enabled() if live is None else live
    stored = stored_ltm_record(symbol)
    if stored is not None and (
        not allowed
        or sec_lookup._age_hours(stored["retrieved_at_utc"], moment)
        < sec_lookup.RECORD_MAX_AGE_HOURS
    ):
        return stored, sec_lookup.ORIGIN_STORE
    if not allowed:
        raise sec_lookup.LookupUnavailable(
            sec_lookup.REASON_LIVE_OFF,
            f"LTM figures for {symbol} are not stored locally and SEC EDGAR lookups are off. "
            f"Set {sec_lookup.LIVE_LOOKUP_ENV}=true and {edgar_source.USER_AGENT_ENV}, or fetch once with "
            "scripts/ltm_financials.py.",
        )
    try:
        return fetch_ltm_record(
            symbol, fetch=fetch, now=moment, allow_coalesce=True
        ), sec_lookup.ORIGIN_LIVE
    except sec_lookup.LookupUnavailable as exc:
        if stored is not None and exc.reason in (
            sec_lookup.REASON_SEC_UNAVAILABLE,
            sec_lookup.REASON_LIVE_FETCH_BUSY,
        ):
            return stored, sec_lookup.ORIGIN_STORE
        raise


def ltm_legends() -> dict[str, dict[str, dict[str, str]]]:
    return {
        "line_items": {
            item.key: {
                "label": item.label,
                "unit": item.unit,
                "period": item.period,
            }
            for item in reported_financials.LINE_ITEMS
        },
        "computed_metrics": {
            metric.key: {
                "label": metric.label,
                "unit": metric.unit,
                "formula": metric.formula,
            }
            for metric in LTM_METRICS
        },
    }


def get_ltm_financials(
    tickers: list[str],
    *,
    max_tickers: int = 6,
    fetch: sec_lookup.Fetch = sec_lookup.http_get,
    live: bool | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return stitched LTM views for 1..max_tickers companies and ``not_available`` for any that fail."""
    requested: list[str] = []
    for raw in tickers:
        cleaned = str(raw).strip()
        if cleaned and cleaned.upper() not in {t.upper() for t in requested}:
            requested.append(cleaned)
    if not requested or len(requested) > max_tickers:
        raise ValueError(f"Give between 1 and {max_tickers} tickers.")

    companies: list[dict[str, Any]] = []
    not_available: list[dict[str, str]] = []
    for raw in requested:
        try:
            record, origin = lookup_ltm(raw, fetch=fetch, live=live, now=now)
        except sec_lookup.LookupUnavailable as exc:
            not_available.append(
                {
                    "ticker": str(raw).strip().upper(),
                    "reason": exc.reason,
                    "message": exc.message,
                }
            )
            continue
        companies.append({"data_origin": origin, **record})

    if not companies:
        first = not_available[0]
        raise sec_lookup.LookupUnavailable(first["reason"], first["message"])

    legends = ltm_legends()
    return {
        "basis": LTM_BASIS_NOTE,
        "line_items": legends["line_items"],
        "computed_metrics": legends["computed_metrics"],
        "companies": companies,
        "not_available": not_available,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and store stitched LTM financials from SEC EDGAR."
    )
    parser.add_argument(
        "tickers", nargs="*", help="Stock tickers, e.g. AAPL DAL MSFT"
    )
    parser.add_argument(
        "--list", action="store_true", help="List stored LTM records"
    )
    args = parser.parse_args()

    if args.list or not args.tickers:
        stored = sorted(
            path.stem
            for path in store_dir().glob("*.json")
            if not path.name.startswith("_")
        )
        print(
            f"{len(stored)} stored in {store_dir()}: {', '.join(stored) or 'none'}"
        )
        return 0
    failures = 0
    for raw in args.tickers:
        try:
            record = fetch_ltm_record(raw)
        except sec_lookup.LookupUnavailable as exc:
            failures += 1
            print(
                f"{raw}: not stored ({exc.reason}): {exc.message}",
                file=sys.stderr,
            )
            continue
        rev = (record["flow_items"].get("revenue") or {}).get("value", "n/a")
        print(
            f"{record['ticker']}: {record['ltm_status']} ending {record['period']['period_end']}, "
            f"LTM revenue={rev} USDm ({len(record['flow_items'])} flow items, {len(record['balance_sheet'])} instant items)."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

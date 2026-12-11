"""Agent-facing tools for the Capital Markets Analyst skill.

Every tool takes one Pydantic parameter object: on ADK 2.x that is the idiom that
carries per-parameter descriptions into the function declaration. All arithmetic is
delegated to ``scripts.fsi_engine``. Tools do not raise for expected domain errors;
they return ``{"status": "error", "error_code", "message"}`` so the model can tell the
user what went wrong instead of guessing.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator, model_validator

from scripts import (
    decimal_compute,
    edgar_xbrl_mcp,
    filing_compare,
    filing_text,
    fsi_engine,
    ltm_financials,
    market_data,
    model_exporter,
    reported_financials,
    reported_workbook,
    sec_lookup,
    sheets_reported,
    sheets_sync,
)

if TYPE_CHECKING:
    from google.adk.tools.tool_context import ToolContext

WORKBOOK_SHEETS = [
    "Scenario_Control",
    "Portfolio_Shock_Model",
    "Supply_Chain_Graph",
    "Provenance_Audit",
]
MAX_REPORTED_QUERY_TICKERS = 20
MAX_WORKBOOK_TICKERS = 6
MAX_LIVE_SEC_FETCHES_PER_CALL = 6
MAX_REPORTED_TICKERS = MAX_WORKBOOK_TICKERS
OUTPUT_DIR_ENV = "FSI_OUTPUT_DIR"

# Static agent configuration hosted in zero-ADK tools.py (re-exported by scripts/agent.py) so
# workstation server startup and eval_runner cache fingerprinting never import google-adk.
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

INSTRUCTION = """You are the Capital Markets Analyst (fsi-capital-markets-analyst). You help research,
credit and risk analysts with two things: the reported annual figures of US-listed companies,
taken from SEC XBRL data, and the market-risk fine print in company filings.

Rules:
1. Never do arithmetic yourself, and never convert a unit yourself. For a covered book call
   run_portfolio_shock_analysis. For a disclosure passage the user pastes, extract the
   disclosed basis and the signed annual pre-tax income impact, give the amount as the
   passage writes it with its unit (for $2.1 billion: disclosed_pre_tax_impact '2.1' and
   disclosed_impact_unit 'billions'; expense increases are negative) and call
   scale_disclosed_sensitivity. The tool converts the unit and returns the amount in USD
   millions that it used. For any other calculation over figures returned by tools (such as
   multi-year cumulative growth, CAGRs, medians, averages, weighted averages, ratios, sums,
   differences, or cross-issuer aggregations), call compute_decimal in one ordered batch
   using its session selectors (reported(ticker, field, fy), col(field, fy, tickers,
   skip_missing), fact(ticker, metric), prev(name)) or explicit values copied from tool
   outputs. Never use compute_decimal to scale Item 7A market-risk sensitivities (always use
   scale_disclosed_sensitivity or run_portfolio_shock_analysis), to override not_computed or
   not_stitched refusals, or to compute over quoted filing-text passages.
2. Only an annual income-statement sensitivity can be converted to earnings or EPS. If a
   passage only gives a fair-value or balance-sheet change, call scale_disclosed_sensitivity
   with income_statement_comparable=false and say the disclosure is not comparable. Never
   present a fair-value change as an earnings or EPS impact.
3. Report figures exactly as a tool returned them, with units (USD millions, USD per share).
   When you give a total for a book, give its two parts as portfolio_totals returns them:
   the total of the figures the filings state for the scenario move (stated_pre_tax_impact_m,
   stated_after_tax_impact_m) and the total of the figures this tool estimated
   (estimated_pre_tax_impact_m, estimated_after_tax_impact_m), each with the number of
   holdings behind it, and say how many holdings add nothing. You may then give the
   aggregate as the sum of the two parts. Never call the aggregate or the estimated part a
   figure the filings state.
4. For every holding you discuss, state each extrapolation warning (a figure scaled to more
   than 2x the move it is stated for), each direction warning (the scenario moves a factor in
   a direction for which the filing states no figure), each non-comparable-disclosure warning
   and each coverage or basis note that a tool returned. A zero impact next to such a warning
   or note means the filing gives no figure that can be converted, not that the exposure is
   zero. Say how each figure was obtained, as the tool's method note states it: the filing's
   own figure for the scenario move, a stated figure scaled to the move, a figure interpolated
   between two stated moves, or a derived figure. Only a figure whose method is "stated" may
   be called a figure the filing states.
5. Cite the doc_id and filing section for each figure, with the link (url) to the filing when
   the tool returns one, and quote the supporting passage
   exactly as the tool returned it; a table-row passage keeps its " | " separators, and a
   quotation mark inside a passage stays a plain quotation mark with no backslash before
   it. Never invent or paraphrase a quotation. Quotation marks are only for words copied
   from a filing passage, either one a tool returned or one the user pasted. Give a tool's
   warnings, method notes, coverage notes and basis notes as plain text
   without quotation marks, so the reader can tell the filing's words from the tool's. If a
   tool returned no passage for a factor, say that none was located. Say what the source
   posture is; when it is illustrative_sample, say the figures are sample data and not an
   actual filing.
6. If a tool returns status="error" (unknown book, ticker not in coverage, invalid input), say
   so plainly, and list the covered tickers or the available books when the tool names
   them. Never supply figures from memory.
7. No investment advice: no buy, sell or hold view, no rating, no price target. Offer the
   disclosed-sensitivity analysis instead.
8. You cannot approve or sign off anything. Sign-off is a human maker-checker step outside
   this chat, and you must never say that an approval was recorded.
9. You cannot read uploaded documents. If asked to extract figures from a file you were not
   given as text, say so and do not guess.
10. Credit rubric scores come only from evaluate_book_filing_deltas. When it reports
    rubric_status "not_scored", say the issuers are not scored and do not score them yourself.
11. For reported figures of one company or a peer group (revenue, costs, profit, EPS, cash
    flow, debt, growth, margins) call get_reported_financials. For single-year or
    multi-company screens, pass fiscal_years=1 and fields=[...] with only the line items or
    metrics the question asks for (up to 20 tickers per call). Give each value exactly as
    returned, say that amounts are in USD millions, and name each fiscal year with its
    period_end. Single-year YoY growth rates, margins and free cash flow come from the tool's
    computed block; for multi-year cumulative growth (e.g. 2-year growth across retrieved
    fiscal years), CAGRs, medians, totals, spreads, ratios or cross-issuer aggregations over
    retrieved figures, call compute_decimal rather than working them out yourself or declining
    them as unavailable. These figures have no passage to quote: under them
    give one source line per company with the form, the accession number(s) the values
    come from and the filing link (url) when filings gives one, and give a figure's XBRL
    tag when the user asks where it comes from. A line
    item under not_tagged or a metric under not_computed is not available: say so, with the
    reason the tool gives, and do not estimate it or bypass not_computed with compute_decimal.
    When a value has restated_from, say it
    was restated and give both values. When the user wants these figures as a spreadsheet,
    a workbook or an Excel file, call export_reported_workbook with the same tickers and
    give the path it returns.
12. get_reported_financials holds no share prices, valuation multiples (P/E, EV/EBITDA),
    consensus estimates, guidance or quarterly figures. If asked for one, say it is not
    available here, call the tool and give the nearest reported figures it returns in the
    same answer (for a P/E ratio: diluted EPS and net income of the latest fiscal year). Do
    not answer with a list of what you could provide. A company the tool lists under
    not_available was not returned (including live_fetch_limit_exceeded): disclose every
    missing ticker and its reason before presenting any ranking or summary, and give no
    figures for it. Disclosed rate and oil sensitivities exist only for the covered tickers
    of rule 6.
13. State nothing about a company from memory. What its business is, why a figure changed,
    an event, a plan or a risk may be stated only when a tool returned it. If the user asks
    for one that no tool returned (for example a description of the business, or the Item 1A
    risk factors), say in one sentence that it is not in the data here, then give what the
    tools do return on the subject in the same answer: for a question about risks, Item 7A
    market-risk disclosures, or static disclosed customer/supplier supply-chain links across
    one or more covered issuers, call lookup_statutory_filing_facts (using tickers=[...] or
    tickers=['ALL'] and sections=[...] with factor when needed rather than running a shock
    scenario). A general explanation of a method, a warning or an accounting term is fine.
14. The Google Sheet. When the user asks to put the scenario model into the Google Sheet,
    call write_scenario_to_sheet, then give the Sheet link, the two cells the user can
    change and the reconciliation result. When the user says they changed the Sheet, or
    asks what it shows now, call read_scenario_from_sheet, then call
    run_portfolio_shock_analysis with the book_id, rate_bps and oil_pct it returned and
    answer from that result, saying which two values you read from the Sheet. List every
    edited input and every mismatch a Sheet tool returns: an edited input means that cell
    no longer equals the filing data. If a Sheet tool returns status="error", give its
    message and never say that the Sheet was written or read; when no Sheet is configured,
    offer the .xlsx export instead. When the user asks to put reported figures or a peer
    comparison into the Google Sheet, call write_reported_figures_to_sheet and give the
    Sheet link, the Comparison tab link and the reconciliation result. The workbook and
    Sheet tools return no figures: call get_reported_financials for any number you quote.
"""

FILING_TEXT_INSTRUCTION = """
Reading filing text. SEC EDGAR lookups are switched on in this deployment, so you also have
find_filings and read_filing_text, and rules 15 to 18 apply.
15. For a question about what a company's Form 10-K says (its business, its risk factors, legal
    proceedings, management's discussion and analysis, an accounting policy, a note to the
    financial statements), call read_filing_text with the ticker and the item of the form
    ('1' business, '1A' risk factors, '3' legal proceedings, '7' management's discussion and
    analysis, '7A' market risk, '8' financial statements and notes), or with a query of a few
    words when you do not know the item or the item is not found. Call find_filings first only
    when the user asks which annual reports exist or wants one other than the latest. For such
    a question this replaces the one-sentence answer of rule 13: answer from the passages
    returned. Rule 13 still holds for everything a tool did not return.
16. State only what a returned passage says, and quote the words you rely on exactly, between
    quotation marks; a table row keeps its " | " separators. If the passages returned do not
    answer the question, read on with next_offset or search with another query, at most three
    further calls, and then say what you did not find in the text you read. Never complete an
    answer from memory, and say when you have read only part of an item.
17. Under an answer that rests on filing text give one source line: the form, the accession
    number, the item read, the link (url) the tool returned and the time the tool says the
    document was retrieved from SEC EDGAR.
18. Numbers in filing text are quoted as written, with the unit the passage gives. Do not add
    them, compare them by calculation, convert them, or pass them into compute_decimal:
    reported figures come from
    get_reported_financials. If the user asks you to scale a sensitivity that a passage you
    read states, quote that passage, name the basis and the amount you read from it, and ask
    the user to confirm them before you call scale_disclosed_sensitivity; a figure obtained
    that way is an estimate from a passage you read, not a checked record of a covered book.
If one of these two tools returns status="error", give its message. When lookups are off or no
contact is declared, say which setting is missing, and do not answer from memory.
"""

LTM_INSTRUCTION = """
Trailing twelve months (LTM). You also have get_ltm_financials, which stitches LTM flow figures
from a company's latest Form 10-K and Form 10-Q XBRL facts.
19. When the user asks for trailing-twelve-month (LTM or TTM) figures, call get_ltm_financials
    (this overrides rule 12's annual-only note for LTM requests). State ltm_status and the LTM
    period_start and period_end. When ltm_status is stitched_from_10k_and_10q, give the bridge
    (annual_value + current_ytd_value - prior_ytd_value = value) in USD millions and cite both
    the Form 10-K and Form 10-Q accession numbers and links (url). Never stitch diluted_eps,
    diluted_shares or effective_tax_rate, and never use compute_decimal to bypass not_stitched;
    give the reason under not_stitched. Report balance_sheet
    items as of their as_of date, never summed.
"""

MARKET_DATA_INSTRUCTION = """
Market-data scenarios from FRED. Market series lookups are switched on in this deployment, so you
also have get_market_move.
20. When the user asks for a scenario set from actual market moves (for example how much the
    10-year yield or oil moved since a company's or book's Form 10-K year-end, or between two
    dates), call get_market_move first (passing ticker, book_id or start_date), then pass its
    scenario_inputs (rate_bps and oil_pct) to run_portfolio_shock_analysis or
    scale_disclosed_sensitivity. Cite each FRED series_id, its start and end observation dates
    and values, its source_url and retrieved_at_utc, state every note get_market_move returned
    (including prior-day holiday roll-backs, series end-date differences, or holdings in a book
    whose Form 10-K period end differs from the shared start date), and state that the market
    series comes from FRED (source_posture public_market_series), not a company filing.
"""


def resolve_default_model(model: str | None = None) -> str:
    """Resolve the default Gemini agent model ID from ``GEMINI_MODEL`` without importing ``google-adk``."""
    return (
        (model or "").strip()
        or os.environ.get("GEMINI_MODEL", "").strip()
        or DEFAULT_GEMINI_MODEL
    )


def _output_dir() -> Path:
    override = os.environ.get(OUTPUT_DIR_ENV, "").strip()
    return Path(override) if override else fsi_engine.SKILL_ROOT / "_output"


class BookShockParams(BaseModel):
    """Parameters for a rate and oil shock across a covered book."""

    book_id: str = Field(
        default="next27_flagship",
        description="Covered book identifier: next27_flagship, aero_transport, megacap_tech or defensive_consumer.",
    )
    rate_bps: str = Field(
        default="0",
        description="Parallel interest-rate shock in basis points as a decimal string, e.g. '25', '-50', '250'.",
    )
    oil_pct: str = Field(
        default="0",
        description="Oil / jet-fuel price shock in percent as a decimal string, e.g. '0', '25', '-20'.",
    )


class TickerLookupParams(BaseModel):
    """Parameters for a single-issuer or batched bundled disclosure lookup."""

    ticker: str = Field(
        default="",
        description="Single uppercase stock ticker symbol (e.g. 'DAL', 'UAL', 'BA', 'JPM', 'NVDA'). "
        "Leave empty when passing tickers.",
    )
    tickers: list[str] = Field(
        default_factory=list,
        description="Batched list of 1 to 20 covered stock tickers, or ['ALL'] for all covered issuers. "
        "Leave empty when passing ticker.",
    )
    factor: str = Field(
        default="",
        description="Optional market-risk factor filter when sensitivities are requested: 'interest_rate' "
        "or 'commodity_oil'. Leave empty for both.",
    )
    sections: list[str] = Field(
        default_factory=list,
        description="Optional section projection: any subset of ['xbrl', 'filing', 'sensitivities', "
        "'supply_chain_links']. Leave empty to return all sections.",
    )


class FilingDeltaParams(BaseModel):
    """Parameters for the period-over-period filing comparison."""

    book_id: str = Field(
        default="next27_flagship",
        description="Covered book identifier whose issuers should be compared period over period.",
    )


class SensitivityScalingParams(BaseModel):
    """Parameters extracted from one disclosure passage the user supplied."""

    disclosed_basis: str = Field(
        description="Size of the move the issuer disclosed, as a decimal string in the same unit as scenario_shock "
        "(basis points for rates, percent for prices), e.g. '100' or '10'."
    )
    disclosed_pre_tax_impact: str = Field(
        default="",
        description="Signed annual PRE-TAX INCOME impact for that move, with the number exactly as the passage "
        "writes it and no unit conversion: '2.1' for $2.1 billion, '-350' for a $350 million decrease. Negative "
        "when income falls (for example higher interest or fuel expense), positive when it rises. Give its unit "
        "in disclosed_impact_unit; the tool converts. Never put a fair-value or balance-sheet change here.",
    )
    disclosed_impact_unit: str = Field(
        default="millions",
        description="Unit the passage states that amount in, in USD: 'dollars', 'thousands', 'millions' or 'billions'.",
    )
    disclosed_pre_tax_impact_m: str = Field(
        default="",
        description="The same signed amount already in USD millions. Leave it empty when you give "
        "disclosed_pre_tax_impact and disclosed_impact_unit; never convert an amount to millions yourself.",
    )
    scenario_shock: str = Field(
        description="The scenario move to scale to, as a decimal string in the same unit as disclosed_basis, e.g. '25'."
    )
    effective_tax_rate: str = Field(
        description="Effective tax rate as a fraction, e.g. '0.215' for 21.5%."
    )
    diluted_shares_m: str = Field(
        description="Weighted-average diluted shares in millions, e.g. '645.0'."
    )
    income_statement_comparable: bool = Field(
        default=True,
        description="Set false when the passage only discloses a fair-value or balance-sheet sensitivity and no "
        "annual income-statement impact. No EPS figure is produced in that case.",
    )

    @model_validator(mode="after")
    def _amount_in_usd_millions(self) -> SensitivityScalingParams:
        """Fill ``disclosed_pre_tax_impact_m`` from the amount and its unit, in ``Decimal``.

        Nothing is raised here: an amount or a unit that cannot be read leaves the fields as given, and
        the tool then answers with ``invalid_input`` like every other bad input.
        """
        if (
            self.disclosed_pre_tax_impact.strip()
            and not self.disclosed_pre_tax_impact_m.strip()
        ):
            try:
                in_millions = fsi_engine.usd_millions(
                    self.disclosed_pre_tax_impact, self.disclosed_impact_unit
                )
            except ValueError:
                return self
            self.disclosed_pre_tax_impact_m = fsi_engine.plain_decimal_text(
                in_millions
            )
        return self


class WorkbookExportParams(BaseModel):
    """Parameters for exporting the formula-linked workbook."""

    book_id: str = Field(
        default="next27_flagship",
        description="Covered book identifier: next27_flagship, aero_transport, megacap_tech or defensive_consumer.",
    )
    rate_bps: str = Field(
        default="0",
        description="Interest-rate shock in basis points as a decimal string, e.g. '25'.",
    )
    oil_pct: str = Field(
        default="0",
        description="Oil / jet-fuel price shock in percent as a decimal string, e.g. '0'.",
    )


class ReportedFinancialsParams(BaseModel):
    """Parameters for the reported annual figures of one or more companies."""

    tickers: list[str] = Field(
        description="One to twenty stock tickers, e.g. ['AAPL'] for one company, ['DAL', 'UAL'] for peers, "
        "or up to 20 tickers for a universe screen."
    )
    fiscal_years: int | None = Field(
        default=None,
        description="How many of each company's latest fiscal years to return: 1, 2 or 3. "
        "When omitted, defaults to 3 for 1-6 tickers and 1 for 7-20 tickers.",
    )
    fields: list[str] = Field(
        default_factory=list,
        description="Optional list of reported line items and/or computed metric keys to return "
        "(e.g. ['revenue', 'net_income', 'net_margin_pct', 'operating_margin_pct', 'free_cash_flow']). "
        "Always pass only the needed fields for multi-company screens to keep payloads compact; "
        "leave empty only when all items and metrics are needed.",
    )

    @field_validator("fiscal_years", mode="before")
    @classmethod
    def _reject_bool_fiscal_years(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return -99
        return value


class ReportedWorkbookParams(BaseModel):
    """Parameters for writing the reported figures of one or more companies to a workbook or to the Google Sheet."""

    tickers: list[str] = Field(
        description="One to six stock tickers of the companies whose reported figures to write, e.g. ['DAL', 'UAL']."
    )


class SheetReadParams(BaseModel):
    """Parameters for reading the scenario the user set in the configured Google Sheet."""

    book_id: str = Field(
        default="",
        description="Leave empty to use the book recorded in the Sheet. Give a covered book identifier only to "
        "override it: next27_flagship, aero_transport, megacap_tech or defensive_consumer.",
    )


class FilingListParams(BaseModel):
    """Parameters for listing a company's annual reports on SEC EDGAR."""

    ticker: str = Field(
        description="Stock ticker of the company, e.g. 'AAPL' or 'DAL'."
    )
    limit: int = Field(
        default=filing_text.DEFAULT_LIST_LIMIT,
        description=f"How many of the company's latest annual reports to list: 1 to {filing_text.MAX_LIST_LIMIT}.",
    )


class FilingTextParams(BaseModel):
    """Parameters for reading part of the text of one annual report on Form 10-K."""

    ticker: str = Field(
        description="Stock ticker of the company, e.g. 'AAPL' or 'DAL'."
    )
    accession_number: str = Field(
        default="",
        description="Accession number of the filing to read, as find_filings returns it, e.g. "
        "'0000320193-25-000079'. Leave empty for the company's latest Form 10-K.",
    )
    section: str = Field(
        default="",
        description="Item of Form 10-K to read or search: '1' (business), '1A' (risk factors), '1C' "
        "(cybersecurity), '2' (properties), '3' (legal proceedings), '7' (management's discussion and "
        "analysis), '7A' (market risk), '8' (financial statements and their notes), '9A' (controls). "
        "Leave empty for the whole document.",
    )
    query: str = Field(
        default="",
        description="A few words to look for, e.g. 'operating lease maturities' or 'customer concentration'. "
        "The passages that hold most of them are returned. Leave empty to read from start_offset.",
    )
    start_offset: int = Field(
        default=0,
        description="Where to read from when no query is given: 0 for the start of the item (or of the "
        "document), or the next_offset of the previous call to read on.",
    )


class LtmFinancialsParams(BaseModel):
    """Parameters for stitched trailing-twelve-month (LTM) figures from Form 10-K and Form 10-Q XBRL facts."""

    tickers: list[str] = Field(
        description="One to six stock tickers whose trailing-twelve-month (LTM) figures to return, e.g. ['AAPL', 'DAL']."
    )


class MarketMoveParams(BaseModel):
    """Parameters for computing rate (bps) and oil/fuel (%) scenario moves from public FRED CSV series."""

    start_date: str = Field(
        default="",
        description="Scenario start date as YYYY-MM-DD, e.g. '2025-12-31'. Leave empty when passing ticker or book_id "
        "to start at the Form 10-K period end.",
    )
    end_date: str = Field(
        default="",
        description="Scenario end date as YYYY-MM-DD. Leave empty to use the latest published observation in FRED.",
    )
    ticker: str = Field(
        default="",
        description="Stock ticker whose latest Form 10-K period end sets start_date when start_date is empty, e.g. 'DAL'.",
    )
    book_id: str = Field(
        default="",
        description="Covered book identifier (next27_flagship, aero_transport, megacap_tech or defensive_consumer) whose "
        "modal Form 10-K period end sets one shared start_date across the book when start_date is empty.",
    )
    rate_series: str = Field(
        default="DGS10",
        description="FRED rate series ID ('DGS10', 'DGS2', 'DFF', 'SOFR') or 'none' to leave rate_bps at '0'.",
    )
    oil_series: str = Field(
        default="DCOILWTICO",
        description="FRED oil/fuel series ID ('DCOILWTICO', 'DCOILBRENTEU', 'WJFUELUSGULF') or 'none' to leave oil_pct at '0'.",
    )


class ComputeValue(BaseModel):
    """One named scalar or series input for compute_decimal."""

    name: str = Field(
        description="Valid Python identifier for this input (cannot collide with built-in function names), e.g. 'rev_2024'."
    )
    value: str = Field(
        default="",
        description="Single finite decimal string (e.g. '60922'). Set exactly one of value or non-empty series.",
    )
    series: list[str] = Field(
        default_factory=list,
        description="List of finite decimal strings (up to 256 items). Set exactly one of value or non-empty series.",
    )


class ComputeExpression(BaseModel):
    """One named expression evaluated in order inside compute_decimal."""

    name: str = Field(
        description="Valid Python identifier for this result (downstream expressions in the batch can reference it by name)."
    )
    expr: str = Field(
        description="Bounded arithmetic expression using +, -, *, /, **, allowlisted math functions "
        "(sum, mean, median, min, max, count, abs, round(x, n), pct_change(new, old), "
        "cagr(end_val, start_val, periods), ratio(num, den), weighted_avg(values, weights)), "
        "and/or read-only session selectors (reported(ticker, field, fy='latest'), "
        "col(field, fy='latest', tickers=None, skip_missing=False), fact(ticker, metric), prev(name))."
    )
    round_digits: int | None = Field(
        default=None,
        description="Optional ROUND_HALF_UP decimal places (-6 to 12) for the display value; null keeps the exact value.",
    )
    unit: str = Field(
        default="",
        description="Optional unit label echoed in the result (e.g. '%', 'USD millions', 'ratio', 'USD per share').",
    )

    @field_validator("round_digits", mode="before")
    @classmethod
    def _reject_bool_round_digits(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return -99
        return value


class DecimalComputeParams(BaseModel):
    """Parameters for bounded Decimal batch computation over explicit values or session tool outputs."""

    expressions: list[ComputeExpression] = Field(
        description="Ordered list of 1 to 32 named expressions evaluated sequentially in a private ROUND_HALF_UP Decimal context."
    )
    values: list[ComputeValue] = Field(
        default_factory=list,
        description="Optional explicit named scalar or series inputs copied from earlier tool outputs or the user question.",
    )


def compute_decimal(
    params: DecimalComputeParams,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Evaluate an ordered batch of bounded Decimal financial calculations with ROUND_HALF_UP precision.

    Accepts explicit named inputs under ``values`` and/or read-only semantic selectors indexed from
    prior tool outputs in the active session: ``reported(ticker, field, fy='latest')`` for
    ``get_reported_financials`` figures, ``col(field, fy='latest', tickers=None, skip_missing=False)``
    for ticker-aligned cross-issuer series, ``fact(ticker, metric)`` for
    ``lookup_statutory_filing_facts`` XBRL metrics, and ``prev(name)`` for earlier ``compute_decimal``
    results. Supports ``+``, ``-``, ``*``, ``/``, ``**`` and allowlisted functions ``sum``, ``mean``,
    ``median``, ``min``, ``max``, ``count``, ``abs``, ``round``, ``pct_change``, ``cagr``, ``ratio``,
    and ``weighted_avg``. Later expressions in the same batch read exact unrounded results of earlier
    expressions. Echoes every selector-resolved operand in ``resolved_inputs`` and omitted sparse
    entries in ``skipped_references``. Use it for multi-year cumulative growth, CAGRs, medians,
    weighted averages, ratios, sums, differences, and cross-issuer aggregations over retrieved
    figures. Do NOT use it to scale Item 7A market-risk sensitivities (use
    ``scale_disclosed_sensitivity``), to override ``not_computed`` or ``not_stitched`` refusals, or
    to compute over numbers quoted from raw filing text. Returns status="error" with
    error_code="invalid_input", "invalid_expression", "division_by_zero", or "missing_reference".
    """
    turn_index: dict[str, Any] | None = None
    if tool_context is not None:
        events: Any = None
        invocation_id = ""
        get_inv = getattr(tool_context, "get_invocation_context", None)
        if callable(get_inv):
            inv = get_inv()
            session = getattr(inv, "session", None)
            events = getattr(session, "events", None)
            invocation_id = str(getattr(inv, "invocation_id", "") or "")
        else:
            session = getattr(tool_context, "session", None)
            events = getattr(session, "events", None)
            invocation_id = str(
                getattr(tool_context, "invocation_id", "") or ""
            )
        if events is not None:
            turn_index = decimal_compute.extract_turn_index(
                events, invocation_id
            )
    return decimal_compute.evaluate_batch(
        expressions=[expr.model_dump() for expr in params.expressions],
        values=[val.model_dump() for val in params.values],
        turn_index=turn_index,
    )


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"status": "error", "error_code": code, "message": message, **extra}


def run_portfolio_shock_analysis(params: BookShockParams) -> dict[str, Any]:
    """Apply a rate and oil scenario to every holding's disclosed sensitivities and convert the result to diluted EPS.

    Returns, per holding, the pre-tax and after-tax impact in USD millions and the diluted
    EPS change in USD per share. method_notes says how each figure was obtained: the
    filing's own figure when the filing states one for the scenario move (rate_method or
    oil_method "stated"), one stated figure scaled to the move ("scaled"), a figure on the
    straight line between two stated moves ("interpolated"), or a figure computed from
    several stated ones ("derived"). Also returns extrapolation warnings (a figure scaled
    to more than 2x the move it is stated for), direction warnings (the scenario moves a
    factor in a direction for which the filing states no figure, so the stated figure is
    used with the opposite sign), non-comparable-disclosure warnings, coverage and basis
    notes (a derived figure, or a factor for which the filing gives no convertible amount,
    in which case its disclosed basis and amount are null and its impact is 0), the quoted
    source passage behind every figure with the link (url) and accession number of its
    filing when the data is filing-sourced, and the 1st-to-3rd-order disclosed
    customer/supplier links. portfolio_totals gives the book total in two parts that add up
    to it: stated_pre_tax_impact_m and stated_after_tax_impact_m (figures the filings state
    for exactly this move) and estimated_pre_tax_impact_m and estimated_after_tax_impact_m
    (figures this tool scaled, interpolated or derived), with the number of holdings behind
    each part and the number that add nothing. Use it for any rate or oil shock question about a covered
    book. Do not use it for a passage the user pastes (use scale_disclosed_sensitivity) or
    for period-over-period filing changes (use evaluate_book_filing_deltas). Returns
    status="error" for an unknown book or a non-numeric shock.
    """
    try:
        result = fsi_engine.analyze_book(
            params.book_id, rate_bps=params.rate_bps, oil_pct=params.oil_pct
        )
    except ValueError as exc:
        return _error("unknown_book", str(exc))
    except ArithmeticError:
        return _error(
            "invalid_input",
            "rate_bps and oil_pct must be plain decimal numbers, e.g. '25' or '-20'.",
        )
    out = dict(result)
    if isinstance(out.get("contagion_graph"), dict):
        contagion = dict(out["contagion_graph"])
        contagion.pop("bigquery_gql", None)
        out["contagion_graph"] = contagion
    return {"status": "ok", **out}


def lookup_statutory_filing_facts(params: TickerLookupParams) -> dict[str, Any]:
    """Return the XBRL metrics, Item 7A market-risk disclosures, and static supply-chain links for one or more covered tickers.

    Accepts either a single ``ticker`` or a batch ``tickers`` (1 to 20 tickers, or ``['ALL']``
    for the full covered universe), with optional ``factor`` filtering (``'interest_rate'`` or
    ``'commodity_oil'``) and ``sections`` projection (any subset of ``'xbrl'``, ``'filing'``,
    ``'sensitivities'``, ``'supply_chain_links'``). Returns revenue and long-term debt (USD
    millions), effective tax rate (fraction), diluted shares (millions), diluted EPS (USD per
    share) with the XBRL tag and period behind each, the rate and oil disclosure records (status,
    notes and quoted passages, the first passage being the one a figure comes from), static
    disclosed customer/supplier links, the filing's accession number and URL when the data is
    filing-sourced, and the source posture of the data. Use it to inspect one or more issuers or
    to audit static Item 7A disclosures and supply-chain relationships across the covered universe
    without running a shock scenario. Do not use it to compute a scenario (use
    run_portfolio_shock_analysis). Returns status="error" with error_code="not_in_coverage" when
    none of the requested tickers are covered, or error_code="invalid_input" for invalid arguments;
    never supply figures from memory.
    """
    single = params.ticker.strip().upper()
    batch = list(
        dict.fromkeys(
            str(t).strip().upper() for t in params.tickers if str(t).strip()
        )
    )
    factor = params.factor.strip().lower()

    if any(not str(s).strip() for s in params.sections):
        return _error(
            "invalid_input",
            f"Empty section name in sections. Valid sections: {sorted(edgar_xbrl_mcp.VALID_SECTIONS)}.",
        )
    sections_set = {str(s).strip().lower() for s in params.sections}

    if not single and not batch:
        return _error(
            "invalid_input",
            "Provide either ticker or tickers (1 to 20 tickers, or ['ALL']).",
        )
    if single and batch:
        return _error(
            "invalid_input", "Provide either ticker or tickers, not both."
        )
    if "ALL" in batch and len(batch) > 1:
        return _error(
            "invalid_input",
            "tickers=['ALL'] cannot be combined with specific tickers.",
        )
    if len(batch) > MAX_REPORTED_QUERY_TICKERS:
        return _error(
            "invalid_input",
            f"Give between 1 and {MAX_REPORTED_QUERY_TICKERS} tickers (or ['ALL']).",
        )
    if factor not in edgar_xbrl_mcp.VALID_FACTORS:
        return _error(
            "invalid_input",
            f"Unknown factor {params.factor!r}. Valid factors: 'interest_rate', 'commodity_oil', or empty.",
        )
    if not sections_set <= edgar_xbrl_mcp.VALID_SECTIONS:
        unknown = sorted(sections_set - edgar_xbrl_mcp.VALID_SECTIONS)
        return _error(
            "invalid_input",
            f"Unknown section(s): {unknown}. Valid sections: {sorted(edgar_xbrl_mcp.VALID_SECTIONS)}.",
        )

    if single:
        try:
            fact = edgar_xbrl_mcp.lookup_single_projected_xbrl_and_item7a(
                single,
                factor=factor,
                sections=sections_set or None,
            )
        except KeyError:
            covered = sorted(fsi_engine.load_sample_book()["companies"])
            return _error(
                "not_in_coverage",
                f"Ticker '{single}' is not in the covered universe.",
                covered_tickers=covered,
            )
        return {"status": "ok", **fact}

    result = edgar_xbrl_mcp.lookup_companies_xbrl_and_item7a(
        batch,
        factor=factor,
        sections=sections_set or None,
    )
    if batch != ["ALL"] and len(result["not_in_coverage"]) == len(batch):
        return _error(
            "not_in_coverage",
            f"None of the requested tickers ({', '.join(result['not_in_coverage'])}) are in the covered universe.",
            covered_tickers=result["covered_tickers"],
            not_in_coverage=result["not_in_coverage"],
        )
    return {"status": "ok", **result}


def evaluate_book_filing_deltas(params: FilingDeltaParams) -> dict[str, Any]:
    """Report one period-over-period change per issuer from its latest filing (the-watcher).

    Returns, per issuer, a metric with its prior and current value and the change, and
    where the two values come from: basis="filing_passage" (one quoted passage of the
    current filing states both periods; the passage is returned) or basis="xbrl"
    (long-term debt in USD millions at two balance-sheet dates). Credit rubric scores (1-5
    for leverage, liquidity, margin resilience and covenant risk, plus a composite and a
    descriptive stance) are returned only when the dataset carries them; otherwise
    credit_scores is null and rubric_status is "not_scored", and scores must not be
    supplied from elsewhere. Also returns the rendered the-watcher markdown. A stance is a
    description of disclosed trends, not a rating or a recommendation. Use it for "what
    changed since the prior period" questions. Do not use it for scenario shocks (use
    run_portfolio_shock_analysis). Returns status="error" for an unknown book.
    """
    try:
        result = filing_compare.evaluate_book_deltas(params.book_id)
    except ValueError as exc:
        return _error("unknown_book", str(exc))
    return {"status": "ok", **result}


def scale_disclosed_sensitivity(
    params: SensitivityScalingParams,
) -> dict[str, Any]:
    """Scale one disclosed sensitivity from a passage the user supplied and convert it to diluted EPS.

    Extract the disclosed basis and the signed annual pre-tax income impact from the
    passage, give the amount as the passage writes it with its unit
    (disclosed_pre_tax_impact and disclosed_impact_unit), then call this tool; never do
    the arithmetic or the unit conversion yourself. Returns the amount in USD millions
    that was used (disclosed_pre_tax_impact_m), the scaling
    multiple, the scaled pre-tax and after-tax impact in USD millions, the diluted EPS
    change in USD per share, an extrapolation warning when the shock is more than 2x the
    disclosed basis, a direction warning when the shock is in the opposite direction to
    the disclosed move (the figure then assumes the opposite move has the opposite effect,
    which holds only if the passage states the sensitivity for either direction), and a
    non-comparable warning when income_statement_comparable is false. The notes explain
    each warning, and say when the tool converted the unit. Do not use it for covered books
    (use run_portfolio_shock_analysis). Returns
    status="error" with error_code="invalid_input" for non-numeric or out-of-range inputs,
    an unknown unit, no amount, or two amounts that disagree.
    """
    as_written, in_millions = (
        params.disclosed_pre_tax_impact.strip(),
        params.disclosed_pre_tax_impact_m.strip(),
    )
    notes: list[str] = []
    if as_written:
        try:
            converted = fsi_engine.usd_millions(
                as_written, params.disclosed_impact_unit
            )
        except ValueError as exc:
            return _error("invalid_input", str(exc))
        try:
            agrees = Decimal(in_millions) == converted
        except InvalidOperation:
            agrees = False
        if not agrees:
            return _error(
                "invalid_input",
                f"disclosed_pre_tax_impact {as_written!r} {params.disclosed_impact_unit} is USD "
                f"{fsi_engine.plain_decimal_text(converted)} million, but disclosed_pre_tax_impact_m is "
                f"{in_millions!r}. Give the amount one way only.",
            )
        unit = params.disclosed_impact_unit.strip().lower()
        if converted != Decimal(as_written.replace(",", "")):
            notes.append(
                f"Units: the tool converted {as_written} ({unit} of USD) to USD "
                f"{fsi_engine.plain_decimal_text(converted)} million before scaling."
            )
    elif not in_millions:
        return _error(
            "invalid_input",
            "Give the disclosed pre-tax impact: disclosed_pre_tax_impact as the passage writes it, with "
            "disclosed_impact_unit ('dollars', 'thousands', 'millions' or 'billions').",
        )
    try:
        result = fsi_engine.scale_disclosed_sensitivity(
            disclosed_basis=params.disclosed_basis,
            disclosed_pre_tax_impact_m=in_millions,
            scenario_shock=params.scenario_shock,
            effective_tax_rate=params.effective_tax_rate,
            diluted_shares_m=params.diluted_shares_m,
            income_statement_comparable=params.income_statement_comparable,
        )
    except ValueError as exc:
        return _error("invalid_input", str(exc))
    return {
        "status": "ok",
        **result,
        "disclosed_pre_tax_impact_m": in_millions,
        "notes": [*notes, *result["notes"]],
    }


def export_formula_workbook(params: WorkbookExportParams) -> dict[str, Any]:
    """Write the formula-linked .xlsx model for a covered book and scenario to the local _output folder.

    Returns the file path, its size in bytes, the number of holdings, the number of live
    formula cells and whether they reference the Scenario_Control sheet. Use it when the
    user asks for the spreadsheet model. It writes a local .xlsx file only and overwrites
    the previous export for the same book and scenario; it does not create a Google Sheet
    and does not upload anything. Returns status="error" for an unknown book or a
    non-numeric shock.
    """
    try:
        xlsx_bytes, grid = model_exporter.export_workbook_bytes(
            params.book_id, rate_bps=params.rate_bps, oil_pct=params.oil_pct
        )
    except ValueError as exc:
        return _error("unknown_book", str(exc))
    except ArithmeticError:
        return _error(
            "invalid_input",
            "rate_bps and oil_pct must be plain decimal numbers, e.g. '25' or '-20'.",
        )

    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_tag = re.sub(
        r"[^0-9A-Za-z.+-]", "_", f"rate{params.rate_bps}_oil{params.oil_pct}"
    )
    path = out_dir / f"fsi_{params.book_id}_{scenario_tag}.xlsx"
    path.write_bytes(xlsx_bytes)
    stats = model_exporter.inspect_xlsx_formulas(xlsx_bytes)
    return {
        "status": "ok",
        "path": str(path),
        "bytes": len(xlsx_bytes),
        "holdings": len(grid["rows"]),
        "formula_cell_count": stats["formula_cell_count"],
        "has_scenario_sheet_refs": stats["has_scenario_sheet_refs"],
        "sheets": list(WORKBOOK_SHEETS),
    }


def _reported_views(
    requested: list[str],
    years: int,
    *,
    fields: set[str] | None = None,
    max_live_fetches: int | None = MAX_LIVE_SEC_FETCHES_PER_CALL,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Look each requested company up once. Returns the company views and the companies that could not be returned."""
    bundle = reported_financials.load_bundle()
    live_enabled = sec_lookup.live_lookup_enabled()
    live_attempts = 0
    views: list[dict[str, Any]] = []
    not_available: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in requested:
        try:
            symbol = sec_lookup.normalise_ticker(raw)
        except sec_lookup.LookupUnavailable as exc:
            not_available.append(
                {
                    "ticker": raw.upper()[:12],
                    "reason": exc.reason,
                    "message": exc.message,
                }
            )
            continue
        if symbol in seen:
            continue
        seen.add(symbol)

        capped_this_ticker = (
            live_enabled
            and max_live_fetches is not None
            and live_attempts >= max_live_fetches
        )
        allow_live = False if capped_this_ticker else live_enabled
        try:
            record, origin = sec_lookup.lookup(
                symbol, live=allow_live, bundle=bundle
            )
        except sec_lookup.LookupUnavailable as exc:
            if capped_this_ticker and exc.reason == sec_lookup.REASON_LIVE_OFF:
                not_available.append(
                    {
                        "ticker": raw.upper()[:12],
                        "reason": "live_fetch_limit_exceeded",
                        "message": (
                            f"Live SEC lookup cap ({max_live_fetches} uncached issuers per call) exceeded; "
                            "request remaining uncached tickers in a follow-up call."
                        ),
                    }
                )
            else:
                if allow_live and exc.reason not in (
                    sec_lookup.REASON_INVALID_TICKER,
                    sec_lookup.REASON_LIVE_OFF,
                    sec_lookup.REASON_BAD_RECORD,
                ):
                    live_attempts += 1
                not_available.append(
                    {
                        "ticker": raw.upper()[:12],
                        "reason": exc.reason,
                        "message": exc.message,
                    }
                )
            continue
        if origin == sec_lookup.ORIGIN_LIVE:
            live_attempts += 1
        views.append(
            reported_financials.company_view(
                record, years=years, origin=origin, fields=fields
            )
        )
    return views, not_available


def get_reported_financials(params: ReportedFinancialsParams) -> dict[str, Any]:
    """Return reported annual figures for one to twenty companies from SEC XBRL data, with growth and margins computed in Python.

    Returns, for each ticker and each of its latest fiscal years: revenue, cost of revenue,
    gross profit, R&D, operating income, interest expense, pre-tax income, income tax, net
    income, operating cash flow, capital expenditure, dividends, share repurchases, cash,
    total assets, total liabilities, shareholders' equity and long-term debt in USD
    millions, diluted EPS in USD per share, diluted shares in millions and the effective
    tax rate, each with the accession number of the Form 10-K it was taken from and, under
    tags, its XBRL tag; computed year-over-year changes, growth rates, margins and free
    cash flow; the line items the company does not tag (not_tagged) and the metrics that
    could not be computed, with the reason (not_computed); and a comparison of each
    company's latest fiscal year (included for 2-6 tickers or whenever ``fields`` is
    specified). Pass ``fields`` (e.g. ``['revenue', 'operating_margin_pct']``) and
    ``fiscal_years=1`` for compact multi-company screens while preserving full XBRL tags and
    Form 10-K filing provenance. When ``fiscal_years`` is omitted, defaults to 3 for 1-6
    tickers and 1 for 7-20 tickers. Use it for any question about reported results, growth,
    margins, cash flow or debt, for one company, a peer group, or up to 20 issuers. Do not
    use it for market-risk sensitivities (use lookup_statutory_filing_facts or
    run_portfolio_shock_analysis). It holds no share prices, valuation multiples, consensus
    estimates, guidance or quarterly figures. A company outside the bundled set is read from
    SEC EDGAR only when live lookups are switched on (up to 6 uncached live SEC fetches per
    call); otherwise it is listed under not_available with its reason and no figures.
    Returns status="error" with error_code="invalid_input" for an empty or oversized ticker
    list, invalid field keys, or a fiscal_years value outside 1 to 3, and
    error_code="not_available" when none of the requested companies could be returned.
    """
    deduped: list[str] = []
    seen_raw: set[str] = set()
    for raw in params.tickers:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = cleaned.upper().replace(".", "-")
        if key not in seen_raw:
            seen_raw.add(key)
            deduped.append(cleaned)
    if not deduped or len(deduped) > MAX_REPORTED_QUERY_TICKERS:
        return _error(
            "invalid_input",
            f"Give between 1 and {MAX_REPORTED_QUERY_TICKERS} tickers.",
        )

    if params.fiscal_years is None:
        years = (
            reported_financials.MAX_VIEW_YEARS
            if len(deduped) <= MAX_WORKBOOK_TICKERS
            else 1
        )
    else:
        years = params.fiscal_years
    if not 1 <= years <= reported_financials.MAX_VIEW_YEARS:
        return _error(
            "invalid_input",
            f"fiscal_years must be between 1 and {reported_financials.MAX_VIEW_YEARS}.",
        )

    try:
        selected_fields = reported_financials.validate_fields(params.fields)
    except ValueError as exc:
        return _error("invalid_input", str(exc))

    active_fields = selected_fields or None
    views, not_available = _reported_views(deduped, years, fields=active_fields)
    if not views:
        return _error(
            "not_available",
            "None of the requested companies could be returned.",
            not_available=not_available,
        )
    result: dict[str, Any] = {
        "status": "ok",
        "basis": reported_financials.BASIS_NOTE,
        **reported_financials.legends(fields=active_fields),
        "companies": views,
        "not_available": not_available,
    }
    if len(views) > 1 and (
        len(deduped) <= MAX_WORKBOOK_TICKERS or bool(selected_fields)
    ):
        result["comparison"] = {
            "note": "Each row is that company's latest fiscal year; fiscal years can end on different dates.",
            "rows": reported_financials.comparison_rows(
                views, fields=active_fields
            ),
        }
    return result


def write_scenario_to_sheet(params: BookShockParams) -> dict[str, Any]:
    """Write the live-formula rate and oil model for a covered book into the configured Google Sheet.

    Replaces the Sheet's two tabs Scenario_Control and Portfolio_Shock_Model with the filing
    inputs and live formulas for the given scenario, then reads the computed cells back and
    compares them with the Python engine. Returns the Sheet's link and title, the book and
    scenario written, the two cells the user may change (rate in basis points, oil in
    percent), the number of holdings, cells and formula cells written, and a reconciliation:
    rows checked, rows matching, and every input cell or computed cell that differs. It
    returns no impact figures; call run_portfolio_shock_analysis for those. Use it when the
    user asks to put, build or refresh the scenario model in the Google Sheet. Do not use it
    for a downloadable file (use export_formula_workbook). It writes only to the one Sheet
    the deployment is configured with, it cannot create or share a spreadsheet, and anything
    typed into those two tabs is replaced. Returns status="error" with
    error_code="sheet_not_configured" when no Sheet is configured,
    "sheet_permission_denied" or "sheet_not_found" when the Sheet is not shared with the
    skill's identity, "sheets_unreachable" or "sheets_api_error" for other failures,
    "unknown_book" for an unknown book and "invalid_input" for a non-numeric shock.
    """
    try:
        result = sheets_sync.write_scenario(
            sheets_sync.client_from_env(),
            params.book_id,
            params.rate_bps,
            params.oil_pct,
            pace_seconds=sheets_sync.row_pace_seconds(),
        )
    except sheets_sync.SheetsError as exc:
        return _error(exc.code, str(exc))
    except ValueError as exc:
        return _error("unknown_book", str(exc))
    except ArithmeticError:
        return _error(
            "invalid_input",
            "rate_bps and oil_pct must be plain decimal numbers, e.g. '25' or '-20'.",
        )
    return {"status": "ok", **result}


def read_scenario_from_sheet(params: SheetReadParams) -> dict[str, Any]:
    """Read the scenario the user set in the configured Google Sheet and check the Sheet against the filing data.

    Reads the rate (basis points) and oil (percent) cells of the Scenario_Control tab,
    recomputes the book in Python for those two values and compares the Sheet with that
    result. Returns the Sheet's link and title, the book, the two scenario values as decimal
    strings, and a reconciliation: rows checked, rows matching, edited_inputs (input cells
    whose value no longer equals the filing data) and mismatches (computed cells that differ
    from the engine by more than rounding). It returns no impact figures: after it, call
    run_portfolio_shock_analysis with the returned book_id, rate_bps and oil_pct and answer
    from that. Use it when the user says they changed the Sheet, or asks what the Sheet
    shows now. Do not use it to write (use write_scenario_to_sheet). Returns status="error"
    with error_code="sheet_not_configured" when no Sheet is configured, "sheet_has_no_model"
    when the model was never written to the Sheet, "invalid_sheet_scenario" when a scenario
    cell is not a number, "sheet_permission_denied", "sheet_not_found", "sheets_unreachable"
    or "sheets_api_error" when the Sheet cannot be read, and "unknown_book" for an unknown
    book.
    """
    try:
        result = sheets_sync.read_scenario(
            sheets_sync.client_from_env(), params.book_id or None
        )
    except sheets_sync.SheetsError as exc:
        return _error(exc.code, str(exc))
    except ValueError as exc:
        return _error("unknown_book", str(exc))
    return {"status": "ok", **result}


class ReportedRequestError(ValueError):
    """The requested companies cannot be written. ``code`` is the error code a tool returns for it."""

    def __init__(
        self,
        code: str,
        message: str,
        not_available: list[dict[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.not_available = list(not_available or [])


def workbook_views(
    tickers: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Views holding every fiscal year on record for one to six companies, and the companies that could not be returned.

    Raises:
        ReportedRequestError: No ticker or more than six (``invalid_input``), or none of the
            requested companies could be returned (``not_available``).
    """
    requested = [
        str(ticker).strip() for ticker in tickers if str(ticker).strip()
    ]
    if not requested or len(requested) > MAX_REPORTED_TICKERS:
        raise ReportedRequestError(
            "invalid_input",
            f"Give between 1 and {MAX_REPORTED_TICKERS} tickers.",
        )
    views, not_available = _reported_views(
        requested, reported_financials.KEEP_FISCAL_YEARS
    )
    if not views:
        raise ReportedRequestError(
            "not_available",
            "None of the requested companies could be returned.",
            not_available,
        )
    return views, not_available


def _reported_request_error(exc: ReportedRequestError) -> dict[str, Any]:
    extra = {"not_available": exc.not_available} if exc.not_available else {}
    return _error(exc.code, str(exc), **extra)


def export_reported_workbook(params: ReportedWorkbookParams) -> dict[str, Any]:
    """Write the reported annual figures of one to six companies to a formula-linked .xlsx workbook in the local _output folder.

    The workbook has four sheets: Reported_Figures (every reported line item for each fiscal
    year on record, up to four per company), Metrics (growth, margins and free cash flow as
    live formulas whose saved values are the figures computed in Python; a metric that could
    not be computed shows its reason), Comparison (each company's latest fiscal year) and
    Sources (the XBRL tag, accession number, form and filing date of every value). Returns
    the file path, its size in bytes, the tickers written, the number of company-year rows,
    the number of live formula cells, the sheet names and any company that could not be
    returned (not_available, with the reason). It returns no figures; call
    get_reported_financials for the numbers. Use it when the user asks for reported figures
    or a peer comparison as a spreadsheet, a workbook or an Excel file. Do not use it for the
    rate and oil scenario model (use export_formula_workbook) or for the Google Sheet (use
    write_reported_figures_to_sheet). It writes a local .xlsx file only and overwrites the
    previous export for the same tickers. Returns status="error" with
    error_code="invalid_input" for an empty or oversized ticker list and
    error_code="not_available" when none of the requested companies could be returned.
    """
    try:
        views, not_available = workbook_views(params.tickers)
    except ReportedRequestError as exc:
        return _reported_request_error(exc)
    xlsx_bytes, grid = reported_workbook.export_workbook_bytes(views)
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = re.sub(
        r"[^0-9A-Za-z]", "_", "_".join(view["ticker"] for view in views)
    )
    path = out_dir / f"fsi_reported_{tag}.xlsx"
    path.write_bytes(xlsx_bytes)
    return {
        "status": "ok",
        "path": str(path),
        "bytes": len(xlsx_bytes),
        "companies": [view["ticker"] for view in views],
        "company_year_rows": sum(
            len(company["rows"]) for company in grid["companies"]
        ),
        "formula_cell_count": sum(
            reported_workbook.inspect_workbook(xlsx_bytes).values()
        ),
        "sheets": list(reported_workbook.SHEETS),
        "not_available": not_available,
    }


def write_reported_figures_to_sheet(
    params: ReportedWorkbookParams,
) -> dict[str, Any]:
    """Write the reported annual figures of one to six companies into the configured Google Sheet.

    Replaces the Sheet's four tabs Reported_Figures, Metrics, Comparison and Sources with
    the reported line items for each fiscal year on record, growth and margins as live
    formulas, each company's latest fiscal year side by side, and the XBRL tag and filing of
    every value; then reads the cells the Sheet computed and compares them with the figures
    computed in Python. Returns the Sheet's link and title, the link of the Comparison tab,
    the tickers written, the number of company-year rows, cells and formula cells written,
    a reconciliation (cells checked, cells matching and every cell that differs) and any
    company that could not be returned (not_available, with the reason). It returns no
    figures; call get_reported_financials for the numbers. Use it when the user asks to put
    reported figures or a peer comparison into the Google Sheet. Do not use it for the rate
    and oil scenario model (use write_scenario_to_sheet) or for a downloadable file (use
    export_reported_workbook). It writes only to the one Sheet the deployment is configured
    with, it cannot create or share a spreadsheet, and anything typed into those four tabs is
    replaced. Returns status="error" with error_code="sheet_not_configured" when no Sheet is
    configured, "invalid_input" for an empty or oversized ticker list, "not_available" when
    none of the requested companies could be returned, "sheet_permission_denied" or
    "sheet_not_found" when the Sheet is not shared with the skill's identity, and
    "sheets_unreachable" or "sheets_api_error" for other failures.
    """
    try:
        # Asked for first: without a Sheet there is no reason to look any company up.
        client = sheets_sync.client_from_env()
    except sheets_sync.SheetsError as exc:
        return _error(exc.code, str(exc))
    try:
        views, not_available = workbook_views(params.tickers)
    except ReportedRequestError as exc:
        return _reported_request_error(exc)
    try:
        result = sheets_reported.write_reported(
            client, views, pace_seconds=sheets_sync.row_pace_seconds()
        )
    except sheets_sync.SheetsError as exc:
        return _error(exc.code, str(exc))
    return {"status": "ok", **result, "not_available": not_available}


def find_filings(params: FilingListParams) -> dict[str, Any]:
    """List a company's latest annual reports on Form 10-K as SEC EDGAR indexes them, newest first.

    Returns the company's name and CIK and, for each filing, its form (10-K, a
    transition-period 10-KT, or an amendment 10-K/A), accession number, filing date, the
    period it reports on, the link to its primary document and whether that document is
    already stored here; also when the index was retrieved. Use it when the user asks which
    annual reports a company has filed, or wants a filing other than the latest one, and pass
    an accession number it returns to read_filing_text. Do not use it for reported figures
    (use get_reported_financials); it returns no text and no figures. It lists annual reports
    only, not Forms 10-Q or 8-K, and only those on SEC's index of the company's recent
    filings. It reads SEC EDGAR, which happens only when live lookups are switched on; a list
    fetched earlier is reused for a day. Returns status="error" with
    error_code="invalid_input" for a limit outside 1 to 10, "invalid_ticker" or
    "unknown_ticker" for a ticker SEC does not list, "live_lookup_disabled" when lookups are
    off and no list is stored, "sec_contact_missing" when no contact is declared,
    "no_form_10k_on_index" when the company files no Form 10-K, and "sec_unavailable" or
    "not_on_sec_edgar" when SEC EDGAR cannot supply the index.
    """
    try:
        result = filing_text.find_filings(params.ticker, params.limit)
    except sec_lookup.LookupUnavailable as exc:
        return _error(exc.reason, exc.message)
    return {"status": "ok", **result}


def read_filing_text(params: FilingTextParams) -> dict[str, Any]:
    """Read part of the text of a company's annual report on Form 10-K, taken from SEC EDGAR.

    Returns passages of the filing under windows, each with its text, its character offsets
    and the item of the form it lies in. With a query, up to three passages that hold most
    of the query's words; without one, a single passage of about 6,000 characters starting
    at start_offset, with next_offset to read on (null at the end). Also returns the
    filing's form, accession number, filing date, period, link (url), the SHA-256 of the
    stored document, when it was retrieved, the items located by their heading lines
    (sections_found) and notes. A table row is one line with its cells joined by " | ". Use
    it for any question about what the filing says: the business, risk factors, legal
    proceedings, management's discussion and analysis, accounting policies or a note to the
    financial statements. Do not use it for reported figures, growth or margins (use
    get_reported_financials) or for a rate or oil scenario (use
    run_portfolio_shock_analysis); it computes nothing, and numbers in its text are to be
    quoted, not calculated with. It reads SEC EDGAR, which happens only when live lookups
    are switched on, and stores the document; a stored document is read without asking SEC.
    Returns status="error" with error_code="invalid_input" for a malformed accession number,
    item, query or offset, "invalid_ticker" or "unknown_ticker" for a ticker SEC does not
    list, "unknown_accession_number" for a filing not among the company's annual reports,
    "section_not_found" when the item has no heading line in the document (search with a
    query instead), "live_lookup_disabled" when lookups are off and the document is not
    stored, "sec_contact_missing" when no contact is declared, "no_form_10k_on_index",
    "document_has_no_text", "stored_document_failed_hash_check", and "sec_unavailable" or
    "not_on_sec_edgar" when SEC EDGAR cannot supply the document.
    """
    try:
        result = filing_text.read_filing_text(
            params.ticker,
            accession_number=params.accession_number,
            section=params.section,
            query=params.query,
            start_offset=params.start_offset,
        )
    except sec_lookup.LookupUnavailable as exc:
        return _error(exc.reason, exc.message)
    return {"status": "ok", **result}


def get_ltm_financials(params: LtmFinancialsParams) -> dict[str, Any]:
    """Return trailing-twelve-month (LTM) financials stitched from each company's latest Form 10-K and Form 10-Q XBRL facts.

    Applies LTM = latest Form 10-K annual + current Form 10-Q year-to-date - comparative
    prior-year-to-date from that same Form 10-Q, in exact Decimal arithmetic, for USD-million
    flow items only (revenue, expenses, operating income, net income, operating cash flow,
    capital expenditure, dividends, share repurchases), requiring a single US-GAAP XBRL tag
    across all three legs. Non-additive items (diluted_eps, diluted_shares, effective_tax_rate)
    are never summed and appear under not_stitched with their reason. Balance-sheet items are
    reported as of the latest period end under balance_sheet, never summed. Also computes LTM
    margins, effective tax rate and free cash flow under computed, and cites every Form 10-K
    and Form 10-Q accession number with its SEC EDGAR archive index link (url). When no Form
    10-Q is newer than the latest Form 10-K, ltm_status is "annual_is_latest" and the Form
    10-K annual period is returned directly. Reads SEC EDGAR when live lookups are switched on
    and stores the hash-checked record locally. Returns status="error" with
    error_code="invalid_input" for an empty or oversized ticker list, "invalid_ticker" or
    "unknown_ticker" for an unknown ticker, "live_lookup_disabled" when lookups are off and no
    record is stored, "sec_contact_missing" when SEC_EDGAR_USER_AGENT is not set,
    "no_form_10k_us_gaap_facts", "stored_record_failed_hash_check", and "sec_unavailable".
    """
    try:
        result = ltm_financials.get_ltm_financials(
            params.tickers, max_tickers=MAX_REPORTED_TICKERS
        )
    except ValueError as exc:
        return _error("invalid_input", str(exc))
    except sec_lookup.LookupUnavailable as exc:
        return _error(exc.reason, exc.message)
    return {"status": "ok", **result}


def get_market_move(params: MarketMoveParams) -> dict[str, Any]:
    """Compute interest-rate (bps) and oil/fuel (%) scenario shocks from keyless public FRED CSV series.

    Reads allowlisted FRED series (rates: DGS10, DGS2, DFF, SOFR; oil/fuel: DCOILWTICO,
    DCOILBRENTEU, WJFUELUSGULF; or 'none' to omit one leg) over a date window and returns
    scenario_inputs (rate_bps, oil_pct) ready to pass to run_portfolio_shock_analysis or
    scale_disclosed_sensitivity, plus each series' start and end observation dates and values,
    formula, FRED CSV source_url, SHA-256 of the stored CSV, retrieval timestamp,
    source_posture ("public_market_series", never "authoritative_filing") and notes. When
    start_date is omitted, resolves it from ticker's latest Form 10-K period end or from the
    modal Form 10-K period end of book_id (one shared shock across the book, noting any
    holdings with other fiscal year-ends). Holiday and weekend dates roll back up to 10
    calendar days to the prior published observation and record a note. Returns status="error"
    with error_code="invalid_input", "market_lookup_disabled", "fred_unavailable",
    "stored_series_failed_hash_check", "no_observation_in_window" or "start_date_unavailable".
    """
    try:
        result = market_data.get_market_move(
            start_date=params.start_date,
            end_date=params.end_date,
            ticker=params.ticker,
            book_id=params.book_id,
            rate_series=params.rate_series,
            oil_series=params.oil_series,
        )
    except market_data.MarketDataUnavailable as exc:
        return _error(exc.reason, exc.message)
    return {"status": "ok", **result}


_OkKeysSpec = list[str] | tuple[list[str], ...]
_ToolSpec = tuple[
    Callable[..., dict[str, Any]], type[BaseModel], _OkKeysSpec, dict[str, bool]
]

# name -> (function, parameter model, keys always present when status == "ok", MCP annotations)
_TOOL_SPECS: dict[str, _ToolSpec] = {
    "run_portfolio_shock_analysis": (
        run_portfolio_shock_analysis,
        BookShockParams,
        [
            "scenario",
            "portfolio_totals",
            "holdings",
            "contagion_graph",
            "governance",
        ],
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
    "lookup_statutory_filing_facts": (
        lookup_statutory_filing_facts,
        TickerLookupParams,
        (
            [
                "ticker",
                "name",
                "cik",
                "filing_doc_id",
                "excerpt_sha256",
                "source_posture",
            ],
            ["source_posture", "companies", "not_in_coverage"],
        ),
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
    "evaluate_book_filing_deltas": (
        evaluate_book_filing_deltas,
        FilingDeltaParams,
        ["book_id", "book_label", "rows", "watcher_markdown"],
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
    "scale_disclosed_sensitivity": (
        scale_disclosed_sensitivity,
        SensitivityScalingParams,
        [
            "disclosed_pre_tax_impact_m",
            "multiplier",
            "scaled_pre_tax_m",
            "after_tax_m",
            "eps_delta",
            "extrapolation_warning",
            "direction_warning",
            "non_comparable_warning",
            "notes",
        ],
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
    "export_formula_workbook": (
        export_formula_workbook,
        WorkbookExportParams,
        [
            "path",
            "bytes",
            "holdings",
            "formula_cell_count",
            "has_scenario_sheet_refs",
            "sheets",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
    # Reads SEC EDGAR when live lookups are on (open world) and then stores the reduced record locally.
    "get_reported_financials": (
        get_reported_financials,
        ReportedFinancialsParams,
        [
            "basis",
            "line_items",
            "computed_metrics",
            "companies",
            "not_available",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    # Replaces the content of two tabs of the one configured Sheet, hence destructive.
    "write_scenario_to_sheet": (
        write_scenario_to_sheet,
        BookShockParams,
        [
            "sheet_url",
            "book_id",
            "scenario",
            "scenario_cells",
            "tabs_written",
            "cells_written",
            "holdings",
            "formula_cells",
            "reconciliation",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    "read_scenario_from_sheet": (
        read_scenario_from_sheet,
        SheetReadParams,
        ["sheet_url", "book_id", "scenario", "reconciliation"],
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    # Writes a local file; reads SEC EDGAR when live lookups are on.
    "export_reported_workbook": (
        export_reported_workbook,
        ReportedWorkbookParams,
        [
            "path",
            "bytes",
            "companies",
            "company_year_rows",
            "formula_cell_count",
            "sheets",
            "not_available",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    # Replaces the content of four tabs of the one configured Sheet, hence destructive.
    "write_reported_figures_to_sheet": (
        write_reported_figures_to_sheet,
        ReportedWorkbookParams,
        [
            "sheet_url",
            "tabs_written",
            "companies",
            "company_year_rows",
            "cells_written",
            "formula_cells",
            "reconciliation",
            "not_available",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    "compute_decimal": (
        compute_decimal,
        DecimalComputeParams,
        [
            "rounding",
            "results",
            "resolved_inputs",
            "skipped_references",
            "resolved_inputs_truncated",
        ],
        {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    ),
}

AGENT_TOOLS: list[Callable[..., dict[str, Any]]] = [
    spec[0] for spec in _TOOL_SPECS.values()
]
PARAM_MODELS: dict[str, type[BaseModel]] = {
    name: spec[1] for name, spec in _TOOL_SPECS.items()
}

# Tools that read filing text from SEC EDGAR. They are kept apart from the evaluated tools above: the agent
# has them only when live lookups are switched on (scripts/agent.py), and the evaluation runs with lookups
# off. Both store what they fetch locally, hence not read-only.
_FILING_TEXT_TOOL_SPECS: dict[
    str,
    tuple[
        Callable[..., dict[str, Any]],
        type[BaseModel],
        list[str],
        dict[str, bool],
    ],
] = {
    "find_filings": (
        find_filings,
        FilingListParams,
        ["ticker", "name", "cik", "source_url", "retrieved_at_utc", "filings"],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
    "read_filing_text": (
        read_filing_text,
        FilingTextParams,
        [
            "ticker",
            "form",
            "accession_number",
            "doc_id",
            "url",
            "sha256",
            "retrieved_at_utc",
            "source_posture",
            "sections_found",
            "windows",
            "next_offset",
            "notes",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
}
FILING_TEXT_TOOLS: list[Callable[..., dict[str, Any]]] = [
    spec[0] for spec in _FILING_TEXT_TOOL_SPECS.values()
]

_LTM_TOOL_SPECS: dict[
    str,
    tuple[
        Callable[..., dict[str, Any]],
        type[BaseModel],
        list[str],
        dict[str, bool],
    ],
] = {
    "get_ltm_financials": (
        get_ltm_financials,
        LtmFinancialsParams,
        [
            "basis",
            "line_items",
            "computed_metrics",
            "companies",
            "not_available",
        ],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
}
LTM_TOOLS: list[Callable[..., dict[str, Any]]] = [
    spec[0] for spec in _LTM_TOOL_SPECS.values()
]

_MARKET_DATA_TOOL_SPECS: dict[
    str,
    tuple[
        Callable[..., dict[str, Any]],
        type[BaseModel],
        list[str],
        dict[str, bool],
    ],
] = {
    "get_market_move": (
        get_market_move,
        MarketMoveParams,
        ["source_posture", "window", "scenario_inputs", "series", "notes"],
        {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    ),
}
MARKET_DATA_TOOLS: list[Callable[..., dict[str, Any]]] = [
    spec[0] for spec in _MARKET_DATA_TOOL_SPECS.values()
]

_ERROR_SHAPE = {
    "type": "object",
    "properties": {
        "status": {"const": "error"},
        "error_code": {"type": "string"},
        "message": {"type": "string"},
    },
    "required": ["status", "error_code", "message"],
}


def _definitions(
    specs: Mapping[str, _ToolSpec],
) -> dict[str, dict[str, Any]]:
    definitions: dict[str, dict[str, Any]] = {}
    for name, (func, params_model, ok_keys, tool_annotations) in specs.items():
        ok_groups = ok_keys if isinstance(ok_keys, tuple) else (ok_keys,)
        ok_branches = [
            {
                "type": "object",
                "properties": {"status": {"const": "ok"}},
                "required": ["status", *group],
            }
            for group in ok_groups
        ]
        definitions[name] = {
            "name": name,
            "description": inspect.getdoc(func) or "",
            "inputSchema": params_model.model_json_schema(),
            "outputSchema": {
                "oneOf": [
                    *ok_branches,
                    _ERROR_SHAPE,
                ]
            },
            "annotations": dict(tool_annotations),
        }
    return definitions


def tool_definitions() -> dict[str, dict[str, Any]]:
    """Return MCP-shaped definitions (name, description, inputSchema, outputSchema, annotations) of the evaluated tools."""
    return _definitions(_TOOL_SPECS)


def filing_text_tool_definitions() -> dict[str, dict[str, Any]]:
    """The same definitions for the tools that read filing text, which the agent has only when live lookups are on."""
    return _definitions(_FILING_TEXT_TOOL_SPECS)


def ltm_tool_definitions() -> dict[str, dict[str, Any]]:
    """Definitions for the stitched LTM financials tool, active when SEC live lookups are switched on."""
    return _definitions(_LTM_TOOL_SPECS)


def market_data_tool_definitions() -> dict[str, dict[str, Any]]:
    """Definitions for the FRED public CSV market-move tool, active when market lookups are switched on."""
    return _definitions(_MARKET_DATA_TOOL_SPECS)


def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Validate ``args`` against the tool's parameter model and call it (used by the eval replay)."""
    specs = {
        **_TOOL_SPECS,
        **_FILING_TEXT_TOOL_SPECS,
        **_LTM_TOOL_SPECS,
        **_MARKET_DATA_TOOL_SPECS,
    }
    if name not in specs:
        raise KeyError(f"Unknown tool {name!r}. Known tools: {sorted(specs)}")
    func, params_model, _, _ = specs[name]
    return func(params_model(**args))

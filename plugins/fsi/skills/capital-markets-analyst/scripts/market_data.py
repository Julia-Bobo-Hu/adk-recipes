"""FRED keyless public CSV market series for setting rate and oil scenario shocks.

Off by default: live fetches from ``fred.stlouisfed.org`` happen only when
``FSI_MARKET_LIVE_LOOKUP`` is true. Each fetched CSV is stored raw under
``FSI_MARKET_STORE_DIR`` (default ``_output/market_store``) alongside its source URL,
retrieval timestamp and SHA-256 digest. A stored CSV whose SHA-256 matches its metadata
can be read offline with ``FSI_MARKET_LIVE_LOOKUP=false``.

Pre-fetch the default series so scenarios work offline::

    python scripts/market_data.py DGS10 DCOILWTICO
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import (  # noqa: E402
    filing_text,
    fsi_engine,
    reported_financials,
    sec_lookup,
)

MARKET_LIVE_LOOKUP_ENV = "FSI_MARKET_LIVE_LOOKUP"
MARKET_STORE_ENV = "FSI_MARKET_STORE_DIR"

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
SOURCE_NAME = "FRED (Federal Reserve Bank of St. Louis) public CSV"
# Rule 5.1: only SEC EDGAR data stored with a recomputable SHA-256 carries authoritative_filing.
SOURCE_POSTURE = "public_market_series"

ORIGIN_STORE = "local_store"
ORIGIN_LIVE = "fred_live"

SERIES_MAX_AGE_HOURS = 12.0
MAX_LOOKBACK_DAYS = 10
MIN_REQUEST_INTERVAL_SECONDS = 0.2
REQUEST_TIMEOUT_SECONDS = 30
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
USER_AGENT = "fsi-capital-markets-analyst/0.1 (public FRED CSV)"

KIND_RATE = "rate_pct"
KIND_PRICE = "price_usd"
HUNDRED = Decimal("100")

REASON_INVALID_INPUT = "invalid_input"
REASON_LOOKUP_DISABLED = "market_lookup_disabled"
REASON_FRED_UNAVAILABLE = "fred_unavailable"
REASON_BAD_STORE = "stored_series_failed_hash_check"
REASON_NO_OBSERVATION = "no_observation_in_window"
REASON_START_DATE_UNAVAILABLE = "start_date_unavailable"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRUE = ("1", "true", "yes", "on")

Fetch = Callable[[str], bytes]

_request_lock = threading.Lock()
_last_request = 0.0


@dataclass(frozen=True)
class SeriesSpec:
    """One allowlisted FRED series and how a scenario move is computed from it."""

    series_id: str
    label: str
    kind: str
    unit: str
    move_unit: str


RATE_SERIES: dict[str, SeriesSpec] = {
    "DGS10": SeriesSpec(
        "DGS10",
        "Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity",
        KIND_RATE,
        "percent",
        "bps",
    ),
    "DGS2": SeriesSpec(
        "DGS2",
        "Market Yield on U.S. Treasury Securities at 2-Year Constant Maturity",
        KIND_RATE,
        "percent",
        "bps",
    ),
    "DFF": SeriesSpec(
        "DFF",
        "Effective Federal Funds Rate",
        KIND_RATE,
        "percent",
        "bps",
    ),
    "SOFR": SeriesSpec(
        "SOFR",
        "Secured Overnight Financing Rate",
        KIND_RATE,
        "percent",
        "bps",
    ),
}

OIL_SERIES: dict[str, SeriesSpec] = {
    "DCOILWTICO": SeriesSpec(
        "DCOILWTICO",
        "Crude Oil Prices: West Texas Intermediate (WTI) - Cushing, Oklahoma",
        KIND_PRICE,
        "USD per barrel",
        "pct",
    ),
    "DCOILBRENTEU": SeriesSpec(
        "DCOILBRENTEU",
        "Crude Oil Prices: Brent - Europe",
        KIND_PRICE,
        "USD per barrel",
        "pct",
    ),
    "WJFUELUSGULF": SeriesSpec(
        "WJFUELUSGULF",
        "U.S. Gulf Coast Kerosene-Type Jet Fuel Spot Price FOB",
        KIND_PRICE,
        "USD per gallon",
        "pct",
    ),
}

ALL_SERIES: dict[str, SeriesSpec] = {**RATE_SERIES, **OIL_SERIES}


class MarketDataUnavailable(Exception):
    """A market move cannot be returned; ``reason`` is one of the ``REASON_*`` codes."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


def live_lookup_enabled() -> bool:
    """True when the environment allows reading public FRED CSV series at run time."""
    return os.environ.get(MARKET_LIVE_LOOKUP_ENV, "").strip().lower() in _TRUE


def store_dir() -> Path:
    """Directory that stores downloaded FRED CSV series and their SHA-256 metadata."""
    configured = os.environ.get(MARKET_STORE_ENV, "").strip()
    return (
        Path(configured)
        if configured
        else SKILL_ROOT / "_output" / "market_store"
    )


def utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _age_hours(retrieved_at_utc: str, now: datetime) -> float:
    retrieved = datetime.strptime(
        retrieved_at_utc, "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=UTC)
    return (now - retrieved).total_seconds() / 3600.0


def _parse_iso_date(raw: str, field_name: str) -> str:
    cleaned = str(raw).strip()
    if not _ISO_DATE_RE.match(cleaned):
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"{field_name} must be YYYY-MM-DD, got {raw!r}.",
        )
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"{field_name} is not a calendar date: {raw!r}.",
        ) from exc
    return cleaned


def http_get(url: str) -> bytes:
    """GET one fred.stlouisfed.org CSV URL, paced politely."""
    global _last_request
    with _request_lock:
        wait = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        request = Request(  # noqa: S310 - fixed https:// FRED CSV URLs
            url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
        )
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed FRED CSV URLs
                payload = response.read(MAX_RESPONSE_BYTES + 1)
                encoding = response.headers.get("Content-Encoding", "")
        finally:
            _last_request = time.monotonic()
    if len(payload) > MAX_RESPONSE_BYTES:
        raise OSError(f"{url} returned more than {MAX_RESPONSE_BYTES} bytes.")
    return gzip.decompress(payload) if encoding.lower() == "gzip" else payload


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _csv_path(series_id: str) -> Path:
    return store_dir() / f"{series_id}.csv"


def _meta_path(series_id: str) -> Path:
    return store_dir() / f"{series_id}.meta.json"


def parse_fred_csv(
    csv_bytes: bytes, series_id: str
) -> list[tuple[str, Decimal]]:
    """Parse a FRED public CSV into sorted ``(YYYY-MM-DD, Decimal)`` rows, skipping ``.`` holiday markers."""
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MarketDataUnavailable(
            REASON_FRED_UNAVAILABLE,
            f"FRED CSV for {series_id} is not valid UTF-8.",
        ) from exc
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if (
        not header
        or len(header) < 2
        or header[0].strip().lower() not in ("observation_date", "date")
        or header[1].strip().upper() != series_id.upper()
    ):
        raise MarketDataUnavailable(
            REASON_FRED_UNAVAILABLE,
            f"FRED CSV for {series_id} did not start with the expected (observation_date, {series_id}) header.",
        )
    observations: dict[str, Decimal] = {}
    for row in reader:
        if len(row) < 2:
            continue
        obs_date = row[0].strip()
        raw_val = row[1].strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        if not _ISO_DATE_RE.match(obs_date):
            continue
        try:
            date.fromisoformat(obs_date)
            observations[obs_date] = Decimal(raw_val)
        except (ValueError, InvalidOperation):
            continue
    if not observations:
        raise MarketDataUnavailable(
            REASON_FRED_UNAVAILABLE,
            f"FRED CSV for {series_id} held no numeric observations.",
        )
    return sorted(observations.items())


def _stored_series(series_id: str) -> tuple[bytes, dict[str, Any]] | None:
    csv_file = _csv_path(series_id)
    meta_file = _meta_path(series_id)
    if not csv_file.is_file() and not meta_file.is_file():
        return None
    if not csv_file.is_file() or not meta_file.is_file():
        raise MarketDataUnavailable(
            REASON_BAD_STORE,
            f"Stored FRED series {series_id} is incomplete (CSV or metadata missing).",
        )
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        csv_bytes = csv_file.read_bytes()
    except (OSError, json.JSONDecodeError) as exc:
        raise MarketDataUnavailable(
            REASON_BAD_STORE,
            f"Stored FRED series {series_id} could not be read: {exc}",
        ) from exc
    actual_sha = hashlib.sha256(csv_bytes).hexdigest()
    if meta.get("sha256") != actual_sha:
        raise MarketDataUnavailable(
            REASON_BAD_STORE,
            f"Stored FRED series {series_id} failed its SHA-256 check.",
        )
    return csv_bytes, meta


def fetch_series(
    series_id: str,
    *,
    fetch: Fetch = http_get,
    now: datetime | None = None,
) -> tuple[list[tuple[str, Decimal]], dict[str, Any]]:
    """Fetch one allowlisted FRED series, validate its CSV, store raw bytes + SHA-256 metadata, and return rows."""
    spec = ALL_SERIES.get(series_id.strip().upper())
    if spec is None:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"Unsupported FRED series {series_id!r}. Supported series: {', '.join(sorted(ALL_SERIES))}.",
        )
    moment = now or utc_now()
    url = FRED_CSV_URL.format(series_id=spec.series_id)
    try:
        csv_bytes = fetch(url)
    except HTTPError as exc:
        raise MarketDataUnavailable(
            REASON_FRED_UNAVAILABLE,
            f"FRED answered HTTP {exc.code} for {spec.series_id}.",
        ) from exc
    except (URLError, OSError) as exc:
        raise MarketDataUnavailable(
            REASON_FRED_UNAVAILABLE,
            f"FRED could not be reached for {spec.series_id}: {exc}",
        ) from exc
    rows = parse_fred_csv(csv_bytes, spec.series_id)
    meta = {
        "series_id": spec.series_id,
        "label": spec.label,
        "source": SOURCE_NAME,
        "source_url": url,
        "source_posture": SOURCE_POSTURE,
        "retrieved_at_utc": _iso(moment),
        "sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "bytes": len(csv_bytes),
    }
    _write_atomic(_csv_path(spec.series_id), csv_bytes)
    _write_atomic(
        _meta_path(spec.series_id),
        (json.dumps(meta, indent=1, ensure_ascii=False) + "\n").encode("utf-8"),
    )
    return rows, meta


def load_series(
    spec: SeriesSpec,
    *,
    fetch: Fetch = http_get,
    live: bool | None = None,
    now: datetime | None = None,
) -> tuple[list[tuple[str, Decimal]], dict[str, Any], str]:
    """Return ``(rows, metadata, origin)`` from local store or live FRED public CSV."""
    moment = now or utc_now()
    allowed = live_lookup_enabled() if live is None else live
    stored = _stored_series(spec.series_id)
    if stored is not None:
        csv_bytes, meta = stored
        if (
            not allowed
            or _age_hours(meta["retrieved_at_utc"], moment)
            < SERIES_MAX_AGE_HOURS
        ):
            return parse_fred_csv(csv_bytes, spec.series_id), meta, ORIGIN_STORE
    if not allowed:
        raise MarketDataUnavailable(
            REASON_LOOKUP_DISABLED,
            f"FRED series {spec.series_id} is not stored locally and market lookups are off. "
            f"Set {MARKET_LIVE_LOOKUP_ENV}=true, or pre-fetch with scripts/market_data.py.",
        )
    try:
        rows, meta = fetch_series(spec.series_id, fetch=fetch, now=moment)
        return rows, meta, ORIGIN_LIVE
    except MarketDataUnavailable as exc:
        if stored is not None and exc.reason == REASON_FRED_UNAVAILABLE:
            csv_bytes, meta = stored
            return parse_fred_csv(csv_bytes, spec.series_id), meta, ORIGIN_STORE
        raise


def _resolve_ticker_report_date(raw_ticker: str) -> tuple[str, str]:
    try:
        symbol = sec_lookup.normalise_ticker(raw_ticker)
    except sec_lookup.LookupUnavailable as exc:
        raise MarketDataUnavailable(REASON_INVALID_INPUT, exc.message) from exc

    sample_book = fsi_engine.load_sample_book()
    company = sample_book.get("companies", {}).get(symbol)
    if company and company.get("filing", {}).get("report_date"):
        report_date = str(company["filing"]["report_date"])
        return (
            report_date,
            f"{symbol} latest bundled Form 10-K period end ({report_date})",
        )

    bundled = reported_financials.bundled_record(symbol)
    if bundled and bundled.get("fiscal_years"):
        report_date = str(bundled["fiscal_years"][0]["period_end"])
        return (
            report_date,
            f"{symbol} latest bundled Form 10-K period end ({report_date})",
        )

    try:
        stored = sec_lookup.stored_record(symbol)
    except sec_lookup.LookupUnavailable as exc:
        raise MarketDataUnavailable(REASON_BAD_STORE, exc.message) from exc
    if stored and stored.get("fiscal_years"):
        report_date = str(stored["fiscal_years"][0]["period_end"])
        return (
            report_date,
            f"{symbol} stored Form 10-K period end ({report_date})",
        )

    if sec_lookup.live_lookup_enabled():
        try:
            listing = filing_text.find_filings(symbol, 1)
        except sec_lookup.LookupUnavailable as exc:
            raise MarketDataUnavailable(
                REASON_START_DATE_UNAVAILABLE, exc.message
            ) from exc
        filings = listing.get("filings") or []
        if filings and filings[0].get("report_date"):
            report_date = str(filings[0]["report_date"])
            return (
                report_date,
                f"{symbol} latest SEC EDGAR Form 10-K period end ({report_date})",
            )

    raise MarketDataUnavailable(
        REASON_START_DATE_UNAVAILABLE,
        f"No Form 10-K period end is stored locally for {symbol}. Pass an explicit start_date (YYYY-MM-DD), "
        f"or switch {sec_lookup.LIVE_LOOKUP_ENV}=true with SEC_EDGAR_USER_AGENT.",
    )


def _book_report_dates(book_id: str) -> list[tuple[str, str]]:
    sample_book = fsi_engine.load_sample_book()
    books = sample_book.get("books", {})
    book = books.get(book_id)
    if book is None:
        available = ", ".join(sorted(books))
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"Unknown book_id {book_id!r}. Available books: {available}.",
        )
    companies = sample_book.get("companies", {})
    pairs: list[tuple[str, str]] = []
    for raw_holding in book.get("tickers") or book.get("holdings") or []:
        ticker = (
            raw_holding["ticker"]
            if isinstance(raw_holding, dict)
            else str(raw_holding)
        )
        report_date = str(
            (companies.get(ticker) or {}).get("filing", {}).get("report_date")
            or ""
        )
        if report_date:
            pairs.append((ticker, report_date))
    if not pairs:
        raise MarketDataUnavailable(
            REASON_START_DATE_UNAVAILABLE,
            f"Book {book_id!r} holds no Form 10-K report dates; pass an explicit start_date (YYYY-MM-DD).",
        )
    return pairs


def _resolve_start_date(
    start_date: str,
    ticker: str,
    book_id: str,
    notes: list[str],
) -> tuple[str, str]:
    cleaned_start = start_date.strip()
    cleaned_ticker = ticker.strip()
    cleaned_book = book_id.strip()

    if cleaned_start:
        resolved = _parse_iso_date(cleaned_start, "start_date")
        if cleaned_book:
            pairs = _book_report_dates(cleaned_book)
            differing = [
                f"{sym} ({rep})" for sym, rep in pairs if rep != resolved
            ]
            if differing:
                notes.append(
                    f"Book {cleaned_book}: explicit start_date {resolved} differs from Form 10-K period end for "
                    f"{', '.join(differing)}."
                )
        return resolved, f"explicit start_date ({resolved})"

    if cleaned_ticker and cleaned_book:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            "Pass either ticker or book_id when omitting start_date, or pass an explicit start_date (YYYY-MM-DD).",
        )
    if cleaned_ticker:
        return _resolve_ticker_report_date(cleaned_ticker)
    if cleaned_book:
        pairs = _book_report_dates(cleaned_book)
        counts: dict[str, int] = {}
        for _, rep in pairs:
            counts[rep] = counts.get(rep, 0) + 1
        modal_date = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
        matching = counts[modal_date]
        differing = [
            f"{sym} ({rep})" for sym, rep in pairs if rep != modal_date
        ]
        if differing:
            notes.append(
                f"Book {cleaned_book} uses one shared start date ({modal_date}, matching {matching} of {len(pairs)} "
                f"holdings) so every holding receives the same scenario move; holdings with other Form 10-K period "
                f"ends: {', '.join(differing)}."
            )
        return (
            modal_date,
            f"modal Form 10-K period end of book {cleaned_book} ({modal_date}, {matching} of {len(pairs)} holdings)",
        )

    raise MarketDataUnavailable(
        REASON_INVALID_INPUT,
        "Provide start_date (YYYY-MM-DD), ticker, or book_id so the scenario start date is defined.",
    )


def _pick_observation(
    rows: list[tuple[str, Decimal]],
    target_iso: str,
    *,
    series_id: str,
    role: str,
    notes: list[str],
) -> tuple[str, Decimal]:
    dates = [obs_date for obs_date, _ in rows]
    idx = bisect_right(dates, target_iso) - 1
    if idx < 0:
        raise MarketDataUnavailable(
            REASON_NO_OBSERVATION,
            f"{series_id} has no observation on or before {role} date {target_iso} (earliest is {dates[0]}).",
        )
    obs_date, obs_val = rows[idx]
    gap_days = (
        date.fromisoformat(target_iso) - date.fromisoformat(obs_date)
    ).days
    if gap_days > MAX_LOOKBACK_DAYS:
        raise MarketDataUnavailable(
            REASON_NO_OBSERVATION,
            f"{series_id} has no observation within {MAX_LOOKBACK_DAYS} calendar days on or before {role} date "
            f"{target_iso} (nearest prior observation is {obs_date}).",
        )
    if obs_date < target_iso:
        notes.append(
            f"{series_id}: {role} date {target_iso} had no published observation; used prior observation {obs_date}."
        )
    return obs_date, obs_val


def _resolve_series_choice(
    raw: str, catalog: dict[str, SeriesSpec], default_id: str, field_name: str
) -> SeriesSpec | None:
    cleaned = str(raw).strip()
    if not cleaned:
        return catalog[default_id]
    if cleaned.lower() == "none":
        return None
    spec = catalog.get(cleaned.upper())
    if spec is None:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"Unsupported {field_name} {raw!r}. Supported values: {', '.join(sorted(catalog))} or 'none'.",
        )
    return spec


def get_market_move(
    *,
    start_date: str = "",
    end_date: str = "",
    ticker: str = "",
    book_id: str = "",
    rate_series: str = "DGS10",
    oil_series: str = "DCOILWTICO",
    fetch: Fetch = http_get,
    live: bool | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute exact Decimal rate (bps) and oil/fuel (%) moves from public FRED CSV series."""
    rate_spec = _resolve_series_choice(
        rate_series, RATE_SERIES, "DGS10", "rate_series"
    )
    oil_spec = _resolve_series_choice(
        oil_series, OIL_SERIES, "DCOILWTICO", "oil_series"
    )
    if rate_spec is None and oil_spec is None:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            "At least one of rate_series or oil_series must be selected (both were 'none').",
        )

    notes: list[str] = []
    resolved_start, start_basis = _resolve_start_date(
        start_date, ticker, book_id, notes
    )
    cleaned_end = end_date.strip()
    resolved_end_target = (
        _parse_iso_date(cleaned_end, "end_date") if cleaned_end else ""
    )
    if resolved_end_target and resolved_end_target < resolved_start:
        raise MarketDataUnavailable(
            REASON_INVALID_INPUT,
            f"end_date ({resolved_end_target}) cannot be earlier than start_date ({resolved_start}).",
        )

    scenario_inputs = {"rate_bps": "0", "oil_pct": "0"}
    series_out: dict[str, dict[str, Any]] = {}
    end_dates_seen: dict[str, str] = {}

    for leg_key, spec, input_key in (
        ("rate", rate_spec, "rate_bps"),
        ("oil", oil_spec, "oil_pct"),
    ):
        if spec is None:
            continue
        rows, meta, origin = load_series(spec, fetch=fetch, live=live, now=now)
        start_obs_date, start_val = _pick_observation(
            rows,
            resolved_start,
            series_id=spec.series_id,
            role="start",
            notes=notes,
        )
        if resolved_end_target:
            end_obs_date, end_val = _pick_observation(
                rows,
                resolved_end_target,
                series_id=spec.series_id,
                role="end",
                notes=notes,
            )
        else:
            end_obs_date, end_val = rows[-1]
        if end_obs_date < start_obs_date:
            raise MarketDataUnavailable(
                REASON_NO_OBSERVATION,
                f"{spec.series_id} latest observation ({end_obs_date}) is earlier than start observation ({start_obs_date}).",
            )

        if spec.kind == KIND_RATE:
            move = fsi_engine.q2((end_val - start_val) * HUNDRED)
            formula = f"({fsi_engine.plain_decimal_text(end_val)} - {fsi_engine.plain_decimal_text(start_val)}) * 100"
        else:
            if start_val <= 0:
                raise MarketDataUnavailable(
                    REASON_NO_OBSERVATION,
                    f"{spec.series_id} start value on {start_obs_date} is {start_val}, so a percentage change is undefined.",
                )
            move = fsi_engine.q2(((end_val - start_val) / start_val) * HUNDRED)
            formula = (
                f"(({fsi_engine.plain_decimal_text(end_val)} - {fsi_engine.plain_decimal_text(start_val)}) "
                f"/ {fsi_engine.plain_decimal_text(start_val)}) * 100"
            )

        scenario_inputs[input_key] = move
        end_dates_seen[spec.series_id] = end_obs_date
        series_out[leg_key] = {
            "series_id": spec.series_id,
            "label": spec.label,
            "kind": spec.kind,
            "unit": spec.unit,
            "source": SOURCE_NAME,
            "source_url": meta["source_url"],
            "source_posture": SOURCE_POSTURE,
            "data_origin": origin,
            "retrieved_at_utc": meta["retrieved_at_utc"],
            "sha256": meta["sha256"],
            "start_observation": {
                "date": start_obs_date,
                "value": fsi_engine.plain_decimal_text(start_val),
            },
            "end_observation": {
                "date": end_obs_date,
                "value": fsi_engine.plain_decimal_text(end_val),
            },
            "move": move,
            "move_unit": spec.move_unit,
            "formula": formula,
        }

    if not resolved_end_target and len(set(end_dates_seen.values())) > 1:
        parts = ", ".join(
            f"{sid} ends {dt}" for sid, dt in end_dates_seen.items()
        )
        notes.append(
            f"Latest published observation dates differ across FRED series ({parts})."
        )

    return {
        "source_posture": SOURCE_POSTURE,
        "window": {
            "requested_start_date": start_date.strip() or None,
            "resolved_start_date": resolved_start,
            "start_date_basis": start_basis,
            "requested_end_date": resolved_end_target or None,
        },
        "scenario_inputs": scenario_inputs,
        "series": series_out,
        "notes": notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch public FRED CSV series and store them with SHA-256 metadata."
    )
    parser.add_argument(
        "series",
        nargs="*",
        help=f"Series IDs ({', '.join(sorted(ALL_SERIES))})",
    )
    parser.add_argument(
        "--list", action="store_true", help="List stored series"
    )
    args = parser.parse_args()

    if args.list or not args.series:
        stored = sorted(
            path.stem.removesuffix(".meta")
            for path in store_dir().glob("*.meta.json")
        )
        print(
            f"{len(stored)} stored in {store_dir()}: {', '.join(stored) or 'none'}"
        )
        return 0
    failures = 0
    for raw in args.series:
        try:
            rows, meta = fetch_series(raw)
        except MarketDataUnavailable as exc:
            failures += 1
            print(
                f"{raw}: not stored ({exc.reason}): {exc.message}",
                file=sys.stderr,
            )
            continue
        print(
            f"{meta['series_id']}: {len(rows)} observations ({rows[0][0]} to {rows[-1][0]}), "
            f"latest {rows[-1][1]} on {rows[-1][0]}."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

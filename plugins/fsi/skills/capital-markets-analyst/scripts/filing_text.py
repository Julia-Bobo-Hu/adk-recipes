"""Read the text of a company's Form 10-K at run time, for questions about what a filing says.

Off by default, behind the same two switches as ``scripts/sec_lookup.py``: SEC EDGAR is
asked only when ``FSI_SEC_LIVE_LOOKUP`` is true and ``SEC_EDGAR_USER_AGENT`` names an
organisation and a contact address (SEC fair-access policy; requests stay under 10 per
second). Three kinds of SEC URL are read: the ticker list, one company's submissions
index and the primary document of one filing.

Every fetched document is kept under ``FSI_FILING_STORE_DIR`` (default
``_output/filing_store``) as the bytes SEC returned, next to a record of its URL, its
retrieval time and its SHA-256. A stored document is read again without asking SEC, also
when lookups are off, and it is refused when its bytes no longer match the recorded hash.

The text a reader gets is derived from those bytes by ``render_reading_text``: one line
per block of the document, and one line per table row with the row's cells joined by
`` | `` (the table-row convention of ``scripts/edgar_source.py``). Offsets count
characters of that text. ``quote_is_in_text`` checks a quoted passage against it.

Nothing here is part of the bundled data or of the evaluation, which runs with lookups off.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import (  # noqa: E402
    edgar_source,
    fsi_engine,
    reported_financials,
    sec_lookup,
)

FILING_STORE_ENV = "FSI_FILING_STORE_DIR"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
INDEX_FILE = "_filing_index.json"

# Annual reports on Form 10-K: the form, its transition-period variant and their amendments.
ORIGINAL_ANNUAL_FORMS = ("10-K", "10-KT")
ANNUAL_FORMS = (*ORIGINAL_ANNUAL_FORMS, "10-K/A", "10-KT/A")

# A stored filing index is reused for a day before SEC is asked again. A stored document never changes.
INDEX_MAX_AGE_HOURS = 24.0
# Bumped when ``render_reading_text`` changes, so text rendered by an older version is rendered again.
RENDER_VERSION = 1

DEFAULT_LIST_LIMIT = 5
MAX_LIST_LIMIT = 10
READ_WINDOW_CHARS = 6000
QUERY_WINDOW_CHARS = 2400
QUERY_WINDOW_STRIDE = 1200
MAX_QUERY_WINDOWS = 3
MAX_QUERY_CHARS = 200
# How far a window edge may move to land on a line break.
SNAP_CHARS = 300
# An item shorter than this may be a line that says the item does not apply or is given elsewhere.
SHORT_SECTION_CHARS = 300

REASON_INVALID_INPUT = "invalid_input"
REASON_NOT_ON_EDGAR = "not_on_sec_edgar"
REASON_NO_ANNUAL_REPORT = "no_form_10k_on_index"
REASON_UNKNOWN_ACCESSION = "unknown_accession_number"
REASON_SECTION_NOT_FOUND = "section_not_found"
REASON_BAD_DOCUMENT = "stored_document_failed_hash_check"
REASON_NOT_READABLE = "document_has_no_text"

READING_NOTE = (
    "The text is derived from the filing document as SEC EDGAR returned it: one line per block of the "
    "document, and one line per table row with the row's cells joined by ' | '. Offsets count characters "
    "of this text. sha256 is the SHA-256 of the stored document."
)
INDEX_NOTE = (
    "Annual reports on SEC's index of the company's recent filings. A company with many filings since "
    "an older annual report may no longer have that report on this index."
)

# What a Form 10-K calls each item. Used to describe an item, never to find it: an item is found by its number.
ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
SECTION_ALIASES: dict[str, str] = {
    "business": "1",
    "risk factors": "1A",
    "cybersecurity": "1C",
    "properties": "2",
    "legal proceedings": "3",
    "md&a": "7",
    "mda": "7",
    "management's discussion and analysis": "7",
    "market risk": "7A",
    "financial statements": "8",
    "controls and procedures": "9A",
}

Fetch = Callable[[str], bytes]

_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_DOCUMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SECTION_RE = re.compile(r"^(1[0-6]|[1-9])\s*([abc])?$")
# A heading line: "Item 1A. Risk Factors", "ITEM 7A | QUANTITATIVE ...", "PART II, ITEM 8. ...".
_ITEM_HEADING_RE = re.compile(
    r"^(?:PART\s+[IV]{1,3}\s*[|,.:\u2014\u2013-]*\s*)?ITEM\s+(1[0-6]|[1-9])\s*([ABC])?\s*(?:[|.:\u2014\u2013-]|\s|$)",
    re.IGNORECASE,
)
MAX_HEADING_CHARS = 200
# A table of contents is a run of item headings close together that starts with Item 1.
TOC_MAX_GAP_CHARS = 600
TOC_MIN_ITEMS = 6

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_SKIP_TAGS = frozenset({"script", "style", "ix:header"})
_LINE_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "ul",
        "ol",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "section",
        "article",
        "title",
    }
)
_CELL_TAGS = frozenset({"td", "th"})
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"))
# Marks the end of a table cell until the lines are assembled; it cannot occur in a filing's text.
_CELL_MARK = "\x1f"
_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "what", "which", "are", "was", "were", "does",
        "did", "how", "its", "their", "any", "has", "have", "had", "not", "into", "about", "company", "item",
    }
)  # fmt: skip


@dataclass(frozen=True)
class Section:
    """One item of a Form 10-K, located by its heading line in the reading text."""

    item: str
    heading: str
    start: int
    end: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "heading": self.heading,
            "start_offset": self.start,
            "end_offset": self.end,
        }


def _unavailable(reason: str, message: str) -> sec_lookup.LookupUnavailable:
    return sec_lookup.LookupUnavailable(reason, message)


def store_dir() -> Path:
    """Directory that keeps fetched filing documents."""
    configured = os.environ.get(FILING_STORE_ENV, "").strip()
    return (
        Path(configured)
        if configured
        else SKILL_ROOT / "_output" / "filing_store"
    )


def _company_dir(symbol: str) -> Path:
    return store_dir() / symbol


def _iso(moment: datetime) -> str:
    return moment.strftime(_TIME_FORMAT)


def _age_hours(retrieved_at_utc: str, now: datetime) -> float:
    retrieved = datetime.strptime(retrieved_at_utc, _TIME_FORMAT).replace(
        tzinfo=UTC
    )
    return (now - retrieved).total_seconds() / 3600.0


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_bytes(path: Path, payload: bytes) -> None:
    """Write through a temporary file, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _write_json(path: Path, payload: Any) -> None:
    _write_bytes(
        path,
        (json.dumps(payload, indent=1, ensure_ascii=False) + "\n").encode(
            "utf-8"
        ),
    )


def _get(fetch: Fetch, url: str, what: str) -> bytes:
    """Run one fetch and turn its failures into ``LookupUnavailable``."""
    try:
        return fetch(url)
    except RuntimeError as exc:
        raise _unavailable(sec_lookup.REASON_NO_CONTACT, str(exc)) from exc
    except HTTPError as exc:
        if exc.code == 404:
            raise _unavailable(
                REASON_NOT_ON_EDGAR, f"SEC EDGAR has no {what}."
            ) from exc
        raise _unavailable(
            sec_lookup.REASON_SEC_UNAVAILABLE,
            f"SEC EDGAR answered HTTP {exc.code} for {what}.",
        ) from exc
    except (URLError, OSError) as exc:
        raise _unavailable(
            sec_lookup.REASON_SEC_UNAVAILABLE,
            f"SEC EDGAR could not be reached for {what}: {exc}",
        ) from exc


def _live_off(symbol: str, what: str) -> sec_lookup.LookupUnavailable:
    return _unavailable(
        sec_lookup.REASON_LIVE_OFF,
        f"{what} for {symbol} is not stored here and SEC EDGAR lookups are off. Set "
        f"{sec_lookup.LIVE_LOOKUP_ENV}=true and {edgar_source.USER_AGENT_ENV} to read it from SEC EDGAR.",
    )


# --------------------------------------------------------------------------- the reading text


class _ReadingParser(HTMLParser):
    """Turn a filing's HTML into lines: one per block, and one per row of an outermost table."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []
        # One entry per open table: whether a row of it is open.
        self._tables: list[bool] = []

    def _in_row(self) -> bool:
        return any(self._tables)

    def _outermost(self) -> bool:
        return len(self._tables) <= 1

    def _close_row(self) -> None:
        if self._tables and self._tables[-1]:
            self._tables[-1] = False
            self._parts.append("\n" if self._outermost() else " ")

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "table":
            self._parts.append(" " if self._in_row() else "\n")
            self._tables.append(False)
        elif tag == "tr":
            # A row that was never closed ends where the next one starts.
            self._close_row()
            if not self._tables:
                self._tables.append(False)
            self._parts.append("\n" if self._outermost() else " ")
            self._tables[-1] = True
        elif tag in _LINE_TAGS:
            self._parts.append(" " if self._in_row() else "\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _CELL_TAGS:
            self._parts.append(
                _CELL_MARK if self._outermost() and self._in_row() else " "
            )
        elif tag == "tr":
            self._close_row()
        elif tag == "table":
            self._close_row()
            if self._tables:
                self._tables.pop()
            self._parts.append(" " if self._in_row() else "\n")
        elif tag in _LINE_TAGS:
            self._parts.append(" " if self._in_row() else "\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data.replace(_CELL_MARK, " "))

    def lines(self) -> list[str]:
        lines: list[str] = []
        for raw in "".join(self._parts).translate(_ZERO_WIDTH).split("\n"):
            if _CELL_MARK in raw:
                cells = [
                    " ".join(cell.split()) for cell in raw.split(_CELL_MARK)
                ]
                line = edgar_source.row_text(
                    edgar_source.merge_split_cells(
                        [cell for cell in cells if cell]
                    )
                )
            else:
                line = " ".join(raw.split())
            if line:
                lines.append(line)
        return lines


def render_reading_text(html: str) -> str:
    """The reading text of a filing document: its lines joined by newlines.

    Tags, scripts, styles and the inline-XBRL header are removed and character references
    decoded. Each block of the document is one line with its whitespace collapsed. Each row
    of a table is one line, the row's non-empty cells joined by `` | `` after a lone currency
    symbol, closing parenthesis or percent sign has been attached to its number; a table
    nested in a cell is read as part of that cell.
    """
    parser = _ReadingParser()
    parser.feed(html)
    parser.close()
    return "\n".join(parser.lines())


def quote_is_in_text(text: str, quote: str) -> bool:
    """True when ``quote`` occurs in ``text``, each run of whitespace in either counting as one space."""
    wanted = " ".join(quote.split())
    return bool(wanted) and wanted in " ".join(text.split())


# --------------------------------------------------------------------------- the items of the form


def normalise_section(raw: str) -> str | None:
    """An item of Form 10-K as its number ('1A', '7'), or None for no item.

    Raises:
        LookupUnavailable: the text names no item of the form.
    """
    text = " ".join(str(raw).strip().lower().split())
    if not text:
        return None
    text = re.sub(r"^items?\s*", "", text).rstrip(".").strip()
    if text in SECTION_ALIASES:
        return SECTION_ALIASES[text]
    match = _SECTION_RE.match(text)
    if match is None:
        raise _unavailable(
            REASON_INVALID_INPUT,
            f"{str(raw)[:40]!r} is not an item of Form 10-K. Give an item number such as '1', '1A', '3', '7', '7A' or '8'.",
        )
    return f"{match[1]}{(match[2] or '').upper()}"


def find_sections(text: str) -> list[Section]:
    """The items of the form that the reading text marks with a heading line, in document order.

    A heading line starts with "Item" and the item's number, and what follows the number
    does not read on in lower case, as a sentence about the item would. A table of contents
    repeats the headings before the items themselves: it is recognised as a run of headings
    close together that starts with Item 1, names at least ``TOC_MIN_ITEMS`` items and is
    followed by headings of at least half of them, and the headings of that run are left
    out. Of the headings that remain, the first one of each item starts that item, and the
    item runs to the next item's heading. A filing that does not head its items this way
    (for example one that refers to an annual report exhibit, or lists its items in a
    cross-reference index) yields few sections, or sections of a line each.
    """
    headings: list[tuple[int, str, str]] = []
    offset = 0
    for line in text.split("\n"):
        if len(line) <= MAX_HEADING_CHARS:
            match = _ITEM_HEADING_RE.match(line)
            rest = (
                line[match.end() :].lstrip(" .:|\u2014\u2013-")
                if match is not None
                else ""
            )
            if match is not None and not rest[:1].islower():
                headings.append(
                    (offset, f"{match[1]}{(match[2] or '').upper()}", line)
                )
        offset += len(line) + 1

    def is_contents(run: list[tuple[int, str, str]]) -> bool:
        items = {item for _, item, _ in run}
        if run[0][1] != "1" or len(items) < TOC_MIN_ITEMS:
            return False
        later = {item for start, item, _ in headings if start > run[-1][0]}
        return len(items & later) * 2 >= len(items)

    run: list[tuple[int, str, str]] = []
    for heading in headings:
        if run:
            gap = heading[0] - (run[-1][0] + len(run[-1][2]))
            # A table of contents names each item once, so a repeated item ends the run as a gap does.
            if gap > TOC_MAX_GAP_CHARS or heading[1] in {
                item for _, item, _ in run
            }:
                if is_contents(run):
                    break
                run = []
        run.append(heading)
    # A run that reaches the end of the document has nothing after it, so it is never a table of contents.
    body_from = run[-1][0] + len(run[-1][2]) if run and is_contents(run) else 0

    first: dict[str, tuple[int, str]] = {}
    for start, item, line in headings:
        if start >= body_from and item not in first:
            first[item] = (start, line)
    ordered = sorted(
        (start, item, line) for item, (start, line) in first.items()
    )
    sections: list[Section] = []
    for index, (start, item, line) in enumerate(ordered):
        end = ordered[index + 1][0] if index + 1 < len(ordered) else len(text)
        sections.append(Section(item=item, heading=line, start=start, end=end))
    return sections


# --------------------------------------------------------------------------- SEC EDGAR and the store


def _annual_filings(submissions: dict[str, Any]) -> list[dict[str, str]]:
    """The annual reports on a submissions index, latest first."""
    try:
        recent = submissions["filings"]["recent"]
        filings = []
        for position, form in enumerate(recent["form"]):
            accession = str(recent["accessionNumber"][position])
            document = str(recent["primaryDocument"][position])
            # Both are used in a file name and in a URL, so anything unexpected is left out.
            if (
                form not in ANNUAL_FORMS
                or not _ACCESSION_RE.match(accession)
                or not _DOCUMENT_RE.match(document)
            ):
                continue
            filings.append(
                {
                    "form": str(form),
                    "accession_number": accession,
                    "filing_date": str(recent["filingDate"][position]),
                    "report_date": str(recent["reportDate"][position]),
                    "primary_document": document,
                }
            )
    except (KeyError, IndexError, TypeError) as exc:
        raise _unavailable(
            sec_lookup.REASON_SEC_UNAVAILABLE,
            "SEC EDGAR returned a filing index in an unexpected shape.",
        ) from exc
    filings.sort(
        key=lambda filing: (filing["filing_date"], filing["accession_number"]),
        reverse=True,
    )
    return filings


def _company(
    symbol: str,
    stored_index: dict[str, Any] | None,
    fetch: Fetch,
    now: datetime,
) -> dict[str, str]:
    """CIK (ten digits) and name: from the bundled figures, a stored index, or SEC's ticker list."""
    bundled = reported_financials.bundled_record(symbol)
    if bundled is not None:
        return {
            "cik": str(bundled["cik"]).zfill(10),
            "name": str(bundled["name"]),
        }
    if stored_index is not None:
        return {"cik": stored_index["cik"], "name": stored_index["name"]}
    entry = sec_lookup.ticker_directory(fetch, now).get(symbol)
    if entry is None:
        raise _unavailable(
            sec_lookup.REASON_UNKNOWN_TICKER,
            f"{symbol} is not in SEC's list of company tickers.",
        )
    return {"cik": entry["cik"], "name": entry["name"]}


def filing_index(
    symbol: str, *, fetch: Fetch, allowed: bool, now: datetime
) -> dict[str, Any]:
    """A company's annual reports as listed by SEC EDGAR, from the store when fresh enough.

    Raises:
        LookupUnavailable: lookups are off and nothing is stored, SEC does not list the
            ticker, SEC could not be reached, or no contact is declared.
    """
    path = _company_dir(symbol) / INDEX_FILE
    stored = _read_json(path)
    if stored is not None and (
        not allowed
        or _age_hours(stored["retrieved_at_utc"], now) < INDEX_MAX_AGE_HOURS
    ):
        return stored
    if not allowed:
        raise _live_off(symbol, "A list of filings")
    try:
        company = _company(symbol, stored, fetch, now)
        url = SUBMISSIONS_URL.format(cik=company["cik"])
        filings = _annual_filings(
            json.loads(_get(fetch, url, f"filing index for {symbol}"))
        )
    except sec_lookup.LookupUnavailable as exc:
        # An older stored index, with its retrieval time, is better than nothing when SEC is unreachable.
        if (
            stored is not None
            and exc.reason == sec_lookup.REASON_SEC_UNAVAILABLE
        ):
            return stored
        raise
    except json.JSONDecodeError as exc:
        raise _unavailable(
            sec_lookup.REASON_SEC_UNAVAILABLE,
            "SEC EDGAR returned a filing index that is not JSON.",
        ) from exc
    index = {
        "ticker": symbol,
        "cik": company["cik"],
        "name": company["name"],
        "source_url": url,
        "retrieved_at_utc": _iso(now),
        "filings": filings,
    }
    _write_json(path, index)
    return index


def _decode(payload: bytes) -> str:
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return payload.decode("cp1252", errors="replace")


def _document(
    index: dict[str, Any],
    filing: dict[str, str],
    *,
    fetch: Fetch,
    allowed: bool,
    now: datetime,
) -> tuple[str, dict[str, Any]]:
    """Reading text and stored record of one filing's primary document, fetching it when it is not stored.

    Raises:
        LookupUnavailable: the stored bytes do not match their recorded hash, the document
            is not stored and lookups are off, SEC could not be reached, or the document
            holds no text.
    """
    symbol, accession = index["ticker"], filing["accession_number"]
    directory = _company_dir(symbol)
    record_path, bytes_path = (
        directory / f"{accession}.json",
        directory / f"{accession}.htm",
    )
    record = _read_json(record_path)
    if record is not None and bytes_path.exists():
        payload = bytes_path.read_bytes()
        if edgar_source.sha256_bytes(payload) != record.get("sha256"):
            raise _unavailable(
                REASON_BAD_DOCUMENT,
                f"The stored document of filing {accession} no longer matches its recorded SHA-256. "
                f"Delete {bytes_path.name} and {record_path.name} from the filing store to fetch it again.",
            )
    else:
        if not allowed:
            raise _live_off(symbol, f"The document of filing {accession}")
        url = edgar_source.filing_document_url(
            index["cik"], accession, filing["primary_document"]
        )
        payload = _get(fetch, url, f"document of filing {accession}")
        record = {
            "ticker": symbol,
            "cik": index["cik"],
            **filing,
            "url": url,
            "retrieved_at_utc": _iso(now),
            "sha256": edgar_source.sha256_bytes(payload),
            "bytes": len(payload),
        }
        # The bytes first: a record without its document is fetched again, a document without its record too.
        _write_bytes(bytes_path, payload)
        _write_json(record_path, record)

    text_path = directory / f"{accession}.text.json"
    rendered = _read_json(text_path)
    if (
        rendered
        and rendered.get("render_version") == RENDER_VERSION
        and rendered.get("sha256") == record["sha256"]
    ):
        text = rendered["text"]
    else:
        text = render_reading_text(_decode(payload))
        _write_json(
            text_path,
            {
                "render_version": RENDER_VERSION,
                "sha256": record["sha256"],
                "text": text,
            },
        )
    if not text:
        raise _unavailable(
            REASON_NOT_READABLE,
            f"The primary document of filing {accession} ({filing['primary_document']}) holds no text that can be read.",
        )
    return text, record


def _settings(
    fetch: Fetch | None, live: bool | None, now: datetime | None
) -> tuple[Fetch, bool, datetime]:
    return (
        fetch or sec_lookup.http_get,
        sec_lookup.live_lookup_enabled() if live is None else live,
        now or sec_lookup.utc_now(),
    )


def _document_stored(symbol: str, accession: str) -> bool:
    directory = _company_dir(symbol)
    return (directory / f"{accession}.json").exists() and (
        directory / f"{accession}.htm"
    ).exists()


# --------------------------------------------------------------------------- what the tools call


def find_filings(
    ticker: str,
    limit: int = DEFAULT_LIST_LIMIT,
    *,
    fetch: Fetch | None = None,
    live: bool | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """List a company's latest annual reports on Form 10-K, newest first.

    Args:
        ticker: Stock ticker in any case.
        limit: How many filings to list, 1 to ``MAX_LIST_LIMIT``.
        fetch: Replaces the HTTP GET, for tests.
        live: Whether SEC EDGAR may be read; defaults to ``sec_lookup.live_lookup_enabled()``.
        now: The current time, for tests.

    Raises:
        LookupUnavailable: with ``reason`` one of the ``REASON_*`` codes of this module or
            of ``scripts/sec_lookup.py``.
    """
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= MAX_LIST_LIMIT
    ):
        raise _unavailable(
            REASON_INVALID_INPUT,
            f"limit must be a whole number from 1 to {MAX_LIST_LIMIT}.",
        )
    getter, allowed, moment = _settings(fetch, live, now)
    symbol = sec_lookup.normalise_ticker(ticker)
    index = filing_index(symbol, fetch=getter, allowed=allowed, now=moment)
    if not index["filings"]:
        raise _unavailable(
            REASON_NO_ANNUAL_REPORT,
            f"SEC's index of recent filings lists no annual report on Form 10-K for {symbol} "
            "(for example a foreign issuer that files Form 20-F, or a fund).",
        )
    return {
        "ticker": symbol,
        "name": index["name"],
        "cik": index["cik"],
        "source": "SEC EDGAR submissions index",
        "source_url": index["source_url"],
        "retrieved_at_utc": index["retrieved_at_utc"],
        "annual_reports_on_index": len(index["filings"]),
        "filings": [
            {
                **filing,
                "url": edgar_source.filing_document_url(
                    index["cik"],
                    filing["accession_number"],
                    filing["primary_document"],
                ),
                "stored": _document_stored(symbol, filing["accession_number"]),
            }
            for filing in index["filings"][:limit]
        ],
        "note": INDEX_NOTE,
    }


def _choose_filing(
    index: dict[str, Any], accession_number: str
) -> dict[str, str]:
    symbol, filings = index["ticker"], index["filings"]
    if accession_number:
        for filing in filings:
            if filing["accession_number"] == accession_number:
                return filing
        raise _unavailable(
            REASON_UNKNOWN_ACCESSION,
            f"{accession_number} is not among the annual reports on SEC's index of recent filings for {symbol}. "
            "List them with find_filings.",
        )
    for filing in filings:
        if filing["form"] in ORIGINAL_ANNUAL_FORMS:
            return filing
    if filings:
        return filings[0]
    raise _unavailable(
        REASON_NO_ANNUAL_REPORT,
        f"SEC's index of recent filings lists no annual report on Form 10-K for {symbol} "
        "(for example a foreign issuer that files Form 20-F, or a fund).",
    )


def _keywords(query: str) -> list[str]:
    words = [
        word
        for word in re.findall(r"[a-z0-9][a-z0-9&'-]*", query.lower())
        if len(word) >= 3
    ]
    return list(
        dict.fromkeys(word for word in words if word not in _STOP_WORDS)
    )


def _snap_back(text: str, position: int, floor: int) -> int:
    """The start of the line ``position`` lies in, when that is within reach and not below ``floor``."""
    line_start = (
        text.rfind("\n", max(floor, position - SNAP_CHARS), position) + 1
    )
    return (
        line_start
        if line_start > 0
        else (floor if position - floor <= SNAP_CHARS else position)
    )


def _snap_forward(text: str, position: int, ceiling: int) -> int:
    """The end of the line ``position`` lies in (past its newline), when that is within reach and not above ``ceiling``."""
    if position >= ceiling:
        return ceiling
    line_end = text.find("\n", position, min(ceiling, position + SNAP_CHARS))
    return (
        line_end + 1
        if line_end >= 0
        else (ceiling if ceiling - position <= SNAP_CHARS else position)
    )


def _query_windows(
    text: str, start: int, end: int, query: str
) -> list[dict[str, Any]]:
    """Up to ``MAX_QUERY_WINDOWS`` passages of ``text[start:end]`` that hold most of the query's words, in document order."""
    keywords = _keywords(query)
    if not keywords:
        raise _unavailable(
            REASON_INVALID_INPUT,
            "query needs at least one word of three or more letters.",
        )
    lowered = text.lower()
    phrase = " ".join(query.lower().split())
    scored: list[tuple[int, int]] = []
    for position in range(start, max(start + 1, end), QUERY_WINDOW_STRIDE):
        chunk = lowered[position : min(end, position + QUERY_WINDOW_CHARS)]
        found = [keyword for keyword in keywords if keyword in chunk]
        if not found:
            continue
        occurrences = sum(min(chunk.count(keyword), 5) for keyword in found)
        scored.append(
            (
                len(found) * 100 + occurrences + (50 if phrase in chunk else 0),
                position,
            )
        )
    scored.sort(key=lambda item: (-item[0], item[1]))

    chosen: list[tuple[int, int]] = []
    for _, position in scored:
        begin = _snap_back(text, position, start)
        finish = _snap_forward(
            text, min(end, position + QUERY_WINDOW_CHARS), end
        )
        if any(
            begin < other_finish and other_begin < finish
            for other_begin, other_finish in chosen
        ):
            continue
        chosen.append((begin, finish))
        if len(chosen) == MAX_QUERY_WINDOWS:
            break
    windows = []
    for begin, finish in sorted(chosen):
        chunk = lowered[begin:finish]
        windows.append(
            {
                "start_offset": begin,
                "end_offset": finish,
                "text": text[begin:finish].strip("\n"),
                "query_words_found": [
                    keyword for keyword in keywords if keyword in chunk
                ],
            }
        )
    return windows


def read_filing_text(
    ticker: str,
    *,
    accession_number: str = "",
    section: str = "",
    query: str = "",
    start_offset: int = 0,
    fetch: Fetch | None = None,
    live: bool | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Read part of the text of one annual report on Form 10-K.

    With ``query`` it returns the passages that hold most of the query's words; without it,
    one passage of up to ``READ_WINDOW_CHARS`` characters starting at ``start_offset`` (0:
    the start of the item, or of the document when no item is given). ``section`` limits
    either to one item of the form.

    Args:
        ticker: Stock ticker in any case.
        accession_number: The filing to read; empty for the company's latest Form 10-K.
        section: An item of the form ('1A', 'Item 7', 'risk factors'); empty for the whole document.
        query: Words to look for; empty to read from ``start_offset``.
        start_offset: Character offset in the reading text to read from, when no query is given.
        fetch: Replaces the HTTP GET, for tests.
        live: Whether SEC EDGAR may be read; defaults to ``sec_lookup.live_lookup_enabled()``.
        now: The current time, for tests.

    Raises:
        LookupUnavailable: with ``reason`` one of the ``REASON_*`` codes of this module or
            of ``scripts/sec_lookup.py``.
    """
    accession = str(accession_number).strip()
    if accession and not _ACCESSION_RE.match(accession):
        raise _unavailable(
            REASON_INVALID_INPUT,
            f"{accession[:30]!r} is not an accession number; one looks like 0000320193-25-000079.",
        )
    item = normalise_section(section)
    wanted = " ".join(str(query).split())
    if len(wanted) > MAX_QUERY_CHARS:
        raise _unavailable(
            REASON_INVALID_INPUT,
            f"query must be at most {MAX_QUERY_CHARS} characters.",
        )
    if (
        isinstance(start_offset, bool)
        or not isinstance(start_offset, int)
        or start_offset < 0
    ):
        raise _unavailable(
            REASON_INVALID_INPUT,
            "start_offset must be a whole number, 0 or more.",
        )

    getter, allowed, moment = _settings(fetch, live, now)
    symbol = sec_lookup.normalise_ticker(ticker)
    index = filing_index(symbol, fetch=getter, allowed=allowed, now=moment)
    filing = _choose_filing(index, accession)
    text, record = _document(
        index, filing, fetch=getter, allowed=allowed, now=moment
    )

    sections = find_sections(text)
    scope: Section | None = None
    if item is not None:
        scope = next((found for found in sections if found.item == item), None)
        if scope is None:
            located = ", ".join(found.item for found in sections) or "none"
            raise _unavailable(
                REASON_SECTION_NOT_FOUND,
                f"Item {item} ({ITEM_TITLES[item]}) was not located by a heading line in filing "
                f"{filing['accession_number']}. Items located: {located}. Search the whole document with a "
                "query instead.",
            )
    scope_start, scope_end = (
        (scope.start, scope.end) if scope else (0, len(text))
    )

    def item_at(position: int) -> str | None:
        return next(
            (
                found.item
                for found in sections
                if found.start <= position < found.end
            ),
            None,
        )

    next_offset: int | None = None
    notes: list[str] = []
    if scope is not None and scope.end - scope.start < SHORT_SECTION_CHARS:
        notes.append(
            f"Item {scope.item} as located is {scope.end - scope.start} characters long. It may say only that the "
            "item does not apply or is given elsewhere in the filing; search the whole document with a query "
            "for the subject."
        )
    if wanted:
        windows = _query_windows(text, scope_start, scope_end, wanted)
        if not windows:
            notes.append(
                "No passage of the text searched holds any of the query's words."
            )
    else:
        begin = start_offset or scope_start
        if not scope_start <= begin < scope_end:
            raise _unavailable(
                REASON_INVALID_INPUT,
                f"start_offset {start_offset} lies outside the text to read (characters {scope_start} to {scope_end}).",
            )
        finish = _snap_forward(
            text, min(scope_end, begin + READ_WINDOW_CHARS), scope_end
        )
        windows = [
            {
                "start_offset": begin,
                "end_offset": finish,
                "text": text[begin:finish].strip("\n"),
            }
        ]
        next_offset = finish if finish < scope_end else None
    for window in windows:
        window["section"] = item_at(window["start_offset"])

    return {
        "ticker": symbol,
        "name": index["name"],
        "cik": index["cik"],
        "form": record["form"],
        "accession_number": record["accession_number"],
        "filing_date": record["filing_date"],
        "report_date": record["report_date"],
        "doc_id": f"{symbol}-{record['form']}-{record['accession_number']}",
        "url": record["url"],
        "sha256": record["sha256"],
        "retrieved_at_utc": record["retrieved_at_utc"],
        "source_posture": fsi_engine.POSTURE_AUTHORITATIVE,
        "total_characters": len(text),
        "section": scope.as_dict() if scope else None,
        "sections_found": [found.as_dict() for found in sections],
        "query": wanted or None,
        "windows": windows,
        "next_offset": next_offset,
        "notes": notes,
        "text_note": READING_NOTE,
    }


def stored_reading_text(ticker: str, accession_number: str) -> str:
    """The reading text of a filing that is already in the store, for checking a quotation against it.

    Raises:
        LookupUnavailable: the filing is not stored, or its bytes fail the hash check.
    """
    symbol = sec_lookup.normalise_ticker(ticker)
    if not _ACCESSION_RE.match(str(accession_number)):
        raise _unavailable(
            REASON_INVALID_INPUT,
            f"{str(accession_number)[:30]!r} is not an accession number.",
        )
    index = filing_index(
        symbol,
        fetch=sec_lookup.http_get,
        allowed=False,
        now=sec_lookup.utc_now(),
    )
    filing = _choose_filing(index, str(accession_number))
    text, _ = _document(
        index,
        filing,
        fetch=sec_lookup.http_get,
        allowed=False,
        now=sec_lookup.utc_now(),
    )
    return text

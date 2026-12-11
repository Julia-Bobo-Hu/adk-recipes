"""The filing reader: the reading text, the items of the form, the store and the two tools.

No test reads the network. SEC EDGAR is a dictionary of URLs, and the annual report in it is
text made up for these tests: it is not a filing of any company.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import pytest
from google.adk.tools import FunctionTool

from scripts import agent, edgar_source, filing_text, sec_lookup, tools

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
TICKER = "EXMP"
NAME = "Example Test Corp"
CIK = "0009999991"
LATEST = "0009999991-26-000010"
AMENDMENT = "0009999991-26-000020"
PRIOR = "0009999991-25-000007"
DAL_CIK = "0000027904"

ITEMS = [
    ("1", "Business"),
    ("1A", "Risk Factors"),
    ("1B", "Unresolved Staff Comments"),
    ("1C", "Cybersecurity"),
    ("2", "Properties"),
    ("3", "Legal Proceedings"),
    (
        "7",
        "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    ),
    ("7A", "Quantitative and Qualitative Disclosures About Market Risk"),
    ("8", "Financial Statements and Supplementary Data"),
]


def made_up_annual_report(fiscal_year: str = "2025") -> str:
    """HTML in the shape of a Form 10-K: a table of contents, then the items, with the tables a filing has."""
    contents = "".join(
        f"<tr><td>Item {item}.</td><td><a href='#i{item}'>{title}</a></td><td>{page}</td></tr>"
        for page, (item, title) in enumerate(ITEMS, start=3)
    )
    risks = "".join(
        f"<p>Risk {number}. Example Test Corp depends on supplier number {number} for component {number}, "
        "and the loss of that supplier could reduce net revenue.</p>"
        for number in range(1, 81)
    )
    body = {
        "1": "<p>Example\u200b Test Corp makes test fixtures. It was founded to be read by a unit test &amp; nothing else.</p>"
        f"<p>Our largest customer accounted for 61% of net revenue in fiscal {fiscal_year}.</p>",
        "1A": risks,
        "1B": "<p>None.</p>",
        "1C": "<p>"
        + "We maintain a cybersecurity programme that the board oversees. " * 20
        + "</p>",
        "2": "<p>" + "We lease our headquarters and two plants. " * 20 + "</p>",
        "3": "<p>" + "We are party to routine litigation. " * 25 + "</p>",
        "7": "<p>" + "Net revenue grew because volumes grew. " * 30 + "</p>"
        "<p>Item 8 of this report contains the financial statements that this discussion refers to.</p>",
        "7A": "<p>A hypothetical 100 basis point increase in interest rates would increase annual interest "
        "expense by approximately $11 million.</p>"
        "<table><tr><th>Sensitivity</th><th colspan='2'>Annual pre-tax effect</th></tr>"
        "<tr><td><div><span>Interest expense, +100 bp</span></div></td><td>$</td><td>(11</td><td>)</td><td>million</td></tr>"
        "<tr><td>Fuel, +10%</td><td>$</td><td>(40</td><td>)</td>"
        "<td>million<table><tr><td>nested</td><td>cell</td></tr></table></td></tr></table>",
        "8": "<p>Note 9. Leases. Operating lease liabilities mature as follows.</p>"
        "<table><tr><td>2026</td><td>$</td><td>12</td></tr><tr><td>2027</td><td>$</td><td>9</td></tr></table>",
    }
    items = "".join(
        f"<div id='i{item}'><span style='font-weight:bold'>Item {item}. {title}</span></div>{body[item]}"
        for item, title in ITEMS
    )
    return (
        "<html><head><title>exmp-10k</title><style>p {color: red}</style></head><body>"
        "<ix:header><ix:hidden>HIDDEN-XBRL-FACT</ix:hidden></ix:header>"
        "<script>var hidden = 'SCRIPT-TEXT';</script>"
        "<p>EXAMPLE TEST CORP</p><p>ANNUAL REPORT ON FORM 10-K</p>"
        f"<table>{contents}</table><p>PART I</p>{items}</body></html>"
    )


DOCUMENT = made_up_annual_report("2025").encode("utf-8")
PRIOR_DOCUMENT = made_up_annual_report("2024").encode("utf-8")
SUBMISSIONS_URL = filing_text.SUBMISSIONS_URL.format(cik=CIK)
DAL_SUBMISSIONS_URL = filing_text.SUBMISSIONS_URL.format(cik=DAL_CIK)
DOCUMENT_URL = edgar_source.filing_document_url(
    CIK, LATEST, "exmp-20251231.htm"
)
PRIOR_URL = edgar_source.filing_document_url(CIK, PRIOR, "exmp-20241231.htm")


def submissions(rows: list[tuple[str, str, str, str, str]]) -> bytes:
    """A submissions index holding (form, accession number, filing date, report date, primary document) rows."""
    keys = (
        "form",
        "accessionNumber",
        "filingDate",
        "reportDate",
        "primaryDocument",
    )
    return json.dumps(
        {
            "filings": {
                "recent": {
                    key: [row[index] for row in rows]
                    for index, key in enumerate(keys)
                }
            }
        }
    ).encode()


class FakeSec:
    """SEC EDGAR as a dictionary of URLs. A URL it does not hold answers 404."""

    def __init__(self) -> None:
        self.documents: dict[str, bytes] = {
            sec_lookup.TICKERS_URL: json.dumps(
                {"0": {"cik_str": int(CIK), "ticker": TICKER, "title": NAME}}
            ).encode(),
            SUBMISSIONS_URL: submissions(
                [
                    (
                        "8-K",
                        "0009999991-26-000030",
                        "2026-04-01",
                        "2026-04-01",
                        "exmp-8k.htm",
                    ),
                    (
                        "10-K/A",
                        AMENDMENT,
                        "2026-03-15",
                        "2025-12-31",
                        "exmp-20251231x10ka.htm",
                    ),
                    (
                        "10-K",
                        LATEST,
                        "2026-02-10",
                        "2025-12-31",
                        "exmp-20251231.htm",
                    ),
                    (
                        "10-Q",
                        "0009999991-25-000015",
                        "2025-11-04",
                        "2025-09-30",
                        "exmp-20250930.htm",
                    ),
                    (
                        "10-K",
                        PRIOR,
                        "2025-02-11",
                        "2024-12-31",
                        "exmp-20241231.htm",
                    ),
                    # Neither of these may reach a file name or a URL.
                    (
                        "10-K",
                        "../../etc/passwd",
                        "2024-02-11",
                        "2023-12-31",
                        "exmp-20231231.htm",
                    ),
                    (
                        "10-K",
                        "0009999991-23-000004",
                        "2023-02-11",
                        "2022-12-31",
                        "../secret.htm",
                    ),
                ]
            ),
            DAL_SUBMISSIONS_URL: submissions(
                [
                    (
                        "10-K",
                        "0000027904-26-000013",
                        "2026-02-11",
                        "2025-12-31",
                        "dal-20251231.htm",
                    )
                ]
            ),
            DOCUMENT_URL: DOCUMENT,
            PRIOR_URL: PRIOR_DOCUMENT,
        }
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url not in self.documents:
            raise HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]
        return self.documents[url]


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeSec:
    """Lookups on, both stores in a temporary directory, and SEC EDGAR replaced by ``FakeSec``."""
    monkeypatch.setenv(filing_text.FILING_STORE_ENV, str(tmp_path / "filings"))
    monkeypatch.setenv(sec_lookup.STORE_DIR_ENV, str(tmp_path / "companies"))
    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "true")
    fake = FakeSec()
    monkeypatch.setattr(sec_lookup, "http_get", fake)
    return fake


def reason_of(call, *args, **kwargs) -> str:
    with pytest.raises(sec_lookup.LookupUnavailable) as caught:
        call(*args, **kwargs)
    return caught.value.reason


# --------------------------------------------------------------------------- the reading text


def test_reading_text_keeps_table_rows_and_drops_what_a_reader_never_sees() -> (
    None
):
    text = filing_text.render_reading_text(DOCUMENT.decode("utf-8"))
    lines = text.split("\n")

    # A row is one line; a lone currency symbol or closing parenthesis joins its number, as in the bundled passages.
    assert "Sensitivity | Annual pre-tax effect" in lines
    assert "Interest expense, +100 bp | $(11) | million" in lines
    assert "2026 | $12" in lines and "2027 | $9" in lines
    # A table nested in a cell is read as part of that cell, so the outer row stays one line.
    assert "Fuel, +10% | $(40) | million nested cell" in lines
    # The table of contents and the headings of the items are lines of their own.
    assert (
        "Item 1A. | Risk Factors | 4" in lines
        and "Item 1A. Risk Factors" in lines
    )

    assert (
        "HIDDEN-XBRL-FACT" not in text
        and "SCRIPT-TEXT" not in text
        and "color: red" not in text
    )
    assert (
        "Example Test Corp makes test fixtures. It was founded to be read by a unit test & nothing else."
        in lines
    )
    assert "\u200b" not in text and "\x1f" not in text and "" not in lines
    assert filing_text.render_reading_text("") == ""


def test_items_are_located_after_the_table_of_contents() -> None:
    text = filing_text.render_reading_text(DOCUMENT.decode("utf-8"))
    sections = filing_text.find_sections(text)

    assert [section.item for section in sections] == [item for item, _ in ITEMS]
    # The heading of the item itself, not its row in the table of contents, although the first item follows
    # the table of contents at once.
    assert [section.heading for section in sections] == [
        f"Item {item}. {title}" for item, title in ITEMS
    ]
    assert all(
        before.end == after.start for before, after in pairwise(sections)
    )
    assert sections[-1].end == len(text)

    by_item = {section.item: section for section in sections}
    assert (
        text[by_item["1B"].start : by_item["1B"].end]
        == "Item 1B. Unresolved Staff Comments\nNone.\n"
    )
    # A sentence that begins with an item's number does not begin that item.
    assert (
        "Item 8 of this report contains the financial statements"
        in text[by_item["7"].start : by_item["7"].end]
    )
    assert text[by_item["8"].start :].startswith(
        "Item 8. Financial Statements and Supplementary Data\nNote 9. Leases."
    )


def test_items_without_a_table_of_contents() -> None:
    # A small filer: no table of contents, and items so short that their headings stand close together.
    short = "\n".join(
        f"Item {item}. {title}\nNot applicable." for item, title in ITEMS
    )
    assert [section.item for section in filing_text.find_sections(short)] == [
        item for item, _ in ITEMS
    ]

    # A filing that only lists its items in an index at the end: each item is the one line of the index.
    indexed = (
        "Annual report text. " * 200
        + "\n"
        + "\n".join(
            f"Item {item}. | {title} | {page}"
            for page, (item, title) in enumerate(ITEMS)
        )
    )
    sections = filing_text.find_sections(indexed)
    assert [section.item for section in sections] == [item for item, _ in ITEMS]
    assert all(
        section.end - section.start < filing_text.SHORT_SECTION_CHARS
        for section in sections
    )

    assert (
        filing_text.find_sections(
            "No headings here.\nItem 7 of this report is elsewhere."
        )
        == []
    )


def test_an_item_is_named_by_its_number_or_a_few_plain_names() -> None:
    names = {
        "1a": "1A",
        "Item 7A.": "7A",
        "ITEM 10": "10",
        "items 1": "1",
        "risk factors": "1A",
        "MD&A": "7",
        "  ": None,
    }
    assert {raw: filing_text.normalise_section(raw) for raw in names} == names
    for unknown in ("99", "1D", "seventeen", "7A and 8"):
        assert (
            reason_of(filing_text.normalise_section, unknown)
            == filing_text.REASON_INVALID_INPUT
        )
    assert set(filing_text.SECTION_ALIASES.values()) <= set(
        filing_text.ITEM_TITLES
    )


# --------------------------------------------------------------------------- SEC EDGAR and the store


def test_find_filings_lists_annual_reports_newest_first(sec: FakeSec) -> None:
    listed = filing_text.find_filings(TICKER.lower(), now=NOW)

    assert (listed["ticker"], listed["name"], listed["cik"]) == (
        TICKER,
        NAME,
        CIK,
    )
    assert [filing["accession_number"] for filing in listed["filings"]] == [
        AMENDMENT,
        LATEST,
        PRIOR,
    ]
    assert [filing["form"] for filing in listed["filings"]] == [
        "10-K/A",
        "10-K",
        "10-K",
    ]
    assert listed["filings"][1] == {
        "form": "10-K",
        "accession_number": LATEST,
        "filing_date": "2026-02-10",
        "report_date": "2025-12-31",
        "primary_document": "exmp-20251231.htm",
        "url": DOCUMENT_URL,
        "stored": False,
    }
    assert (
        listed["annual_reports_on_index"] == 3
        and listed["retrieved_at_utc"] == "2026-12-01T12:00:00Z"
    )
    assert listed["source_url"] == SUBMISSIONS_URL and sec.calls == [
        sec_lookup.TICKERS_URL,
        SUBMISSIONS_URL,
    ]

    # The index is reused for a day, then asked for again.
    assert (
        len(
            filing_text.find_filings(
                TICKER, limit=1, now=NOW + timedelta(hours=23)
            )["filings"]
        )
        == 1
    )
    assert len(sec.calls) == 2
    filing_text.find_filings(TICKER, now=NOW + timedelta(hours=25))
    assert sec.calls[2:] == [SUBMISSIONS_URL]

    for limit in (0, 11, True, "5"):
        assert (
            reason_of(filing_text.find_filings, TICKER, limit, now=NOW)
            == filing_text.REASON_INVALID_INPUT
        )


def test_a_bundled_company_needs_no_ticker_list(sec: FakeSec) -> None:
    listed = filing_text.find_filings("dal", now=NOW)
    assert (
        listed["cik"] == DAL_CIK and listed["name"] == "Delta Air Lines, Inc."
    )
    assert (
        listed["filings"][0]["url"]
        == "https://www.sec.gov/Archives/edgar/data/27904/000002790426000013/dal-20251231.htm"
    )
    assert sec.calls == [DAL_SUBMISSIONS_URL]


def test_read_an_item_and_page_through_it(sec: FakeSec) -> None:
    first = filing_text.read_filing_text(TICKER, section="1A", now=NOW)

    # The latest Form 10-K, not the amendment filed after it.
    assert (first["form"], first["accession_number"]) == ("10-K", LATEST)
    assert (
        first["doc_id"] == f"EXMP-10-K-{LATEST}"
        and first["url"] == DOCUMENT_URL
    )
    assert first["sha256"] == edgar_source.sha256_bytes(DOCUMENT)
    assert (
        first["source_posture"] == "authoritative_filing"
        and first["retrieved_at_utc"] == "2026-12-01T12:00:00Z"
    )
    assert [found["item"] for found in first["sections_found"]] == [
        item for item, _ in ITEMS
    ]
    assert (
        first["section"]["item"] == "1A"
        and first["section"]["heading"] == "Item 1A. Risk Factors"
    )
    assert first["query"] is None and first["notes"] == []

    window = first["windows"][0]
    assert (
        window["section"] == "1A"
        and window["start_offset"] == first["section"]["start_offset"]
    )
    assert window["text"].startswith(
        "Item 1A. Risk Factors\nRisk 1. Example Test Corp depends on supplier number 1 "
    )
    assert (
        first["next_offset"]
        == window["end_offset"]
        < first["section"]["end_offset"]
    )

    text = filing_text.stored_reading_text(TICKER, LATEST)
    assert first["total_characters"] == len(text)
    pieces, result = [window], first
    while result["next_offset"] is not None:
        result = filing_text.read_filing_text(
            TICKER, section="1A", start_offset=result["next_offset"], now=NOW
        )
        pieces.append(result["windows"][0])
    # The pieces are the item, nothing lost and nothing twice, and each ends where a line ends.
    item_text = text[
        first["section"]["start_offset"] : first["section"]["end_offset"]
    ]
    assert (
        "".join(
            text[piece["start_offset"] : piece["end_offset"]]
            for piece in pieces
        )
        == item_text
    )
    assert len(pieces) == 2 and all(
        text[piece["end_offset"] - 1] == "\n" for piece in pieces
    )
    longest = filing_text.READ_WINDOW_CHARS + filing_text.SNAP_CHARS
    assert all(
        piece["end_offset"] - piece["start_offset"] <= longest
        for piece in pieces
    )
    assert (
        "Risk 80. " in pieces[-1]["text"]
        and "Item 1B." not in pieces[-1]["text"]
    )

    # One fetch of the document serves every read of it.
    assert sec.calls.count(DOCUMENT_URL) == 1

    whole = filing_text.read_filing_text(TICKER, now=NOW)
    assert whole["section"] is None and whole["windows"][0]["start_offset"] == 0
    assert whole["windows"][0]["text"].startswith(
        "exmp-10k\nEXAMPLE TEST CORP\nANNUAL REPORT ON FORM 10-K\nItem 1. | Business | 3"
    )
    # An item of one or two lines says so, because in some filings it only points elsewhere.
    short = filing_text.read_filing_text(TICKER, section="1b", now=NOW)
    assert (
        short["windows"][0]["text"]
        == "Item 1B. Unresolved Staff Comments\nNone."
        and short["next_offset"] is None
    )
    assert len(short["notes"]) == 1 and short["notes"][0].startswith(
        "Item 1B as located is 41 characters long."
    )

    other = filing_text.read_filing_text(
        TICKER, accession_number=PRIOR, section="Item 1", now=NOW
    )
    assert (
        other["report_date"] == "2024-12-31"
        and "61% of net revenue in fiscal 2024." in other["windows"][0]["text"]
    )
    assert (
        other["sha256"]
        == edgar_source.sha256_bytes(PRIOR_DOCUMENT)
        != first["sha256"]
    )


def test_a_query_returns_the_passages_that_hold_its_words(sec: FakeSec) -> None:
    found = filing_text.read_filing_text(
        TICKER, query="operating lease  liabilities mature", now=NOW
    )
    assert (
        found["query"] == "operating lease liabilities mature"
        and found["next_offset"] is None
    )
    best = next(
        window
        for window in found["windows"]
        if "Note 9. Leases." in window["text"]
    )
    assert (
        "Operating lease liabilities mature as follows.\n2026 | $12\n2027 | $9"
        in best["text"]
    )
    assert best["query_words_found"] == [
        "operating",
        "lease",
        "liabilities",
        "mature",
    ]
    assert len(found["windows"]) <= filing_text.MAX_QUERY_WINDOWS
    starts = [window["start_offset"] for window in found["windows"]]
    assert starts == sorted(starts)

    # Within one item, the passage stays inside it.
    inside = filing_text.read_filing_text(
        TICKER, section="7A", query="interest expense", now=NOW
    )
    bounds = inside["section"]
    assert inside["windows"] and all(
        bounds["start_offset"] <= window["start_offset"]
        and window["end_offset"] <= bounds["end_offset"]
        and window["section"] == "7A"
        for window in inside["windows"]
    )
    assert (
        "Interest expense, +100 bp | $(11) | million"
        in inside["windows"][0]["text"]
    )

    nothing = filing_text.read_filing_text(
        TICKER, query="zebra xylophone", now=NOW
    )
    assert nothing["windows"] == [] and nothing["notes"] == [
        "No passage of the text searched holds any of the query's words."
    ]


def test_a_stored_document_is_read_with_lookups_off_and_checked_against_its_hash(
    sec: FakeSec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filing_text.read_filing_text(TICKER, section="1", now=NOW)
    fetched = len(sec.calls)

    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "false")
    later = NOW + timedelta(days=30)
    again = filing_text.read_filing_text(TICKER, section="1", now=later)
    assert (
        "Our largest customer accounted for 61% of net revenue in fiscal 2025."
        in again["windows"][0]["text"]
    )
    assert again["retrieved_at_utc"] == "2026-12-01T12:00:00Z"
    listed = filing_text.find_filings(TICKER, now=later)
    assert [filing["stored"] for filing in listed["filings"]] == [
        False,
        True,
        False,
    ]
    assert len(sec.calls) == fetched

    # What was never fetched is not available with lookups off, and the answer says what to switch on.
    with pytest.raises(sec_lookup.LookupUnavailable) as off:
        filing_text.read_filing_text(TICKER, accession_number=PRIOR, now=later)
    assert off.value.reason == sec_lookup.REASON_LIVE_OFF
    assert (
        sec_lookup.LIVE_LOOKUP_ENV in off.value.message
        and edgar_source.USER_AGENT_ENV in off.value.message
    )
    assert (
        reason_of(filing_text.find_filings, "ZZZZ", now=later)
        == sec_lookup.REASON_LIVE_OFF
    )
    assert (
        reason_of(filing_text.stored_reading_text, TICKER, PRIOR)
        == sec_lookup.REASON_LIVE_OFF
    )
    assert len(sec.calls) == fetched

    # A stored document that was changed after it was fetched is refused.
    stored = tmp_path / "filings" / TICKER / f"{LATEST}.htm"
    assert stored.read_bytes() == DOCUMENT
    stored.write_bytes(DOCUMENT.replace(b"61%", b"16%"))
    assert (
        reason_of(filing_text.read_filing_text, TICKER, section="1", now=later)
        == filing_text.REASON_BAD_DOCUMENT
    )
    assert (
        reason_of(filing_text.stored_reading_text, TICKER, LATEST)
        == filing_text.REASON_BAD_DOCUMENT
    )


def test_what_cannot_be_read_says_why(
    sec: FakeSec, monkeypatch: pytest.MonkeyPatch
) -> None:
    read, find = filing_text.read_filing_text, filing_text.find_filings
    assert (
        reason_of(find, "not a ticker!", now=NOW)
        == sec_lookup.REASON_INVALID_TICKER
    )
    assert reason_of(find, "NOPE", now=NOW) == sec_lookup.REASON_UNKNOWN_TICKER
    assert (
        reason_of(
            read, TICKER, accession_number="0009999991-20-000001", now=NOW
        )
        == filing_text.REASON_UNKNOWN_ACCESSION
    )
    # The two rows of the index with an unusable accession number or document name were left out of it.
    assert (
        reason_of(
            read, TICKER, accession_number="0009999991-23-000004", now=NOW
        )
        == filing_text.REASON_UNKNOWN_ACCESSION
    )
    for bad in (
        {"accession_number": "../../etc/passwd"},
        {"section": "99"},
        {"query": "the and for"},
        {"query": "x" * 201},
        {"start_offset": -1},
        {"start_offset": 10**9},
        {"section": "1B", "start_offset": 3},
    ):
        assert (
            reason_of(read, TICKER, now=NOW, **bad)
            == filing_text.REASON_INVALID_INPUT
        ), bad

    with pytest.raises(sec_lookup.LookupUnavailable) as missing:
        read(TICKER, section="9B", now=NOW)
    assert missing.value.reason == filing_text.REASON_SECTION_NOT_FOUND
    assert (
        "Items located: 1, 1A, 1B, 1C, 2, 3, 7, 7A, 8." in missing.value.message
        and "query" in missing.value.message
    )

    # A document without text, a company without annual reports, and a document SEC does not have.
    sec.documents[PRIOR_URL] = (
        b"<html><head></head><body><script>only()</script></body></html>"
    )
    assert (
        reason_of(read, TICKER, accession_number=PRIOR, now=NOW)
        == filing_text.REASON_NOT_READABLE
    )
    sec.documents[DAL_SUBMISSIONS_URL] = submissions(
        [("20-F", "0000027904-26-000099", "2026-03-01", "2025-12-31", "f.htm")]
    )
    assert (
        reason_of(find, "DAL", now=NOW) == filing_text.REASON_NO_ANNUAL_REPORT
    )
    assert (
        reason_of(read, "DAL", now=NOW + timedelta(seconds=1))
        == filing_text.REASON_NO_ANNUAL_REPORT
    )
    # The amendment's document is not on this SEC EDGAR, and nothing has stored it: every read of it has to fetch.
    assert (
        reason_of(read, TICKER, accession_number=AMENDMENT, now=NOW)
        == filing_text.REASON_NOT_ON_EDGAR
    )

    def no_contact(url: str) -> bytes:
        raise RuntimeError(
            f"Set {edgar_source.USER_AGENT_ENV}='Your Organisation contact@your-domain'"
        )

    monkeypatch.setattr(sec_lookup, "http_get", no_contact)
    assert (
        reason_of(read, TICKER, accession_number=AMENDMENT, now=NOW)
        == sec_lookup.REASON_NO_CONTACT
    )

    def unreachable(url: str) -> bytes:
        raise URLError("timed out")

    monkeypatch.setattr(sec_lookup, "http_get", unreachable)
    assert (
        reason_of(read, TICKER, accession_number=AMENDMENT, now=NOW)
        == sec_lookup.REASON_SEC_UNAVAILABLE
    )
    # A list fetched earlier, with the time it was fetched, is better than none when SEC cannot be reached.
    stale = find(TICKER, now=NOW + timedelta(days=3))
    assert (
        stale["retrieved_at_utc"] == "2026-12-01T12:00:00Z"
        and len(stale["filings"]) == 3
    )


def test_a_quotation_can_be_checked_against_the_stored_text(
    sec: FakeSec,
) -> None:
    filing_text.read_filing_text(TICKER, section="7A", now=NOW)
    text = filing_text.stored_reading_text(TICKER, LATEST)
    assert filing_text.quote_is_in_text(
        text,
        "would increase annual  interest\nexpense by approximately $11 million",
    )
    assert filing_text.quote_is_in_text(
        text, "Interest expense, +100 bp | $(11) | million"
    )
    assert not filing_text.quote_is_in_text(
        text,
        "would increase annual interest expense by approximately $12 million",
    )
    assert not filing_text.quote_is_in_text(text, "  \n ")
    assert (
        reason_of(filing_text.stored_reading_text, TICKER, "not-an-accession")
        == filing_text.REASON_INVALID_INPUT
    )


# --------------------------------------------------------------------------- the tools and the agent


def test_the_two_tools_answer_in_the_shapes_of_the_skill(sec: FakeSec) -> None:
    definitions = tools.filing_text_tool_definitions()
    samples: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {
        "find_filings": (
            {"ticker": "exmp"},
            {"ticker": "exmp", "limit": 99},
            "invalid_input",
        ),
        "read_filing_text": (
            {"ticker": "exmp", "section": "7A"},
            {"ticker": "exmp", "section": "9B"},
            "section_not_found",
        ),
    }
    assert (
        set(definitions)
        == set(samples)
        == {function.__name__ for function in tools.FILING_TEXT_TOOLS}
    )
    # They stand apart from the eleven evaluated tools.
    assert (
        not set(definitions) & set(tools.tool_definitions())
        and len(tools.AGENT_TOOLS) == 11
    )
    assert not set(definitions) & set(tools.PARAM_MODELS)

    for name, (good, bad, error_code) in samples.items():
        definition = definitions[name]
        ok_shape, error_shape = definition["outputSchema"]["oneOf"]
        assert set(definition["annotations"]) == {
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        }
        assert (
            definition["annotations"]["openWorldHint"] is True
            and definition["annotations"]["readOnlyHint"] is False
        )
        assert len(definition["description"]) > 200, name

        ok = tools.call_tool(name, good)
        assert ok["status"] == "ok", name
        assert all(key in ok for key in ok_shape["required"]), name

        error = tools.call_tool(name, bad)
        assert (
            error["status"] == "error" and error["error_code"] == error_code
        ), name
        assert all(key in error for key in error_shape["required"]), name

        # ADK declaration: every parameter keeps its description.
        function = next(
            function
            for function in tools.FILING_TEXT_TOOLS
            if function.__name__ == name
        )
        schema = (
            FunctionTool(function)._get_declaration().parameters_json_schema
        )
        model_name = schema["properties"]["params"]["$ref"].split("/")[-1]
        properties = schema["$defs"][model_name]["properties"]
        assert properties and all(
            prop.get("description") for prop in properties.values()
        ), name

    read = tools.call_tool(
        "read_filing_text", {"ticker": "exmp", "section": "7A"}
    )
    assert (
        "Interest expense, +100 bp | $(11) | million"
        in read["windows"][0]["text"]
    )
    assert json.loads(json.dumps(read)) == read
    for code in (
        "live_lookup_disabled",
        "sec_contact_missing",
        "stored_document_failed_hash_check",
        "document_has_no_text",
    ):
        assert f'"{code}"' in definitions["read_filing_text"]["description"], (
            code
        )


def test_the_agent_reads_filing_text_only_when_lookups_are_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluated = [function.__name__ for function in tools.AGENT_TOOLS]

    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "false")
    monkeypatch.setenv("FSI_MARKET_LIVE_LOOKUP", "false")
    plain = agent.build_root_agent(review=False)
    assert [
        tool.__name__ for tool in plain.tools
    ] == evaluated and plain.instruction == agent.INSTRUCTION

    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "true")
    reading = agent.build_root_agent(review=False)
    assert [tool.__name__ for tool in reading.tools] == [
        *evaluated,
        "find_filings",
        "read_filing_text",
        "get_ltm_financials",
    ]
    assert (
        reading.instruction
        == agent.INSTRUCTION
        + agent.FILING_TEXT_INSTRUCTION
        + agent.LTM_INSTRUCTION
    )
    for rule in (
        "15. ",
        "16. ",
        "17. ",
        "18. ",
        "read_filing_text",
        "find_filings",
        "next_offset",
    ):
        assert rule in agent.FILING_TEXT_INSTRUCTION, rule

    # What the caller asks for decides, whatever the environment says: the evaluation asks for the eleven tools.
    assert [
        tool.__name__
        for tool in agent.build_root_agent(
            review=False,
            filing_text=False,
            ltm_financials=False,
            market_data=False,
        ).tools
    ] == evaluated
    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "false")
    assert (
        len(
            agent.build_root_agent(
                review=False,
                filing_text=True,
                ltm_financials=False,
                market_data=False,
            ).tools
        )
        == 13
    )

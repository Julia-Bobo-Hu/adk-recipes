"""Offline tests for FRED keyless public CSV market-data scenarios (scripts/market_data.py)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError

import pytest
from google.adk.tools import FunctionTool

from scripts import agent, fsi_engine, market_data, sec_lookup, tools

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

DGS10_CSV = (
    b"observation_date,DGS10\n"
    b"2025-09-26,4.18\n"
    b"2025-12-26,4.14\n"
    b"2025-12-30,4.12\n"
    b"2025-12-31,4.17\n"
    b"2026-01-01,.\n"
    b"2026-11-27,.\n"
    b"2026-11-30,4.42\n"
)

WTI_CSV = (
    b"DATE,DCOILWTICO\n"
    b"2025-09-26,69.50\n"
    b"2025-12-26,70.20\n"
    b"2025-12-31,71.72\n"
    b"2026-01-01,.\n"
    b"2026-11-25,68.13\n"
)


class FakeFred:
    """In-memory stand-in for fred.stlouisfed.org."""

    def __init__(self) -> None:
        self.payloads: dict[str, bytes] = {
            market_data.FRED_CSV_URL.format(series_id="DGS10"): DGS10_CSV,
            market_data.FRED_CSV_URL.format(series_id="DCOILWTICO"): WTI_CSV,
        }
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url not in self.payloads:
            raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        return self.payloads[url]


@pytest.fixture
def fred_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeFred:
    fake = FakeFred()
    monkeypatch.setenv(
        market_data.MARKET_STORE_ENV, str(tmp_path / "market_store")
    )
    monkeypatch.setenv(market_data.MARKET_LIVE_LOOKUP_ENV, "true")
    monkeypatch.setattr(market_data, "http_get", fake)
    # Rebind default fetch argument through call_tool -> market_data.get_market_move by patching http_get
    orig_get_market_move = market_data.get_market_move
    orig_fetch_series = market_data.fetch_series
    orig_load_series = market_data.load_series

    def patched_fetch_series(series_id: str, *, fetch=fake, now=NOW):
        return orig_fetch_series(series_id, fetch=fetch, now=now)

    def patched_load_series(spec, *, fetch=fake, live=None, now=NOW):
        return orig_load_series(spec, fetch=fetch, live=live, now=now)

    def patched_get_market_move(**kwargs):
        kwargs.setdefault("fetch", fake)
        kwargs.setdefault("now", NOW)
        return orig_get_market_move(**kwargs)

    monkeypatch.setattr(market_data, "fetch_series", patched_fetch_series)
    monkeypatch.setattr(market_data, "load_series", patched_load_series)
    monkeypatch.setattr(market_data, "get_market_move", patched_get_market_move)
    return fake


def test_exact_decimal_bps_and_oil_pct_moves_and_non_authoritative_posture(
    fred_env: FakeFred,
) -> None:
    result = tools.call_tool("get_market_move", {"start_date": "2025-12-31"})
    assert result["status"] == "ok"
    assert result["source_posture"] == "public_market_series"
    assert result["source_posture"] != fsi_engine.POSTURE_AUTHORITATIVE
    # DGS10: (4.42 - 4.17) * 100 = +25.00 bps
    assert result["scenario_inputs"]["rate_bps"] == "25.00"
    # WTI: (68.13 - 71.72) / 71.72 * 100 = -3.59 / 71.72 * 100 = -5.00557... -> -5.01%
    assert result["scenario_inputs"]["oil_pct"] == "-5.01"
    assert result["series"]["rate"]["start_observation"] == {
        "date": "2025-12-31",
        "value": "4.17",
    }
    assert result["series"]["rate"]["end_observation"] == {
        "date": "2026-11-30",
        "value": "4.42",
    }
    assert result["series"]["oil"]["end_observation"] == {
        "date": "2026-11-25",
        "value": "68.13",
    }
    # DGS10 ends 2026-11-30 while WTI ends 2026-11-25 -> note explains the publication lag
    assert any("differ across FRED series" in note for note in result["notes"])


def test_weekend_and_holiday_dates_roll_back_with_note_and_distant_gaps_fail(
    fred_env: FakeFred,
) -> None:
    # 2025-12-28 is a Sunday; prior observation in fixture is 2025-12-26. 2026-01-01 is "." -> rolls back to 2025-12-31.
    result = tools.call_tool(
        "get_market_move",
        {
            "start_date": "2025-12-28",
            "end_date": "2026-01-01",
            "oil_series": "none",
        },
    )
    assert result["status"] == "ok"
    assert result["scenario_inputs"] == {"rate_bps": "3.00", "oil_pct": "0"}
    assert "oil" not in result["series"]
    assert result["series"]["rate"]["start_observation"]["date"] == "2025-12-26"
    assert result["series"]["rate"]["end_observation"]["date"] == "2025-12-31"
    assert len(result["notes"]) == 2

    too_early = tools.call_tool("get_market_move", {"start_date": "2020-01-01"})
    assert (
        too_early["status"] == "error"
        and too_early["error_code"] == "no_observation_in_window"
    )


def test_start_date_from_bundled_ticker_and_modal_book_year_end(
    fred_env: FakeFred,
) -> None:
    by_ticker = tools.call_tool("get_market_move", {"ticker": "DAL"})
    assert by_ticker["status"] == "ok"
    assert by_ticker["window"]["resolved_start_date"] == "2025-12-31"
    assert "DAL" in by_ticker["window"]["start_date_basis"]

    by_book = tools.call_tool("get_market_move", {"book_id": "next27_flagship"})
    assert by_book["status"] == "ok"
    assert by_book["window"]["resolved_start_date"] == "2025-12-31"
    # next27_flagship includes AAPL (Sep year-end) / NVDA (Jan year-end) alongside Dec 31 filers -> noted
    assert any(
        "other Form 10-K period ends" in note for note in by_book["notes"]
    )

    # scenario_inputs feed directly into run_portfolio_shock_analysis
    shock = tools.call_tool(
        "run_portfolio_shock_analysis",
        {"book_id": "next27_flagship", **by_book["scenario_inputs"]},
    )
    assert shock["status"] == "ok"


def test_store_reuse_offline_fallback_and_sha256_tamper_detection(
    fred_env: FakeFred, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tools.call_tool("get_market_move", {"start_date": "2025-12-31"})
    assert (
        first["status"] == "ok"
        and first["series"]["rate"]["data_origin"] == "fred_live"
    )
    assert len(fred_env.calls) == 2

    # Second call within 12h reads from local_store with zero HTTP calls
    second = tools.call_tool("get_market_move", {"start_date": "2025-12-31"})
    assert (
        second["status"] == "ok"
        and second["series"]["rate"]["data_origin"] == "local_store"
    )
    assert len(fred_env.calls) == 2

    # Offline mode still reads stored CSVs when SHA-256 matches
    monkeypatch.setenv(market_data.MARKET_LIVE_LOOKUP_ENV, "false")
    offline = tools.call_tool("get_market_move", {"start_date": "2025-12-31"})
    assert offline["status"] == "ok"

    # Unstored series with lookups off fails cleanly
    disabled = tools.call_tool(
        "get_market_move", {"start_date": "2025-12-31", "rate_series": "SOFR"}
    )
    assert (
        disabled["status"] == "error"
        and disabled["error_code"] == "market_lookup_disabled"
    )

    # Tampering with stored CSV bytes triggers stored_series_failed_hash_check
    csv_path = market_data.store_dir() / "DGS10.csv"
    csv_path.write_bytes(csv_path.read_bytes() + b"2026-12-01,9.99\n")
    tampered = tools.call_tool("get_market_move", {"start_date": "2025-12-31"})
    assert (
        tampered["status"] == "error"
        and tampered["error_code"] == "stored_series_failed_hash_check"
    )


def test_input_validation_and_agent_wiring(
    fred_env: FakeFred, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_args in (
        {},
        {"start_date": "not-a-date"},
        {"start_date": "2025-12-31", "end_date": "2025-01-01"},
        {
            "start_date": "2025-12-31",
            "rate_series": "none",
            "oil_series": "none",
        },
        {"start_date": "2025-12-31", "rate_series": "BOGUS"},
        {"book_id": "unknown_book"},
        {"ticker": "DAL", "book_id": "next27_flagship"},
    ):
        err = tools.call_tool("get_market_move", bad_args)
        assert (
            err["status"] == "error" and err["error_code"] == "invalid_input"
        ), bad_args

    definitions = tools.market_data_tool_definitions()
    assert set(definitions) == {"get_market_move"}
    schema = definitions["get_market_move"]["inputSchema"]
    assert all(
        prop.get("description") for prop in schema["properties"].values()
    )
    assert FunctionTool(tools.get_market_move).name == "get_market_move"

    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "false")
    monkeypatch.setenv(market_data.MARKET_LIVE_LOOKUP_ENV, "true")
    built = agent.build_root_agent(review=False)
    assert [t.__name__ for t in built.tools] == [
        *[f.__name__ for f in tools.AGENT_TOOLS],
        "get_market_move",
    ]
    assert agent.MARKET_DATA_INSTRUCTION in built.instruction

"""Offline tests for stitched trailing-twelve-month (LTM) financials (scripts/ltm_financials.py)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError

import pytest
from google.adk.tools import FunctionTool

from scripts import (
    edgar_source,
    ltm_financials,
    reported_financials,
    sec_lookup,
    tools,
)

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
CIK_STITCH = "0009999901"
CIK_ANNUAL = "0009999902"
CIK_RETAIL = "0009999903"

K_ACCN = "0009999901-26-000010"
Q2_ACCN = "0009999901-26-000045"
ANNUAL_K_ACCN = "0009999902-26-000011"
RETAIL_K_ACCN = "0009999903-25-000070"
RETAIL_Q_ACCN = "0009999903-26-000019"


def _duration_row(
    start: str,
    end: str,
    val: int | str,
    form: str,
    accn: str,
    filed: str,
    fy: int = 2025,
) -> dict:
    return {
        "start": start,
        "end": end,
        "val": val,
        "form": form,
        "accn": accn,
        "filed": filed,
        "fy": fy,
    }


def _instant_row(
    end: str, val: int | str, form: str, accn: str, filed: str, fy: int = 2025
) -> dict:
    return {
        "end": end,
        "val": val,
        "form": form,
        "accn": accn,
        "filed": filed,
        "fy": fy,
    }


def _make_stitched_company_facts() -> dict:
    """FY2025 10-K + Q2 2026 10-Q (carrying both 3-month Q2 and 6-month YTD rows, plus prior-year comparatives)."""
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            # FY2025 = $1,000m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                1_000_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            # Q2 single-quarter 3-month row ($310m) — must NOT be mistaken for 6-month YTD!
                            _duration_row(
                                "2026-04-01",
                                "2026-06-30",
                                310_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-04-01",
                                "2025-06-30",
                                260_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            # 6-month YTD 2026 = $580m, comparative 6-month YTD 2025 = $480m -> LTM = 1000 + 580 - 480 = $1,100m
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                580_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                480_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            # 400 + 240 - 190 = $450m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                400_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                240_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                190_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            # 200 + 130 - 110 = $220m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                200_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                130_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                110_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": {
                    "units": {
                        "USD": [
                            # 180 + 120 - 100 = $200m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                180_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                120_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                100_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "IncomeTaxExpenseBenefit": {
                    "units": {
                        "USD": [
                            # 36 + 26 - 20 = $42m -> LTM effective tax rate = 42 / 200 = 21.00%
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                36_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                26_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                20_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            # 144 + 94 - 80 = $158m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                144_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                94_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                80_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            # 250 + 140 - 115 = $275m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                250_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                140_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                115_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            # 60 + 35 - 25 = $70m -> LTM FCF = 275 - 70 = $205m
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                60_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                35_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                25_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                # Mismatched tags across 10-K and 10-Q for cost_of_revenue -> must NOT stitch across tags!
                "CostOfRevenue": {
                    "units": {
                        "USD": [
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                600_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                        ]
                    }
                },
                "CostOfGoodsAndServicesSold": {
                    "units": {
                        "USD": [
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                340_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                290_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                # Non-additive EPS and shares present in facts -> must stay out of flow_items!
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                "2.88",
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _duration_row(
                                "2026-01-01",
                                "2026-06-30",
                                "1.95",
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                            _duration_row(
                                "2025-01-01",
                                "2025-06-30",
                                "1.60",
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                # Balance-sheet items -> report latest instant date (2026-06-30), never sum!
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            _instant_row(
                                "2025-12-31",
                                300_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _instant_row(
                                "2026-06-30",
                                355_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
                "LongTermDebtNoncurrent": {
                    "units": {
                        "USD": [
                            _instant_row(
                                "2025-12-31",
                                500_000_000,
                                "10-K",
                                K_ACCN,
                                "2026-02-15",
                                2025,
                            ),
                            _instant_row(
                                "2026-06-30",
                                475_000_000,
                                "10-Q",
                                Q2_ACCN,
                                "2026-08-05",
                                2026,
                            ),
                        ]
                    }
                },
            }
        }
    }


def _make_annual_only_facts() -> dict:
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                800_000_000,
                                "10-K",
                                ANNUAL_K_ACCN,
                                "2026-02-20",
                                2025,
                            ),
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            _duration_row(
                                "2025-01-01",
                                "2025-12-31",
                                120_000_000,
                                "10-K",
                                ANNUAL_K_ACCN,
                                "2026-02-20",
                                2025,
                            ),
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {
                        "USD": [
                            _instant_row(
                                "2025-12-31",
                                210_000_000,
                                "10-K",
                                ANNUAL_K_ACCN,
                                "2026-02-20",
                                2025,
                            ),
                        ]
                    }
                },
            }
        }
    }


def _make_52_week_facts() -> dict:
    """52/53-week fiscal calendar (like AAPL): FY ends 2025-09-27, Q1 10-Q runs 2025-09-28..2025-12-27 vs 2024-09-29..2024-12-28."""
    return {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            _duration_row(
                                "2024-09-29",
                                "2025-09-27",
                                400_000_000_000,
                                "10-K",
                                RETAIL_K_ACCN,
                                "2025-10-31",
                                2025,
                            ),
                            _duration_row(
                                "2025-09-28",
                                "2025-12-27",
                                130_000_000_000,
                                "10-Q",
                                RETAIL_Q_ACCN,
                                "2026-01-30",
                                2026,
                            ),
                            _duration_row(
                                "2024-09-29",
                                "2024-12-28",
                                120_000_000_000,
                                "10-Q",
                                RETAIL_Q_ACCN,
                                "2026-01-30",
                                2026,
                            ),
                        ]
                    }
                }
            }
        }
    }


class FakeSecLtm:
    def __init__(self) -> None:
        self.documents: dict[str, bytes] = {
            sec_lookup.TICKERS_URL: json.dumps(
                {
                    "0": {
                        "cik_str": int(CIK_STITCH),
                        "ticker": "STCH",
                        "title": "Stitched Example Corp",
                    },
                    "1": {
                        "cik_str": int(CIK_ANNUAL),
                        "ticker": "ANNL",
                        "title": "Annual Only Corp",
                    },
                    "2": {
                        "cik_str": int(CIK_RETAIL),
                        "ticker": "RETL",
                        "title": "Fifty-Two Week Corp",
                    },
                }
            ).encode("utf-8"),
            reported_financials.COMPANYFACTS_URL.format(
                cik=CIK_STITCH
            ): json.dumps(_make_stitched_company_facts()).encode("utf-8"),
            reported_financials.COMPANYFACTS_URL.format(
                cik=CIK_ANNUAL
            ): json.dumps(_make_annual_only_facts()).encode("utf-8"),
            reported_financials.COMPANYFACTS_URL.format(
                cik=CIK_RETAIL
            ): json.dumps(_make_52_week_facts()).encode("utf-8"),
        }
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url not in self.documents:
            raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        return self.documents[url]


@pytest.fixture
def ltm_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSecLtm:
    fake = FakeSecLtm()
    monkeypatch.setenv(
        sec_lookup.STORE_DIR_ENV, str(tmp_path / "company_store")
    )
    monkeypatch.setenv(
        ltm_financials.LTM_STORE_DIR_ENV, str(tmp_path / "ltm_store")
    )
    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "true")
    monkeypatch.setenv(
        edgar_source.USER_AGENT_ENV, "Test Suite contact@test.org"
    )

    orig_get = ltm_financials.get_ltm_financials

    def patched_get(tickers: list[str], **kwargs):
        kwargs.setdefault("fetch", fake)
        kwargs.setdefault("now", NOW)
        return orig_get(tickers, **kwargs)

    monkeypatch.setattr(ltm_financials, "get_ltm_financials", patched_get)
    return fake


def test_stitched_ltm_flow_bridge_metrics_balance_sheet_and_non_additive_guards(
    ltm_env: FakeSecLtm,
) -> None:
    result = tools.call_tool("get_ltm_financials", {"tickers": ["STCH"]})
    assert result["status"] == "ok"
    comp = result["companies"][0]
    assert comp["ltm_status"] == "stitched_from_10k_and_10q"
    assert comp["period"]["period_start"] == "2025-07-01"
    assert comp["period"]["period_end"] == "2026-06-30"

    rev = comp["flow_items"]["revenue"]
    assert rev["annual_value"] == "1000"
    assert rev["current_ytd_value"] == "580"
    assert rev["prior_ytd_value"] == "480"
    assert rev["value"] == "1100"
    assert (
        rev["annual_accession"] == K_ACCN
        and rev["quarterly_accession"] == Q2_ACCN
    )

    assert comp["flow_items"]["gross_profit"]["value"] == "450"
    assert comp["flow_items"]["operating_income"]["value"] == "220"
    assert comp["flow_items"]["pretax_income"]["value"] == "200"
    assert comp["flow_items"]["income_tax"]["value"] == "42"
    assert comp["flow_items"]["net_income"]["value"] == "158"
    assert comp["flow_items"]["operating_cash_flow"]["value"] == "275"
    assert comp["flow_items"]["capital_expenditure"]["value"] == "70"

    # Computed metrics in exact Decimal
    assert comp["computed"]["operating_margin_pct"] == "20.00"  # 220 / 1100
    assert comp["computed"]["effective_tax_rate_pct"] == "21.00"  # 42 / 200
    assert comp["computed"]["free_cash_flow"] == "205"  # 275 - 70
    assert Decimal(comp["computed"]["gross_margin_pct"]) == Decimal(
        "40.91"
    )  # 450 / 1100 = 40.909...

    # Non-additive duration items and mismatched-tag items are never in flow_items
    for key in (
        "diluted_eps",
        "diluted_shares",
        "effective_tax_rate",
        "cost_of_revenue",
    ):
        assert key not in comp["flow_items"]
        assert key in comp["not_stitched"]

    # Balance-sheet items are reported as of 2026-06-30, never summed (300 + 355 != 355)
    assert comp["balance_sheet"]["cash_and_equivalents"] == {
        "value": "355",
        "as_of": "2026-06-30",
        "tag": "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "accession_number": Q2_ACCN,
    }
    assert comp["balance_sheet"]["long_term_debt"]["value"] == "475"

    # Both 10-K and 10-Q filings carry clickable SEC EDGAR archive index URLs
    assert comp["filings"][K_ACCN]["url"].endswith(f"/{K_ACCN}-index.htm")
    assert comp["filings"][Q2_ACCN]["url"].endswith(f"/{Q2_ACCN}-index.htm")


def test_annual_is_latest_and_52_week_calendar_alignment(
    ltm_env: FakeSecLtm,
) -> None:
    result = tools.call_tool(
        "get_ltm_financials", {"tickers": ["ANNL", "RETL", "ZZZZQ"]}
    )
    assert result["status"] == "ok"
    by_ticker = {c["ticker"]: c for c in result["companies"]}

    annl = by_ticker["ANNL"]
    assert annl["ltm_status"] == "annual_is_latest"
    assert annl["period"]["period_end"] == "2025-12-31"
    assert annl["flow_items"]["revenue"]["value"] == "800"
    assert annl["balance_sheet"]["cash_and_equivalents"]["value"] == "210"
    assert any(
        "already the most recent 12-month period" in note
        for note in annl["notes"]
    )

    retl = by_ticker["RETL"]
    assert retl["ltm_status"] == "stitched_from_10k_and_10q"
    # 400,000 + 130,000 - 120,000 = 410,000 USDm
    assert retl["flow_items"]["revenue"]["value"] == "410000"
    assert retl["period"]["period_start"] == "2024-12-29"
    assert retl["period"]["period_end"] == "2025-12-27"

    assert result["not_available"] == [
        {
            "ticker": "ZZZZQ",
            "reason": "unknown_ticker",
            "message": "ZZZZQ is not in SEC's list of company tickers.",
        }
    ]


def test_ltm_store_reuse_hash_tamper_and_tool_schema(
    ltm_env: FakeSecLtm, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tools.call_tool("get_ltm_financials", {"tickers": ["STCH"]})
    assert (
        first["status"] == "ok"
        and first["companies"][0]["data_origin"] == "sec_live"
    )
    calls_before = len(ltm_env.calls)

    # Stored record works even with lookups off
    monkeypatch.setenv(sec_lookup.LIVE_LOOKUP_ENV, "false")
    cached = tools.call_tool("get_ltm_financials", {"tickers": ["STCH"]})
    assert (
        cached["status"] == "ok"
        and cached["companies"][0]["data_origin"] == "local_store"
    )
    assert len(ltm_env.calls) == calls_before

    # Unstored ticker with lookups off returns live_lookup_disabled
    disabled = tools.call_tool("get_ltm_financials", {"tickers": ["ANNL"]})
    assert (
        disabled["status"] == "error"
        and disabled["error_code"] == "live_lookup_disabled"
    )

    # Tampering with stored value breaks facts_sha256 -> refused
    stored_path = ltm_financials.store_dir() / "STCH.json"
    tampered_doc = json.loads(stored_path.read_text(encoding="utf-8"))
    tampered_doc["flow_items"]["revenue"]["value"] = "999999"
    stored_path.write_text(json.dumps(tampered_doc), encoding="utf-8")
    bad = tools.call_tool("get_ltm_financials", {"tickers": ["STCH"]})
    assert (
        bad["status"] == "error"
        and bad["error_code"] == "stored_record_failed_hash_check"
    )

    definitions = tools.ltm_tool_definitions()
    assert set(definitions) == {"get_ltm_financials"}
    schema = definitions["get_ltm_financials"]["inputSchema"]
    assert all(
        prop.get("description") for prop in schema["properties"].values()
    )
    assert FunctionTool(tools.get_ltm_financials).name == "get_ltm_financials"

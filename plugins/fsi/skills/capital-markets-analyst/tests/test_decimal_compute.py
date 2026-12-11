"""Unit, semantic-selector, and DoS tests for scripts/decimal_compute.py."""

from __future__ import annotations

import time
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import decimal_compute, tools


def _fake_event(
    invocation_id: str,
    responses: list[tuple[str, dict[str, Any]]],
    *,
    via_parts: bool = False,
) -> Any:
    if via_parts:
        parts = [
            SimpleNamespace(
                function_response=SimpleNamespace(name=name, response=resp)
            )
            for name, resp in responses
        ]
        return SimpleNamespace(
            invocation_id=invocation_id, content=SimpleNamespace(parts=parts)
        )
    wrapped = [
        SimpleNamespace(name=name, response=resp) for name, resp in responses
    ]
    return SimpleNamespace(
        invocation_id=invocation_id, get_function_responses=lambda: wrapped
    )


# --------------------------------------------------------------------------- core math & H08


def test_h08_nvda_two_year_cumulative_revenue_growth() -> None:
    res = decimal_compute.evaluate_batch(
        expressions=[
            {
                "name": "nvda_two_year_growth_pct",
                "expr": "pct_change(rev_2026, rev_2024) * 100",
                "round_digits": 2,
                "unit": "%",
            }
        ],
        values=[
            {"name": "rev_2024", "value": "60922"},
            {"name": "rev_2026", "value": "215938"},
        ],
    )
    assert res["status"] == "ok"
    assert res["rounding"] == "ROUND_HALF_UP"
    entry = res["results"]["nvda_two_year_growth_pct"]
    assert entry["value"] == "254.45"
    assert entry["unit"] == "%"
    assert entry["exact"].startswith("254.4499")
    assert res["resolved_inputs"] == {}
    assert res["skipped_references"] == []
    assert res["resolved_inputs_truncated"] is False


def test_all_twelve_pure_math_functions_and_batch_chaining() -> None:
    res = decimal_compute.evaluate_batch(
        expressions=[
            {"name": "s_sum", "expr": "sum(xs)", "round_digits": 2},
            {"name": "s_var_sum", "expr": "sum(1, 2, 3.5)", "round_digits": 2},
            {"name": "s_mean", "expr": "mean(xs)", "round_digits": 4},
            {
                "name": "s_med_even",
                "expr": "median([10, 20, 30, 40])",
                "round_digits": 2,
            },
            {
                "name": "s_med_odd",
                "expr": "median(30, 10, 20)",
                "round_digits": 2,
            },
            {"name": "s_min", "expr": "min(xs)", "round_digits": 2},
            {"name": "s_max", "expr": "max(xs)", "round_digits": 2},
            {"name": "s_count", "expr": "count(xs)", "round_digits": 0},
            {"name": "s_count_empty", "expr": "count([])", "round_digits": 0},
            {"name": "s_abs", "expr": "abs(-42.5)", "round_digits": 2},
            {
                "name": "s_round_half_up",
                "expr": "round(2.5, 0)",
                "round_digits": 0,
            },
            {
                "name": "s_round_neg_digits",
                "expr": "round(1250, -2)",
                "round_digits": 0,
            },
            {
                "name": "s_pct",
                "expr": "pct_change(150, 100) * 100",
                "round_digits": 2,
                "unit": "%",
            },
            {
                "name": "s_cagr",
                "expr": "cagr(121, 100, 2) * 100",
                "round_digits": 2,
                "unit": "%",
            },
            {"name": "s_ratio", "expr": "ratio(1, 3)", "round_digits": 4},
            # Downstream expression reads exact unrounded s_ratio (1/3), not 0.3333.
            {"name": "s_chain_exact", "expr": "s_ratio * 3", "round_digits": 6},
            {
                "name": "s_wavg",
                "expr": "weighted_avg(xs, ws)",
                "round_digits": 2,
            },
        ],
        values=[
            {"name": "xs", "series": ["10", "20", "30"]},
            {"name": "ws", "series": ["1", "2", "3"]},
        ],
    )
    assert res["status"] == "ok", res
    r = res["results"]
    assert r["s_sum"]["value"] == "60.00"
    assert r["s_var_sum"]["value"] == "6.50"
    assert r["s_mean"]["value"] == "20.0000"
    assert r["s_med_even"]["value"] == "25.00"
    assert r["s_med_odd"]["value"] == "20.00"
    assert r["s_min"]["value"] == "10.00"
    assert r["s_max"]["value"] == "30.00"
    assert r["s_count"]["value"] == "3"
    assert r["s_count_empty"]["value"] == "0"
    assert r["s_abs"]["value"] == "42.50"
    assert r["s_round_half_up"]["value"] == "3"
    assert r["s_round_neg_digits"]["value"] == "1300"
    assert r["s_pct"]["value"] == "50.00"
    assert r["s_cagr"]["value"] == "10.00"
    assert r["s_ratio"]["value"] == "0.3333"
    assert r["s_chain_exact"]["value"] == "1.000000"
    assert r["s_wavg"]["value"] == "23.33"


def test_negative_zero_normalization_and_round_digits_none_and_negative() -> (
    None
):
    res = decimal_compute.evaluate_batch(
        expressions=[
            {"name": "neg_zero_unrounded", "expr": "-0.0"},
            {"name": "neg_zero_rounded", "expr": "-0.0001", "round_digits": 2},
            {"name": "unrounded_exact", "expr": "10.5000 + 0"},
            {"name": "hundreds", "expr": "1250", "round_digits": -2},
        ],
    )
    assert res["status"] == "ok", res
    assert res["results"]["neg_zero_unrounded"]["value"] == "0"
    assert res["results"]["neg_zero_unrounded"]["exact"] == "0"
    assert res["results"]["neg_zero_rounded"]["value"] == "0.00"
    assert res["results"]["unrounded_exact"]["value"] == "10.5"
    assert res["results"]["unrounded_exact"]["exact"] == "10.5"
    assert res["results"]["hundreds"]["value"] == "1300"


# --------------------------------------------------------------------------- semantic selectors & KeyedSeries


def test_semantic_selectors_reported_col_fact_prev_and_sparse_keyed_alignment() -> (
    None
):
    nvda_resp = tools.call_tool(
        "get_reported_financials",
        {"tickers": ["NVDA"], "fiscal_years": 3, "fields": ["revenue"]},
    )
    all_20 = sorted(tools.fsi_engine.load_sample_book()["companies"])
    screen_resp = tools.call_tool(
        "get_reported_financials",
        {
            "tickers": all_20,
            "fiscal_years": 1,
            "fields": ["revenue", "operating_margin_pct"],
        },
    )
    single_fact = tools.call_tool(
        "lookup_statutory_filing_facts", {"ticker": "DAL", "sections": ["xbrl"]}
    )
    batch_fact = tools.call_tool(
        "lookup_statutory_filing_facts",
        {"tickers": ["UAL", "JPM"], "sections": ["xbrl"]},
    )
    # Inject a None XBRL value to verify extract_turn_index skips None cleanly.
    batch_fact_with_none = {
        **batch_fact,
        "companies": [
            {
                **batch_fact["companies"][0],
                "xbrl": {
                    **batch_fact["companies"][0]["xbrl"],
                    "nullable_metric": None,
                },
            },
            *batch_fact["companies"][1:],
        ],
    }
    prior_calc = decimal_compute.evaluate_batch(
        expressions=[
            {"name": "prior_sum", "expr": "100 + 25.5", "round_digits": 2}
        ]
    )
    events = [
        _fake_event("inv_1", [("get_reported_financials", nvda_resp)]),
        _fake_event(
            "inv_2",
            [
                ("get_reported_financials", screen_resp),
                ("lookup_statutory_filing_facts", single_fact),
            ],
        ),
        _fake_event(
            "inv_2",
            [("lookup_statutory_filing_facts", batch_fact_with_none)],
            via_parts=True,
        ),
        _fake_event("inv_2", [("compute_decimal", prior_calc)]),
        # Error response must be ignored.
        _fake_event(
            "inv_2",
            [
                (
                    "get_reported_financials",
                    {"status": "error", "error_code": "invalid_input"},
                )
            ],
        ),
    ]

    # Nudge / follow-up invocation (inv_3) has no data-tool calls of its own: falls back to prior session events.
    index = decimal_compute.extract_turn_index(events, "inv_3")
    assert len(index["last_reported_tickers"]) == 20
    assert "JPM" in index["last_reported_tickers"]

    t0 = time.perf_counter()
    res = decimal_compute.evaluate_batch(
        expressions=[
            # All four fy formats on reported()
            {
                "name": "h08_int",
                "expr": "pct_change(reported('NVDA', 'revenue', 2026), reported('NVDA', 'revenue', 'FY2024')) * 100",
                "round_digits": 2,
                "unit": "%",
            },
            {
                "name": "h08_str_latest",
                "expr": "pct_change(reported('NVDA', 'revenue', 'latest'), reported('NVDA', 'revenue', '2024')) * 100",
                "round_digits": 2,
                "unit": "%",
            },
            # 20-company sparse median skipping JPM (which lacks operating_income / operating_margin_pct)
            {
                "name": "med_op_margin",
                "expr": "median(col('operating_margin_pct', skip_missing=True))",
                "round_digits": 2,
                "unit": "%",
            },
            # KeyedSeries ticker-aligned weighted average across sparse operating_margin_pct + full revenue
            {
                "name": "wavg_op_margin",
                "expr": "weighted_avg(col('operating_margin_pct', skip_missing=True), col('revenue'))",
                "round_digits": 2,
                "unit": "%",
            },
            # fact() single + batch
            {
                "name": "dal_rev",
                "expr": "fact('DAL', 'revenue_m') + fact('UAL', 'revenue_m')",
                "round_digits": 0,
            },
            # prev() from prior compute_decimal call
            {
                "name": "from_prev",
                "expr": "prev('prior_sum') * 2",
                "round_digits": 2,
            },
        ],
        turn_index=index,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["status"] == "ok", res
    assert elapsed_ms < 50.0
    assert res["results"]["h08_int"]["value"] == "254.45"
    assert res["results"]["h08_str_latest"]["value"] == "254.45"
    assert res["results"]["from_prev"]["value"] == "251.00"
    assert "JPM:operating_margin_pct:latest" in res["skipped_references"]
    assert "reported(NVDA,revenue,2026)" in res["resolved_inputs"]
    assert "reported(NVDA,revenue,2024)" in res["resolved_inputs"]
    assert "fact(DAL,revenue_m)" in res["resolved_inputs"]
    assert "fact(UAL,revenue_m)" in res["resolved_inputs"]
    assert "prev(prior_sum)" in res["resolved_inputs"]

    # Verify weighted_avg aligned by ticker (omitting JPM's revenue from denominator!)
    expected_num = Decimal("0")
    expected_den = Decimal("0")
    for comp in screen_resp["companies"]:
        fy0 = comp["fiscal_years"][0]
        om = fy0["computed"].get("operating_margin_pct")
        rev = (fy0["reported"].get("revenue") or {}).get("value")
        if om is not None and rev is not None:
            expected_num += Decimal(om) * Decimal(rev)
            expected_den += Decimal(rev)
    expected_wavg = str((expected_num / expected_den).quantize(Decimal("0.01")))
    assert res["results"]["wavg_op_margin"]["value"] == expected_wavg

    # Missing None metric in batch fact must fail with missing_reference.
    missing_fact = decimal_compute.evaluate_batch(
        expressions=[{"name": "bad", "expr": "fact('UAL', 'nullable_metric')"}],
        turn_index=index,
    )
    assert missing_fact["status"] == "error"
    assert missing_fact["error_code"] == "missing_reference"


def test_weighted_avg_mismatched_keyed_series_fails_when_skip_missing_false() -> (
    None
):
    resp = tools.call_tool(
        "get_reported_financials",
        {
            "tickers": ["AAPL", "MSFT", "DAL"],
            "fiscal_years": 1,
            "fields": ["revenue", "operating_margin_pct"],
        },
    )
    index = decimal_compute.extract_turn_index(
        [_fake_event("inv_1", [("get_reported_financials", resp)])], "inv_1"
    )
    res = decimal_compute.evaluate_batch(
        expressions=[
            {
                "name": "bad_align",
                "expr": "weighted_avg(col('operating_margin_pct', tickers=['AAPL', 'MSFT']), col('revenue', tickers=['AAPL', 'DAL']))",
            }
        ],
        turn_index=index,
    )
    assert res["status"] == "error"
    assert res["error_code"] == "missing_reference"
    assert res["expression_name"] == "bad_align"


def test_current_invocation_overrides_prior_invocation_in_turn_index() -> None:
    old_resp = {
        "status": "ok",
        "companies": [
            {
                "ticker": "NVDA",
                "fiscal_years": [
                    {
                        "fiscal_year": 2026,
                        "reported": {"revenue": {"value": "100"}},
                        "computed": {},
                    }
                ],
            }
        ],
    }
    new_resp = {
        "status": "ok",
        "companies": [
            {
                "ticker": "NVDA",
                "fiscal_years": [
                    {
                        "fiscal_year": 2026,
                        "reported": {"revenue": {"value": "200"}},
                        "computed": {},
                    }
                ],
            }
        ],
    }
    events = [
        _fake_event("inv_1", [("get_reported_financials", old_resp)]),
        _fake_event("inv_2", [("get_reported_financials", new_resp)]),
    ]
    index = decimal_compute.extract_turn_index(events, "inv_2")
    res = decimal_compute.evaluate_batch(
        expressions=[
            {"name": "rev", "expr": "reported('NVDA', 'revenue', 2026)"}
        ],
        turn_index=index,
    )
    assert res["status"] == "ok"
    assert res["results"]["rev"]["value"] == "200"


def test_resolved_inputs_truncation_cap() -> None:
    companies = [
        {
            "ticker": f"T{i:03d}",
            "fiscal_years": [
                {
                    "fiscal_year": 2026,
                    "reported": {
                        "revenue": {"value": str(i + 1)},
                        "net_income": {"value": str(i + 2)},
                    },
                    "computed": {},
                }
            ],
        }
        for i in range(150)
    ]
    index = decimal_compute.extract_turn_index(
        [
            _fake_event(
                "inv_1",
                [
                    (
                        "get_reported_financials",
                        {"status": "ok", "companies": companies},
                    )
                ],
            )
        ],
        "inv_1",
    )
    res = decimal_compute.evaluate_batch(
        expressions=[
            {"name": "r_sum", "expr": "sum(col('revenue'))"},
            {"name": "n_sum", "expr": "sum(col('net_income'))"},
        ],
        turn_index=index,
    )
    assert res["status"] == "ok", res
    assert len(res["resolved_inputs"]) == decimal_compute.MAX_RESOLVED_INPUTS
    assert res["resolved_inputs_truncated"] is True


# --------------------------------------------------------------------------- validation, errors, and DoS bounds


@pytest.mark.parametrize(
    ("expressions", "values", "expected_code"),
    [
        # Empty / oversized expressions
        ([], [], "invalid_input"),
        (
            [{"name": f"e{i}", "expr": "1"} for i in range(33)],
            [],
            "invalid_input",
        ),
        # Oversized values
        (
            [{"name": "a", "expr": "1"}],
            [{"name": f"v{i}", "value": "1"} for i in range(257)],
            "invalid_input",
        ),
        # ComputeValue XOR checks
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "", "series": []}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "1", "series": ["1"]}],
            "invalid_input",
        ),
        # Duplicate / colliding / invalid value names
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "1"}, {"name": "x", "value": "2"}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "sum", "value": "1"}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "1bad", "value": "1"}],
            "invalid_input",
        ),
        # Non-finite / oversized input strings / oversized series
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "NaN"}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "Infinity"}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "value": "9" * 65}],
            "invalid_input",
        ),
        (
            [{"name": "a", "expr": "1"}],
            [{"name": "x", "series": ["1"] * 257}],
            "invalid_input",
        ),
        # Expression name / length / round_digits validation
        ([{"name": "sum", "expr": "1"}], [], "invalid_expression"),
        (
            [{"name": "x", "expr": "1"}],
            [{"name": "x", "value": "1"}],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "1"}, {"name": "a", "expr": "2"}],
            [],
            "invalid_expression",
        ),
        ([{"name": "a", "expr": "1+" * 260 + "1"}], [], "invalid_expression"),
        (
            [{"name": "a", "expr": "1", "round_digits": 13}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "1", "round_digits": -7}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "1", "round_digits": True}],
            [],
            "invalid_expression",
        ),
        # AST node / depth / collection / forbidden syntax bounds
        (
            [{"name": "a", "expr": "+".join(["1"] * 70)}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "1 + (" * 16 + "1" + ")" * 16}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "abs(" * 18 + "1" + ")" * 18}],
            [],
            "invalid_expression",
        ),
        ([{"name": "a", "expr": "__import__('os')"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "exec('1')"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "(1).real"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "[1, 2][0]"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "10 // 3"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "10 % 3"}], [], "invalid_expression"),
        (
            [{"name": "a", "expr": "[x for x in [1, 2]]"}],
            [],
            "invalid_expression",
        ),
        ([{"name": "a", "expr": "sum(1, start=0)"}], [], "invalid_expression"),
        # bool / None / str rejected in arithmetic and math functions
        ([{"name": "a", "expr": "True + 1"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "None + 1"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "'123' + 1"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "round(1.5, True)"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "round(1.5, 13)"}], [], "invalid_expression"),
        # count scalar / empty sequence math
        ([{"name": "a", "expr": "count(5)"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "sum([])"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "median([])"}], [], "invalid_expression"),
        # Exponent and chained formatting DoS guards
        ([{"name": "a", "expr": "2 ** 101"}], [], "invalid_expression"),
        ([{"name": "a", "expr": "2 ** -101"}], [], "invalid_expression"),
        (
            [
                {"name": "a", "expr": "10 ** 100"},
                {"name": "b", "expr": "a * a"},
            ],
            [],
            "invalid_expression",
        ),
        (
            [
                {"name": "a", "expr": "10 ** -100"},
                {"name": "b", "expr": "a * a"},
            ],
            [],
            "invalid_expression",
        ),
        ([{"name": "a", "expr": "1e1000"}], [], "invalid_expression"),
        # cagr domain errors
        ([{"name": "a", "expr": "cagr(100, 0, 2)"}], [], "invalid_expression"),
        (
            [{"name": "a", "expr": "cagr(-10, 100, 2)"}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "cagr(120, 100, 0)"}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "cagr(120, 100, 101)"}],
            [],
            "invalid_expression",
        ),
        # Division by zero
        ([{"name": "a", "expr": "10 / 0"}], [], "division_by_zero"),
        ([{"name": "a", "expr": "pct_change(10, 0)"}], [], "division_by_zero"),
        ([{"name": "a", "expr": "ratio(10, 0)"}], [], "division_by_zero"),
        (
            [{"name": "a", "expr": "weighted_avg([1, 2], [1, -1])"}],
            [],
            "division_by_zero",
        ),
        # Missing references when turn_index is None
        (
            [{"name": "a", "expr": "reported('NVDA', 'revenue', 2026)"}],
            [],
            "missing_reference",
        ),
        ([{"name": "a", "expr": "col('revenue')"}], [], "missing_reference"),
        (
            [{"name": "a", "expr": "fact('DAL', 'revenue_m')"}],
            [],
            "missing_reference",
        ),
        ([{"name": "a", "expr": "prev('foo')"}], [], "missing_reference"),
        # Bad fy in selector -> invalid_expression
        (
            [{"name": "a", "expr": "reported('NVDA', 'revenue', True)"}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "reported('NVDA', 'revenue', 'bad_fy')"}],
            [],
            "invalid_expression",
        ),
        (
            [{"name": "a", "expr": "reported('NVDA', 'revenue', 1800)"}],
            [],
            "invalid_expression",
        ),
        # Non-scalar expression result
        ([{"name": "a", "expr": "[1, 2]"}], [], "invalid_expression"),
    ],
)
def test_validation_and_dos_bounds(
    expressions: list[dict[str, Any]],
    values: list[dict[str, Any]],
    expected_code: str,
) -> None:
    res = decimal_compute.evaluate_batch(expressions=expressions, values=values)
    assert res["status"] == "error", (
        f"Expected error {expected_code}, got {res}"
    )
    assert res["error_code"] == expected_code

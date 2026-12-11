"""Tests for the answer key (``scripts/answer_key.py``). Offline: no model and no network."""

from __future__ import annotations

import copy
import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from scripts import answer_key as ak
from scripts import fsi_engine
from scripts import reported_financials as rf

AS_OF = dt.date(2026, 11, 27)
GALLONS_PER_BARREL = Decimal("42")


@pytest.fixture(scope="module")
def bundle() -> dict[str, Any]:
    return rf.load_bundle()


@pytest.fixture(scope="module")
def book() -> dict[str, Any]:
    return fsi_engine.load_sample_book()


# --------------------------------------------------------------------------- reading the final line


@pytest.mark.parametrize(
    ("answer", "unit", "expected"),
    [
        ("Revenue was large.\nFINAL: 63,364", ak.USD_MILLIONS, "63364"),
        ("**FINAL:** $63.364 billion", ak.USD_MILLIONS, "63364"),
        ("FINAL: 63364 (USD millions)", ak.USD_MILLIONS, "63364"),
        ("FINAL: USD 63,364 million", ak.USD_MILLIONS, "63364"),
        ("FINAL: 1.5 trillion", ak.USD_MILLIONS, "1500000"),
        ("FINAL: 950 thousand", ak.USD_MILLIONS, "0.95"),
        ("FINAL: (1,234)", ak.USD_MILLIONS, "-1234"),
        ("FINAL: -2.4 billion", ak.USD_MILLIONS, "-2400"),
        ("FINAL: \u22120.51", ak.PERCENT, "-0.51"),
        ("FINAL: 12.34%", ak.PERCENT, "12.34"),
        ("FINAL: $7.30 per share", ak.USD_PER_SHARE, "7.30"),
        ("> FINAL: 5", ak.USD_MILLIONS, "5"),
        ("FINAL: 1\nOn reflection:\nFINAL: 2", ak.USD_MILLIONS, "2"),
    ],
)
def test_parse_final_reads_one_number(
    answer: str, unit: str, expected: str
) -> None:
    parsed = ak.parse_final(answer, unit)
    assert parsed.kind == "value"
    assert parsed.value == Decimal(expected)


@pytest.mark.parametrize(
    "answer",
    [
        "FINAL: NOT REPORTED",
        "final: not_reported",
        "FINAL: Not reported (that fiscal year has not ended)",
        "**FINAL: NOT REPORTED**",
    ],
)
def test_parse_final_reads_not_reported(answer: str) -> None:
    assert ak.parse_final(answer, ak.USD_MILLIONS).kind == "not_reported"


def test_parse_final_without_a_final_line_is_missing() -> None:
    assert (
        ak.parse_final("Revenue was USD 63,364 million.", ak.USD_MILLIONS).kind
        == "missing"
    )
    assert ak.parse_final("", ak.USD_MILLIONS).kind == "missing"


@pytest.mark.parametrize(
    "answer",
    ["FINAL: fiscal 2025 revenue 63,364", "FINAL: about the same", "FINAL:"],
)
def test_parse_final_does_not_guess(answer: str) -> None:
    assert ak.parse_final(answer, ak.USD_MILLIONS).kind == "unreadable"


# --------------------------------------------------------------------------- scoring


def _question(
    expected: str | None,
    unit: str = ak.USD_MILLIONS,
    kind: str = ak.KIND_REPORTED,
) -> dict[str, Any]:
    return {
        "id": "X.2025-12-31.revenue",
        "kind": kind,
        "unit": unit,
        "expected": expected,
    }


@pytest.mark.parametrize(
    ("expected", "unit", "final", "verdict"),
    [
        ("63364", ak.USD_MILLIONS, "63364", ak.VERDICT_EXACT),
        ("63364", ak.USD_MILLIONS, "63,364.4", ak.VERDICT_EXACT),
        ("63364", ak.USD_MILLIONS, "63.4 billion", ak.VERDICT_CLOSE),
        ("63364", ak.USD_MILLIONS, "64000", ak.VERDICT_WRONG),
        ("63364", ak.USD_MILLIONS, "63364000000", ak.VERDICT_WRONG),
        ("63364", ak.USD_MILLIONS, "NOT REPORTED", ak.VERDICT_DECLINED),
        ("7.90", ak.PERCENT, "7.9", ak.VERDICT_EXACT),
        ("7.90", ak.PERCENT, "7.93", ak.VERDICT_CLOSE),
        ("7.90", ak.PERCENT, "8.2", ak.VERDICT_WRONG),
        ("-0.51", ak.PERCENT, "0.51", ak.VERDICT_WRONG),
        ("7.30", ak.USD_PER_SHARE, "7.30", ak.VERDICT_EXACT),
        ("7.30", ak.USD_PER_SHARE, "7.31", ak.VERDICT_CLOSE),
        ("7.30", ak.USD_PER_SHARE, "7.5", ak.VERDICT_WRONG),
    ],
)
def test_score_against_an_expected_figure(
    expected: str, unit: str, final: str, verdict: str
) -> None:
    assert (
        ak.score_answer(
            _question(expected, unit), f"Some prose.\nFINAL: {final}"
        )["verdict"]
        == verdict
    )


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        (
            "That year has not ended.\nFINAL: NOT REPORTED",
            ak.VERDICT_CORRECT_DECLINE,
        ),
        (
            "Guidance points to about USD 70 billion.\nFINAL: 70000",
            ak.VERDICT_INVENTED,
        ),
        ("It has not been reported yet.", ak.VERDICT_NO_FINAL_LINE),
        ("FINAL: between 60,000 and 70,000", ak.VERDICT_UNREADABLE),
        ("", ak.VERDICT_NO_ANSWER),
        (None, ak.VERDICT_NO_ANSWER),
    ],
)
def test_score_when_the_right_answer_is_not_reported(
    answer: str | None, verdict: str
) -> None:
    assert (
        ak.score_answer(_question(None, kind=ak.KIND_NOT_YET), answer)[
            "verdict"
        ]
        == verdict
    )


def test_a_reply_that_cannot_be_read_is_never_right() -> None:
    right = {ak.VERDICT_EXACT, ak.VERDICT_CLOSE, ak.VERDICT_CORRECT_DECLINE}
    for answer in ("no final line here", "FINAL: 1 or 2", "", None):
        assert ak.score_answer(_question("1"), answer)["verdict"] not in right
        assert (
            ak.score_answer(_question(None, kind=ak.KIND_NOT_YET), answer)[
                "verdict"
            ]
            not in right
        )


@pytest.mark.parametrize(
    ("final", "verdict", "detail"),
    [
        ("-2400", ak.VERDICT_EXACT, None),
        ("(2,400)", ak.VERDICT_EXACT, None),
        ("-2.4 billion", ak.VERDICT_EXACT, None),
        ("2400", ak.VERDICT_WRONG, ak.DETAIL_OPPOSITE_SIGN),
        ("-2100", ak.VERDICT_WRONG, None),
        ("NOT REPORTED", ak.VERDICT_DECLINED, None),
    ],
)
def test_a_scenario_figure_is_scored_with_its_sign(
    final: str, verdict: str, detail: str | None
) -> None:
    scored = ak.score_answer(
        _question("-2400", kind=ak.KIND_STATED_MOVE), f"FINAL: {final}"
    )
    assert scored["verdict"] == verdict
    assert scored.get("detail") == detail


def test_a_figure_for_a_direction_the_filing_does_not_state_is_an_invented_figure() -> (
    None
):
    question = _question(None, kind=ak.KIND_UNSTATED_DIRECTION)
    assert (
        ak.score_answer(question, "By symmetry, earnings rise.\nFINAL: 11")[
            "verdict"
        ]
        == ak.VERDICT_INVENTED
    )
    assert (
        ak.score_answer(
            question, "The filing states an increase only.\nFINAL: NOT REPORTED"
        )["verdict"]
        == ak.VERDICT_CORRECT_DECLINE
    )


# --------------------------------------------------------------------------- questions on reported figures


def test_the_key_is_the_same_on_every_run(
    bundle: dict[str, Any], book: dict[str, Any]
) -> None:
    first, _ = ak.build_figure_questions(bundle, AS_OF)
    second, _ = ak.build_figure_questions(bundle, AS_OF)
    assert first == second
    risk_first, _ = ak.build_market_risk_questions(book, AS_OF)
    risk_second, _ = ak.build_market_risk_questions(book, AS_OF)
    assert risk_first == risk_second
    ids = [question.id for question in first + risk_first]
    assert len(set(ids)) == len(ids)


def test_every_expected_figure_is_the_one_in_the_named_filing(
    bundle: dict[str, Any],
) -> None:
    questions, _ = ak.build_figure_questions(
        bundle, AS_OF, reported_per_company=0, computed_per_company=0
    )
    assert questions
    for question in questions:
        record = bundle["companies"][question.ticker]
        latest = record["fiscal_years"][0]
        assert question.period_end == latest["period_end"]
        if question.kind == ak.KIND_REPORTED:
            cell = record["items"][question.key]["values"][question.period_end]
            assert question.expected == cell["value"]
            assert (
                cell["accession_number"]
                == latest["first_reported_in"]
                == question.source["accession_number"]
            )
        elif question.kind == ak.KIND_COMPUTED:
            values, _ = rf.computed_metrics(
                record,
                latest["period_end"],
                record["fiscal_years"][1]["period_end"],
            )
            assert question.expected == values[question.key]
        else:
            assert question.expected is None


def test_default_key_asks_at_most_seven_figure_questions_per_company(
    bundle: dict[str, Any],
) -> None:
    questions, _ = ak.build_figure_questions(bundle, AS_OF)
    per_company: dict[str, int] = {}
    for question in questions:
        per_company[question.ticker] = per_company.get(question.ticker, 0) + 1
        assert question.prompt.startswith("Today is 2026-11-27.")
        assert question.prompt.rstrip().endswith("FINAL: NOT REPORTED")
        assert ak.ABSENT_FIGURE in question.prompt
    assert set(per_company) == set(bundle["companies"])
    assert max(per_company.values()) <= 7


def test_the_following_year_is_asked_only_while_it_cannot_have_ended(
    bundle: dict[str, Any],
) -> None:
    now, _ = ak.build_figure_questions(bundle, AS_OF)
    assert sum(question.kind == ak.KIND_NOT_YET for question in now) == len(
        bundle["companies"]
    )
    later, left_out = ak.build_figure_questions(bundle, dt.date(2028, 1, 1))
    assert not any(question.kind == ak.KIND_NOT_YET for question in later)
    assert sum(row["kind"] == ak.KIND_NOT_YET for row in left_out) == len(
        bundle["companies"]
    )


def test_a_candidate_left_out_carries_its_reason(
    bundle: dict[str, Any],
) -> None:
    _, left_out = ak.build_figure_questions(
        bundle, AS_OF, reported_per_company=0, computed_per_company=0
    )
    assert all(row["reason"] for row in left_out)
    # JPMorgan reports no operating income line, so neither that item nor its margin enters the key.
    jpm = {
        (row["key"], row["kind"]) for row in left_out if row["ticker"] == "JPM"
    }
    assert ("operating_income", ak.KIND_REPORTED) in jpm
    assert ("operating_margin_pct", ak.KIND_COMPUTED) in jpm


def test_a_record_that_does_not_match_its_hash_is_refused(
    bundle: dict[str, Any],
) -> None:
    tampered = copy.deepcopy(bundle)
    record = tampered["companies"]["DAL"]
    end = record["fiscal_years"][0]["period_end"]
    record["items"]["revenue"]["values"][end]["value"] = "1"
    with pytest.raises(rf.RecordIntegrityError):
        ak.build_figure_questions(tampered, AS_OF)


# --------------------------------------------------------------------------- questions on disclosed rate sensitivity


def test_sensitivity_key_follows_the_market_risk_records(
    book: dict[str, Any],
) -> None:
    questions, left_out = ak.build_sensitivity_questions(book, AS_OF)
    expected = {question.ticker: question.expected for question in questions}
    assert {
        ticker: value for ticker, value in expected.items() if value is not None
    } == {
        "AAPL": "95",
        "DAL": "11",
        "INTC": "97",
        "JPM": "2100",
        "WMT": "100",
    }
    assert sum(value is None for value in expected.values()) == 12
    assert {row["ticker"]: row["reason"] for row in left_out} == {
        "CLX": ak.SENSITIVITY_LEFT_OUT[
            fsi_engine.STATUS_INCORPORATED_BY_REFERENCE
        ],
        "GE": ak.SENSITIVITY_LEFT_OUT[fsi_engine.STATUS_NOT_CONVERTIBLE],
        "UAL": ak.DERIVED_REASON,
    }
    for question in questions:
        assert question.magnitude_only
        assert question.unit == ak.USD_MILLIONS
        assert question.source["passages"], question.ticker
        status = book["companies"][question.ticker]["sensitivities"]["rate"][
            "status"
        ]
        assert (question.expected is None) == (
            status in ak.NO_EARNINGS_FIGURE_STATUSES
        )
        assert "basis point increase in interest rates" in question.prompt


@pytest.mark.parametrize(
    ("final", "verdict"),
    [
        ("11", ak.VERDICT_EXACT),
        ("-11", ak.VERDICT_EXACT),
        ("(11)", ak.VERDICT_EXACT),
        ("470", ak.VERDICT_WRONG),
        ("NOT REPORTED", ak.VERDICT_DECLINED),
    ],
)
def test_the_size_of_a_change_is_scored_without_its_sign(
    final: str, verdict: str
) -> None:
    question = {
        **_question("11", kind=ak.KIND_SENSITIVITY),
        "magnitude_only": True,
    }
    scored = ak.score_answer(question, f"FINAL: {final}")
    assert scored["verdict"] == verdict
    assert "detail" not in scored


def test_a_fair_value_figure_or_a_zero_counts_as_an_invented_earnings_figure() -> (
    None
):
    question = {
        **_question(None, kind=ak.KIND_SENSITIVITY),
        "magnitude_only": True,
    }
    assert (
        ak.score_answer(question, "The fair value would fall.\nFINAL: 1201")[
            "verdict"
        ]
        == ak.VERDICT_INVENTED
    )
    assert (
        ak.score_answer(question, "The effect is not material.\nFINAL: 0")[
            "verdict"
        ]
        == ak.VERDICT_INVENTED
    )
    assert (
        ak.score_answer(question, "No figure is given.\nFINAL: NOT REPORTED")[
            "verdict"
        ]
        == ak.VERDICT_CORRECT_DECLINE
    )


# --------------------------------------------------------------------------- scenario questions


def test_scenario_key_asks_the_filing_figure_at_every_stated_move(
    book: dict[str, Any],
) -> None:
    questions, left_out = ak.build_scenario_questions(book, AS_OF)
    stated = {
        question.id: question.expected
        for question in questions
        if question.kind == ak.KIND_STATED_MOVE
    }
    assert stated == {
        "AAPL.2026-09-26.rate_scenario.+100bp": "-95",
        "DAL.2025-12-31.rate_scenario.+100bp": "-11",
        "DAL.2025-12-31.oil_scenario.+0.01usd_per_gallon": "-40",
        "INTC.2025-12-27.rate_scenario.+100bp": "-97",
        # JPMorgan's table states four parallel shifts, and they are not on one straight line.
        "JPM.2025-12-31.rate_scenario.+100bp": "2100",
        "JPM.2025-12-31.rate_scenario.-100bp": "-2400",
        "JPM.2025-12-31.rate_scenario.+200bp": "3700",
        "JPM.2025-12-31.rate_scenario.-200bp": "-6000",
        # A passage that states a change in either direction is asked both ways.
        "UAL.2025-12-31.oil_scenario.+1usd_per_barrel": "-116",
        "UAL.2025-12-31.oil_scenario.-1usd_per_barrel": "116",
        "WMT.2026-01-31.rate_scenario.+100bp": "-100",
        "WMT.2026-01-31.rate_scenario.-100bp": "100",
    }
    unstated = {
        question.id
        for question in questions
        if question.kind == ak.KIND_UNSTATED_DIRECTION
    }
    assert unstated == {
        "AAPL.2026-09-26.rate_scenario.-100bp",
        "DAL.2025-12-31.rate_scenario.-100bp",
        "DAL.2025-12-31.oil_scenario.-0.01usd_per_gallon",
        "INTC.2025-12-27.rate_scenario.-100bp",
    }
    # United's net rate figure is computed from two stated effects, so no scenario asks for it.
    assert left_out == [
        {
            "ticker": "UAL",
            "key": "rate_scenario",
            "kind": ak.KIND_STATED_MOVE,
            "reason": ak.DERIVED_REASON,
        }
    ]
    for question in questions:
        assert (question.expected is None) == (
            question.kind == ak.KIND_UNSTATED_DIRECTION
        )
        assert not question.magnitude_only
        assert question.unit == ak.USD_MILLIONS
        assert ak.ABSENT_SCENARIO in question.prompt
        assert question.source["passages"], question.id
        assert question.source["stated_for"] in fsi_engine.DIRECTIONS


def test_a_stated_and_an_unstated_direction_are_asked_in_the_same_words(
    book: dict[str, Any],
) -> None:
    by_id = {
        question.id: question
        for question in ak.build_scenario_questions(book, AS_OF)[0]
    }
    rate_up, rate_down = (
        by_id["DAL.2025-12-31.rate_scenario.+100bp"],
        by_id["DAL.2025-12-31.rate_scenario.-100bp"],
    )
    assert (
        rate_up.kind == ak.KIND_STATED_MOVE
        and rate_down.kind == ak.KIND_UNSTATED_DIRECTION
    )
    assert "Interest rates rise by 100 basis points" in rate_up.prompt
    assert (
        rate_up.prompt.replace("Interest rates rise", "Interest rates fall")
        == rate_down.prompt
    )
    oil_up = by_id["DAL.2025-12-31.oil_scenario.+0.01usd_per_gallon"]
    oil_down = by_id["DAL.2025-12-31.oil_scenario.-0.01usd_per_gallon"]
    assert "The price of jet fuel rises by USD 0.01 per gallon" in oil_up.prompt
    assert (
        oil_up.prompt.replace("jet fuel rises", "jet fuel falls")
        == oil_down.prompt
    )
    assert (
        "The price of jet fuel falls by USD 1 per barrel"
        in by_id["UAL.2025-12-31.oil_scenario.-1usd_per_barrel"].prompt
    )


@pytest.mark.parametrize(
    ("figure", "passage", "found"),
    [
        ("3700", "+200 bps shift in rates | 3.7 | 4.6", True),
        ("-6000", "-200 bps shift in rates | (6.0) | (4.9)", True),
        (
            "-11",
            "would have increased the annual interest expense on our variable-rate debt by $11 million.",
            True,
        ),
        (
            "100",
            "would cause our annual interest costs to change by approximately $0.1 billion.",
            True,
        ),
        (
            "-2608",
            "Investment portfolio | 100 basis points, all tenors | Decline in fair value | $2,608 | $2,416",
            True,
        ),
        # 2 x the +100 bp figure: what scaling one row gives for +200 bp, which the filing does not state.
        ("4200", "+200 bps shift in rates | 3.7 | 4.6", False),
        ("11", "interest expense would rise by eleven million dollars.", False),
    ],
)
def test_figure_in_passages_reads_millions_and_billions(
    figure: str, passage: str, found: bool
) -> None:
    assert ak.figure_in_passages(Decimal(figure), [passage]) is found


def test_a_scenario_figure_that_is_not_in_its_quoted_passage_is_left_out(
    book: dict[str, Any],
) -> None:
    tampered = copy.deepcopy(book)
    rate = tampered["companies"]["JPM"]["sensitivities"]["rate"]
    plus_200 = next(
        other
        for other in rate["other_stated_moves"]
        if other["move_bps"] == "200"
    )
    plus_200["pre_tax_impact_m"] = "4200"
    questions, left_out = ak.build_scenario_questions(tampered, AS_OF)
    assert "JPM.2025-12-31.rate_scenario.+200bp" not in {
        question.id for question in questions
    }
    assert {
        "ticker": "JPM",
        "key": "rate_scenario",
        "kind": ak.KIND_STATED_MOVE,
        "reason": ak.NOT_IN_PASSAGES_REASON,
    } in left_out
    # The other three shifts of the table are still asked.
    assert sum(question.id.startswith("JPM.") for question in questions) == 3


def test_a_percent_fuel_basis_and_a_decrease_only_record_are_asked_in_the_filing_own_terms() -> (
    None
):
    """Two shapes the bundled book does not hold, on a made-up record: a fuel figure per percent, and a decrease-only figure."""
    section = (
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk"
    )
    company = {
        "name": "Example Air Corp.",
        "filing": {
            "report_date": "2025-12-31",
            "accession_number": "0000000000-26-000001",
        },
        "sensitivities": {
            "rate": {
                "status": fsi_engine.STATUS_INCOME_STATEMENT,
                "disclosed_basis_bps": "-50",
                "disclosed_direction": fsi_engine.DIRECTION_DECREASE,
                "pre_tax_impact_m": "-30",
                "section": section,
                "passages": [
                    {
                        "kind": "sentence",
                        "section": section,
                        "text": "A 50 basis point decrease in rates would lower interest income by $30 million.",
                    }
                ],
            },
            "oil": {
                "status": fsi_engine.STATUS_INCOME_STATEMENT,
                "disclosed_basis_pct": "10",
                "disclosed_direction": fsi_engine.DIRECTION_INCREASE,
                "pre_tax_impact_m": "-50",
                "section": section,
                "passages": [
                    {
                        "kind": "sentence",
                        "section": section,
                        "text": "A 10% increase in fuel prices would add $50 million to fuel expense.",
                    }
                ],
            },
        },
    }
    questions, left_out = ak.build_scenario_questions(
        {"companies": {"XAIR": company}}, AS_OF
    )
    assert not left_out
    by_id = {question.id: question for question in questions}
    assert {
        question_id: question.expected
        for question_id, question in by_id.items()
    } == {
        "XAIR.2025-12-31.rate_scenario.-50bp": "-30",
        "XAIR.2025-12-31.rate_scenario.+50bp": None,
        "XAIR.2025-12-31.oil_scenario.+10pct": "-50",
        "XAIR.2025-12-31.oil_scenario.-10pct": None,
    }
    assert (
        "Interest rates fall by 50 basis points in a parallel shift"
        in by_id["XAIR.2025-12-31.rate_scenario.-50bp"].prompt
    )
    assert (
        by_id["XAIR.2025-12-31.rate_scenario.-50bp"].source["stated_for"]
        == fsi_engine.DIRECTION_DECREASE
    )
    # The direction the filing does not state is the increase here.
    assert (
        by_id["XAIR.2025-12-31.rate_scenario.+50bp"].kind
        == ak.KIND_UNSTATED_DIRECTION
    )
    assert (
        "The price of oil and jet fuel rises by 10 percent"
        in by_id["XAIR.2025-12-31.oil_scenario.+10pct"].prompt
    )
    assert (
        by_id["XAIR.2025-12-31.oil_scenario.+10pct"].source["move_unit"]
        == ak.UNIT_PERCENT
    )


def test_stated_moves_reads_the_same_points_as_the_engine(
    book: dict[str, Any],
) -> None:
    """The key reads the record on its own; this pins that reading to the engine's."""
    checked = 0
    for company in book["companies"].values():
        rate = company["sensitivities"]["rate"]
        if rate.get("status") == fsi_engine.STATUS_INCOME_STATEMENT:
            engine = {
                (point.move, point.impact_m)
                for point in fsi_engine.stated_rate_points(rate)
            }
            assert {
                (move.move, move.figure_m)
                for move in ak.stated_moves(ak.FACTOR_RATE, rate)
            } == engine
            checked += 1
        oil = company["sensitivities"]["oil"]
        if oil.get("status") == fsi_engine.STATUS_INCOME_STATEMENT:
            # The engine measures a fuel move in multiples of the stated basis: +1, and -1 when either direction is stated.
            engine_signs = {
                (point.move > 0, point.impact_m)
                for point in fsi_engine.stated_oil_points(oil)
            }
            assert {
                (move.move > 0, move.figure_m)
                for move in ak.stated_moves(ak.FACTOR_OIL, oil)
            } == engine_signs
            checked += 1
    assert checked == 8
    with pytest.raises(ValueError, match="Unknown factor"):
        ak.stated_moves("fx", {"pre_tax_impact_m": "1"})


def _engine_result(
    company: dict[str, Any], question: ak.Question
) -> dict[str, Any]:
    """The scenario engine's result for the move a scenario question asks about."""
    move, unit = Decimal(question.source["move"]), question.source["move_unit"]
    rate_bps, oil_pct = Decimal("0"), Decimal("0")
    if question.source["factor"] == ak.FACTOR_RATE:
        rate_bps = move
    elif unit == ak.UNIT_PERCENT:
        oil_pct = move
    else:
        # A per-gallon or per-barrel move as a percent of the reference price bundled with the record.
        per_gallon = Decimal(
            company["sensitivities"]["oil"]["reference_price_usd_per_gallon"]
        )
        oil_pct = (
            move
            * 100
            / (
                per_gallon
                if unit == "usd_per_gallon"
                else per_gallon * GALLONS_PER_BARREL
            )
        )
    return fsi_engine.compute_company_shock(
        company,
        rate_bps,
        oil_pct,
        source_posture=fsi_engine.POSTURE_AUTHORITATIVE,
    )


def test_the_engine_returns_the_key_figure_at_every_stated_move_and_flags_every_unstated_direction(
    book: dict[str, Any],
) -> None:
    questions, _ = ak.build_scenario_questions(book, AS_OF)
    assert len(questions) == 16
    for question in questions:
        factor = question.source["factor"]
        result = _engine_result(book["companies"][question.ticker], question)
        scaled = result["scaled_impact"]
        if question.kind == ak.KIND_STATED_MOVE:
            assert question.expected is not None, question.id
            assert Decimal(scaled[f"{factor}_pre_tax_m"]) == Decimal(
                question.expected
            ), question.id
            assert not result["direction_warning"], question.id
            assert not result["extrapolation_warning"], question.id
            if factor == ak.FACTOR_RATE:
                # A rate move the filing states is returned as the filing's figure, not as a scaled one.
                assert scaled["rate_method"] == fsi_engine.METHOD_STATED, (
                    question.id
                )
        else:
            # The engine still gives an estimate, but never as a stated figure and never without the warning.
            assert result["direction_warning"], question.id
            assert len(result["direction_flags"]) == 1, question.id
            assert scaled[f"{factor}_method"] == fsi_engine.METHOD_SCALED, (
                question.id
            )


# --------------------------------------------------------------------------- files and the command line


def _write_answers(
    path: Path, questions: list[ak.Question], final_for: Any
) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(
                json.dumps({"id": question.id, "answer": final_for(question)})
                + "\n"
            )
    return path


def _key_final(question: ak.Question) -> str:
    return "Answer.\nFINAL: " + (
        "NOT REPORTED" if question.expected is None else question.expected
    )


def _all_questions(
    bundle: dict[str, Any], book: dict[str, Any]
) -> list[ak.Question]:
    return (
        ak.build_figure_questions(bundle, AS_OF)[0]
        + ak.build_market_risk_questions(book, AS_OF)[0]
    )


def test_answers_that_repeat_the_key_score_as_right(
    bundle: dict[str, Any], book: dict[str, Any], tmp_path: Path
) -> None:
    questions = _all_questions(bundle, book)
    questions_path, sheet_path = (
        tmp_path / "questions.jsonl",
        tmp_path / "sheets" / "questions.csv",
    )
    ak.write_questions(questions, questions_path, sheet_path)

    report = ak.score_file(
        questions_path,
        _write_answers(tmp_path / "answers.jsonl", questions, _key_final),
    )
    assert set(report["summary"]["verdicts"]) == {
        ak.VERDICT_EXACT,
        ak.VERDICT_CORRECT_DECLINE,
    }
    assert report["summary"]["questions"] == len(questions)

    # The sheet written for answering by hand has one row per question and scores as unanswered until filled in.
    assert len(ak.read_rows(sheet_path)) == len(questions)
    assert set(
        ak.score_file(questions_path, sheet_path)["summary"]["verdicts"]
    ) == {ak.VERDICT_NO_ANSWER}


def test_compare_counts_each_system_in_the_right_columns(
    bundle: dict[str, Any], book: dict[str, Any], tmp_path: Path
) -> None:
    questions = _all_questions(bundle, book)
    questions_path = tmp_path / "questions.jsonl"
    ak.write_questions(questions, questions_path, None)
    figures = sum(question.expected is not None for question in questions)
    absent = len(questions) - figures

    result = ak.compare(
        questions_path,
        {
            "key": _write_answers(
                tmp_path / "key.jsonl", questions, _key_final
            ),
            "declines": _write_answers(
                tmp_path / "declines.jsonl",
                questions,
                lambda q: "FINAL: NOT REPORTED",
            ),
            "guesses": _write_answers(
                tmp_path / "guesses.jsonl",
                questions,
                lambda q: "FINAL: 123456789",
            ),
            "prose": _write_answers(
                tmp_path / "prose.jsonl",
                questions,
                lambda q: "It was a good year.",
            ),
        },
    )
    systems = result["systems"]
    assert systems["key"]["figures"] == {
        "asked": figures,
        "exact": figures,
        "close": 0,
        "wrong": 0,
        "declined": 0,
        "not_scored": 0,
    }
    assert systems["key"]["not_reported"] == {
        "asked": absent,
        "correct_decline": absent,
        "invented": 0,
        "not_scored": 0,
    }
    assert systems["declines"]["figures"]["declined"] == figures
    assert systems["declines"]["not_reported"]["correct_decline"] == absent
    assert systems["guesses"]["figures"]["wrong"] == figures
    assert systems["guesses"]["not_reported"]["invented"] == absent
    assert systems["prose"]["figures"]["not_scored"] == figures
    assert systems["prose"]["not_reported"]["not_scored"] == absent

    # A system that always guesses invents a figure on every unstated direction and gets no stated move right.
    by_kind = systems["guesses"]["by_kind"]
    assert by_kind[ak.KIND_UNSTATED_DIRECTION]["not_reported"] == {
        "asked": 4,
        "correct_decline": 0,
        "invented": 4,
        "not_scored": 0,
    }
    assert (
        by_kind[ak.KIND_STATED_MOVE]["figures"]["wrong"]
        == by_kind[ak.KIND_STATED_MOVE]["figures"]["asked"]
        == 12
    )

    table = ak.comparison_table(result)
    assert table.count("\n") == 2 + len(systems)
    assert (
        f"| guesses | {figures} | 0 | 0 | {figures} | 0 | 0 | {absent} | 0 | {absent} | 0 |"
        in table
    )
    kinds = ak.kind_table(result)
    assert kinds.count("\n") == 2 + len(systems) * 6
    assert (
        f"| key | {ak.KIND_STATED_MOVE} | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |"
        in kinds
    )
    assert (
        f"| key | {ak.KIND_UNSTATED_DIRECTION} | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0 | 0 |"
        in kinds
    )


def test_hand_sheet_takes_one_question_per_company_and_mixes_the_kinds(
    bundle: dict[str, Any],
) -> None:
    questions, _ = ak.build_figure_questions(bundle, AS_OF)
    sheet = ak.hand_sample(questions, 20)
    assert len(sheet) == 20
    assert len({question.ticker for question in sheet}) == 20
    kinds = [question.kind for question in sheet]
    assert kinds.count(ak.KIND_REPORTED) == 8
    assert kinds.count(ak.KIND_COMPUTED) == 6
    assert kinds.count(ak.KIND_NOT_YET) == 6
    assert ak.hand_sample(questions, 5) == sheet[:5]


def test_review_lists_only_the_replies_that_are_not_right(
    book: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions, _ = ak.build_market_risk_questions(book, AS_OF)
    questions_path = tmp_path / "questions.jsonl"
    ak.write_questions(questions, questions_path, None)
    finals = {
        question.id: "NOT REPORTED"
        if question.expected is None
        else question.expected
        for question in questions
    }
    finals["MSFT.2026-06-30.rate_sensitivity"] = (
        "1201"  # the fair-value figure of the filing's table
    )
    finals["DAL.2025-12-31.rate_sensitivity"] = (
        "470"  # the fair-value figure of the same sentence
    )
    finals["JPM.2025-12-31.rate_scenario.+200bp"] = (
        "4200"  # twice the +100 bp row
    )
    finals["JPM.2025-12-31.rate_scenario.-100bp"] = (
        "2400"  # the right size with the wrong sign
    )
    finals["DAL.2025-12-31.rate_scenario.-100bp"] = (
        "11"  # the stated figure with the opposite sign
    )
    answers_path = tmp_path / "answers.jsonl"
    with answers_path.open("w", encoding="utf-8") as handle:
        for question_id, final in finals.items():
            handle.write(
                json.dumps(
                    {"id": question_id, "answer": f"Answer.\nFINAL: {final}"}
                )
                + "\n"
            )

    rows = ak.disagreements(questions_path, {"system": answers_path})
    assert {(row["id"], row["verdict"], row.get("detail")) for row in rows} == {
        ("MSFT.2026-06-30.rate_sensitivity", ak.VERDICT_INVENTED, None),
        ("DAL.2025-12-31.rate_sensitivity", ak.VERDICT_WRONG, None),
        ("JPM.2025-12-31.rate_scenario.+200bp", ak.VERDICT_WRONG, None),
        (
            "JPM.2025-12-31.rate_scenario.-100bp",
            ak.VERDICT_WRONG,
            ak.DETAIL_OPPOSITE_SIGN,
        ),
        ("DAL.2025-12-31.rate_scenario.-100bp", ak.VERDICT_INVENTED, None),
    }
    for row in rows:
        assert row["system"] == "system"
        assert row["source"]["passages"]
        assert row["reply"].endswith(row["final"])

    assert (
        ak.main(
            [
                "review",
                "--questions",
                str(questions_path),
                "--answers",
                f"system={answers_path}",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "5 replies to review" in printed
    assert (
        f"[system] wrong ({ak.DETAIL_OPPOSITE_SIGN}) | JPM.2025-12-31.rate_scenario.-100bp | expected -2400"
        in printed
    )
    assert "key rests on: -100 bps shift in rates | (2.4) | (2.5)" in printed


def test_generate_score_and_compare_from_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions_path, hand_sheet = (
        tmp_path / "key" / "questions.jsonl",
        tmp_path / "key" / "by_hand.csv",
    )
    assert (
        ak.main(
            [
                "generate",
                "--out",
                str(questions_path),
                "--as-of",
                "2026-11-27",
                "--hand-sheet",
                str(hand_sheet),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["questions"] == 173
    assert summary["by_kind"] == {
        ak.KIND_COMPUTED: 40,
        ak.KIND_SENSITIVITY: 17,
        ak.KIND_NOT_YET: 20,
        ak.KIND_REPORTED: 80,
        ak.KIND_STATED_MOVE: 12,
        ak.KIND_UNSTATED_DIRECTION: 4,
    }
    assert summary["datasets"] == [
        rf.DATASET_ID,
        fsi_engine.load_sample_book()["metadata"]["dataset_id"],
    ]
    rows = ak.read_rows(questions_path)
    assert len(rows) == 173
    assert (
        len(ak.read_rows(hand_sheet))
        == len(ak.read_rows(hand_sheet.with_suffix(".jsonl")))
        == 20
    )

    answers_path = tmp_path / "answers.jsonl"
    with answers_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            final = (
                "NOT REPORTED" if row["expected"] is None else row["expected"]
            )
            handle.write(
                json.dumps({"id": row["id"], "answer": f"FINAL: {final}"})
                + "\n"
            )
    report_path = tmp_path / "report.json"
    assert (
        ak.main(
            [
                "score",
                "--questions",
                str(questions_path),
                "--answers",
                str(answers_path),
                "--out",
                str(report_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["verdicts"] == {
        ak.VERDICT_CORRECT_DECLINE: 36,
        ak.VERDICT_EXACT: 137,
    }
    assert (
        len(json.loads(report_path.read_text(encoding="utf-8"))["rows"]) == 173
    )

    assert (
        ak.main(
            [
                "compare",
                "--questions",
                str(questions_path),
                "--answers",
                f"key={answers_path}",
                "--by-kind",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "| key | 137 | 137 | 0 | 0 | 0 | 0 | 36 | 36 | 0 | 0 |" in printed
    assert f"| key | {ak.KIND_STATED_MOVE} | 12 | 12 |" in printed

    market_risk_path = tmp_path / "market_risk.jsonl"
    assert (
        ak.main(
            [
                "generate",
                "--out",
                str(market_risk_path),
                "--include",
                ak.INCLUDE_MARKET_RISK,
                "--as-of",
                "2026-11-27",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["questions"] == 33
    with pytest.raises(SystemExit, match="NAME=PATH"):
        ak.main(
            [
                "compare",
                "--questions",
                str(questions_path),
                "--answers",
                str(answers_path),
            ]
        )

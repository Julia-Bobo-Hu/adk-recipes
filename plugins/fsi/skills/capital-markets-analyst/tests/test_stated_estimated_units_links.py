"""Tests for three practices of the scenario tools.

1. A book total is given in two parts: figures the filings state for exactly the scenario move, and
   figures the tool estimated. The parts add up to the aggregate as shown.
2. The unit of a pasted amount (thousands, millions, billions) is converted in ``Decimal`` code, not
   by the model.
3. A citation carries the address of its filing on SEC EDGAR when the dataset records one, and no
   address is ever constructed for a dataset that does not.
"""

from __future__ import annotations

import copy
import sys
from decimal import Decimal
from pathlib import Path

import pytest

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import agent, fsi_engine, tools  # noqa: E402

SCENARIOS = [
    ("100", "0"),
    ("50", "0"),
    ("25", "10"),
    ("-50", "0"),
    ("-100", "-20"),
    ("250", "25"),
    ("0", "0"),
]
PASTED = {
    "disclosed_basis": "100",
    "scenario_shock": "50",
    "effective_tax_rate": "0.214",
    "diluted_shares_m": "2845",
}


def _books() -> list[str]:
    return sorted(fsi_engine.load_sample_book()["books"])


# ---------------------------------------------------------------- stated and estimated parts of a total


@pytest.mark.parametrize("rate_bps,oil_pct", SCENARIOS)
def test_the_two_parts_of_a_book_total_add_up_to_the_aggregate(
    rate_bps: str, oil_pct: str
) -> None:
    for book_id in _books():
        totals = fsi_engine.analyze_book(
            book_id, rate_bps=rate_bps, oil_pct=oil_pct
        )["portfolio_totals"]
        for basis in ("pre_tax", "after_tax"):
            stated = Decimal(totals[f"stated_{basis}_impact_m"])
            estimated = Decimal(totals[f"estimated_{basis}_impact_m"])
            assert stated + estimated == Decimal(
                totals[f"aggregate_{basis}_impact_m"]
            ), (book_id, basis)


@pytest.mark.parametrize("rate_bps,oil_pct", SCENARIOS)
def test_the_parts_of_a_holding_follow_the_method_of_each_factor(
    rate_bps: str, oil_pct: str
) -> None:
    for book_id in _books():
        for holding in fsi_engine.analyze_book(
            book_id, rate_bps=rate_bps, oil_pct=oil_pct
        )["holdings"]:
            impact = holding["scaled_impact"]
            stated_factors = [
                factor
                for factor in ("rate", "oil")
                if impact[f"{factor}_method"] == fsi_engine.METHOD_STATED
            ]
            where = (book_id, holding["ticker"], rate_bps, oil_pct)
            # The parts add up to the holding's total exactly as shown, before and after tax.
            assert Decimal(impact["stated_pre_tax_m"]) + Decimal(
                impact["estimated_pre_tax_m"]
            ) == Decimal(impact["total_pre_tax_m"]), where
            assert Decimal(impact["stated_after_tax_m"]) + Decimal(
                impact["estimated_after_tax_m"]
            ) == Decimal(impact["after_tax_m"]), where
            if not stated_factors:
                assert (
                    impact["stated_pre_tax_m"] == "0.00"
                    and impact["stated_after_tax_m"] == "0.00"
                ), where
                assert (
                    impact["estimated_pre_tax_m"] == impact["total_pre_tax_m"]
                ), where
            elif len(stated_factors) == 1:
                assert (
                    impact["stated_pre_tax_m"]
                    == impact[f"{stated_factors[0]}_pre_tax_m"]
                ), where
            if set(stated_factors) == {"rate", "oil"}:
                assert (
                    impact["stated_pre_tax_m"] == impact["total_pre_tax_m"]
                ), where
                assert (
                    impact["estimated_pre_tax_m"] == "0.00"
                    and impact["estimated_after_tax_m"] == "0.00"
                ), where


def test_a_figure_is_stated_only_at_a_move_the_filing_states() -> None:
    """At its own disclosed move a holding's figure is the filing's; at half that move it is an estimate."""
    dataset = fsi_engine.load_sample_book()
    posture = dataset["metadata"]["source_posture"]
    checked = 0
    for company in dataset["companies"].values():
        rate = company["sensitivities"]["rate"]
        if (
            rate.get("status", fsi_engine.STATUS_INCOME_STATEMENT)
            != fsi_engine.STATUS_INCOME_STATEMENT
        ):
            continue
        basis = Decimal(str(rate["disclosed_basis_bps"]))
        at_basis = fsi_engine.compute_company_shock(
            company, basis, Decimal("0"), source_posture=posture
        )["scaled_impact"]
        if at_basis["rate_method"] != fsi_engine.METHOD_STATED:
            continue  # a derived figure is not one the filing states
        checked += 1
        assert at_basis["stated_pre_tax_m"] == at_basis["total_pre_tax_m"], (
            company["ticker"]
        )
        assert at_basis["estimated_pre_tax_m"] == "0.00", company["ticker"]

        half = fsi_engine.compute_company_shock(
            company, basis / 2, Decimal("0"), source_posture=posture
        )["scaled_impact"]
        if half["rate_method"] != fsi_engine.METHOD_STATED:
            assert half["stated_pre_tax_m"] == "0.00", company["ticker"]
            assert half["estimated_pre_tax_m"] == half["total_pre_tax_m"], (
                company["ticker"]
            )
    assert checked >= 3, (
        "the bundled book should hold several issuers that state a rate figure"
    )


@pytest.mark.parametrize("rate_bps,oil_pct", SCENARIOS)
def test_a_figure_for_an_unstated_direction_is_never_in_the_stated_part(
    rate_bps: str, oil_pct: str
) -> None:
    for book_id in _books():
        for holding in fsi_engine.analyze_book(
            book_id, rate_bps=rate_bps, oil_pct=oil_pct
        )["holdings"]:
            impact = holding["scaled_impact"]
            for factor, word in (("rate", "Rate"), ("oil", "Oil")):
                if any(
                    flag.startswith(f"{word} shock")
                    for flag in holding["direction_flags"]
                ):
                    assert (
                        impact[f"{factor}_method"] != fsi_engine.METHOD_STATED
                    ), (book_id, holding["ticker"], factor)


@pytest.mark.parametrize("rate_bps,oil_pct", SCENARIOS)
def test_the_totals_say_how_many_holdings_stand_behind_each_part(
    rate_bps: str, oil_pct: str
) -> None:
    for book_id in _books():
        analysis = fsi_engine.analyze_book(
            book_id, rate_bps=rate_bps, oil_pct=oil_pct
        )
        totals = analysis["portfolio_totals"]
        pairs = [
            (
                h["scaled_impact"]["rate_method"],
                h["scaled_impact"]["oil_method"],
            )
            for h in analysis["holdings"]
        ]
        stated = sum(1 for pair in pairs if fsi_engine.METHOD_STATED in pair)
        estimated = sum(
            1
            for pair in pairs
            if any(m not in (None, fsi_engine.METHOD_STATED) for m in pair)
        )
        nothing = sum(1 for pair in pairs if pair == (None, None))
        assert totals["holdings_with_stated_figure_count"] == stated
        assert totals["holdings_with_estimated_figure_count"] == estimated
        assert totals["holdings_without_figure_count"] == nothing
        assert totals["holdings_count"] == len(pairs)
        # Every holding either adds nothing or stands behind at least one part.
        assert (
            nothing + len([pair for pair in pairs if pair != (None, None)])
            == totals["holdings_count"]
        )
        if stated == 0:
            assert totals["stated_pre_tax_impact_m"] == "0.00"
        if estimated == 0:
            assert totals["estimated_pre_tax_impact_m"] == "0.00"


def test_the_packet_hash_covers_the_two_parts() -> None:
    analysis = fsi_engine.analyze_book(
        "next27_flagship", rate_bps="100", oil_pct="10"
    )
    core = {
        key: value for key, value in analysis.items() if key != "governance"
    }
    assert (
        fsi_engine.compute_packet_hash(core)[0]
        == analysis["governance"]["packet_sha256"]
    )
    changed = copy.deepcopy(core)
    changed["portfolio_totals"]["stated_pre_tax_impact_m"] = "1.00"
    assert (
        fsi_engine.compute_packet_hash(changed)[0]
        != analysis["governance"]["packet_sha256"]
    )


# ---------------------------------------------------------------- units of a pasted amount


@pytest.mark.parametrize(
    "amount,unit,expected",
    [
        ("2.1", "billions", "2100"),
        ("2.1", "billion", "2100"),
        ("-0.35", "Billions", "-350"),
        ("350", "millions", "350"),
        ("-11", "millions", "-11"),
        ("1,250", "thousands", "1.25"),
        ("1250", "thousand", "1.25"),
        ("45000", "dollars", "0.045"),
        ("1,234,567.5", "dollars", "1.2345675"),
        ("0", "billions", "0"),
    ],
)
def test_an_amount_is_converted_to_usd_millions_exactly(
    amount: str, unit: str, expected: str
) -> None:
    value = fsi_engine.usd_millions(amount, unit)
    assert value == Decimal(expected)
    assert fsi_engine.plain_decimal_text(value) == expected


@pytest.mark.parametrize(
    "amount,unit",
    [
        ("2.1", "trillions"),
        ("2.1", ""),
        ("2.1", "bn"),
        ("abc", "millions"),
        ("1,2", "millions"),
        ("", "millions"),
        ("NaN", "millions"),
        ("Infinity", "billions"),
        ("$2.1", "billions"),
        ("2.1 billion", "billions"),
    ],
)
def test_an_amount_or_unit_that_cannot_be_read_is_refused(
    amount: str, unit: str
) -> None:
    with pytest.raises(ValueError):
        fsi_engine.usd_millions(amount, unit)


def test_the_tool_converts_billions_and_says_so() -> None:
    converted = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "2.1",
            "disclosed_impact_unit": "billions",
        },
    )
    in_millions = tools.call_tool(
        "scale_disclosed_sensitivity",
        {**PASTED, "disclosed_pre_tax_impact_m": "2100"},
    )
    assert converted["status"] == in_millions["status"] == "ok"
    assert (
        converted["disclosed_pre_tax_impact_m"] == "2100"
        and in_millions["disclosed_pre_tax_impact_m"] == "2100"
    )
    for key in (
        "multiplier",
        "scaled_pre_tax_m",
        "after_tax_m",
        "eps_delta",
        "extrapolation_warning",
        "direction_warning",
    ):
        assert converted[key] == in_millions[key], key
    assert (
        converted["scaled_pre_tax_m"] == "1050.00"
        and converted["after_tax_m"] == "825.30"
    )
    assert (
        converted["notes"][0]
        == "Units: the tool converted 2.1 (billions of USD) to USD 2100 million before scaling."
    )
    assert not any(note.startswith("Units:") for note in in_millions["notes"])


def test_an_amount_in_millions_needs_no_conversion_note() -> None:
    result = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "-350",
            "disclosed_impact_unit": "millions",
        },
    )
    assert (
        result["status"] == "ok"
        and result["disclosed_pre_tax_impact_m"] == "-350"
    )
    assert not any(note.startswith("Units:") for note in result["notes"])
    default_unit = tools.call_tool(
        "scale_disclosed_sensitivity",
        {**PASTED, "disclosed_pre_tax_impact": "-350"},
    )
    assert (
        default_unit["scaled_pre_tax_m"]
        == result["scaled_pre_tax_m"]
        == "-175.00"
    )


def test_the_amount_is_given_one_way() -> None:
    both_agree = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "2.1",
            "disclosed_impact_unit": "billions",
            "disclosed_pre_tax_impact_m": "2100.0",
        },
    )
    assert (
        both_agree["status"] == "ok"
        and both_agree["scaled_pre_tax_m"] == "1050.00"
    )

    disagree = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "2.1",
            "disclosed_impact_unit": "billions",
            "disclosed_pre_tax_impact_m": "2.1",
        },
    )
    assert (
        disagree["status"] == "error"
        and disagree["error_code"] == "invalid_input"
    )
    assert "one way only" in disagree["message"]

    neither = tools.call_tool("scale_disclosed_sensitivity", dict(PASTED))
    assert (
        neither["status"] == "error"
        and neither["error_code"] == "invalid_input"
    )

    unknown_unit = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "2.1",
            "disclosed_impact_unit": "trillions",
        },
    )
    assert (
        unknown_unit["status"] == "error"
        and unknown_unit["error_code"] == "invalid_input"
    )
    assert "billions" in unknown_unit["message"]

    unreadable = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "about two",
            "disclosed_impact_unit": "billions",
        },
    )
    assert (
        unreadable["status"] == "error"
        and unreadable["error_code"] == "invalid_input"
    )


def test_a_fair_value_passage_still_converts_nothing_to_earnings() -> None:
    result = tools.call_tool(
        "scale_disclosed_sensitivity",
        {
            **PASTED,
            "disclosed_pre_tax_impact": "2.1",
            "disclosed_impact_unit": "billions",
            "income_statement_comparable": False,
        },
    )
    assert result["status"] == "ok" and result["non_comparable_warning"] is True
    assert (
        result["scaled_pre_tax_m"] == "0.00" and result["eps_delta"] == "0.0000"
    )


def test_either_way_of_giving_the_amount_reads_the_same_to_the_evaluation() -> (
    None
):
    """The evaluation compares a call's parameters after the model fills them in: both forms show USD millions."""
    model = tools.PARAM_MODELS["scale_disclosed_sensitivity"]
    as_written = model(
        **PASTED,
        disclosed_pre_tax_impact="2.1",
        disclosed_impact_unit="billions",
    ).model_dump()
    already = model(**PASTED, disclosed_pre_tax_impact_m="2100").model_dump()
    assert (
        Decimal(as_written["disclosed_pre_tax_impact_m"])
        == Decimal(already["disclosed_pre_tax_impact_m"])
        == 2100
    )
    # A call that cannot be converted is left as given, for the tool to refuse; building it raises nothing.
    unreadable = model(
        **PASTED,
        disclosed_pre_tax_impact="2.1",
        disclosed_impact_unit="trillions",
    ).model_dump()
    assert unreadable["disclosed_pre_tax_impact_m"] == ""

    required = tools.tool_definitions()["scale_disclosed_sensitivity"][
        "inputSchema"
    ]["required"]
    assert "disclosed_basis" in required and "scenario_shock" in required
    assert "disclosed_pre_tax_impact_m" not in required


def test_the_instruction_leaves_units_and_totals_to_the_tools() -> None:
    assert "never convert a unit yourself" in agent.INSTRUCTION
    assert "convert billions to millions" not in agent.INSTRUCTION
    assert "disclosed_impact_unit" in agent.INSTRUCTION
    for field in ("stated_pre_tax_impact_m", "estimated_pre_tax_impact_m"):
        assert field in agent.INSTRUCTION, field
    assert "link (url)" in agent.INSTRUCTION


# ---------------------------------------------------------------- links to the filing


def test_every_citation_of_a_filing_sourced_book_links_to_its_filing() -> None:
    dataset = fsi_engine.load_sample_book()
    analysis = fsi_engine.analyze_book(
        "next27_flagship", rate_bps="100", oil_pct="10"
    )
    for holding in analysis["holdings"]:
        filing = dataset["companies"][holding["ticker"]]["filing"]
        for entry in holding["provenance"]:
            assert entry["url"] == filing["url"], holding["ticker"]
            assert entry["url"].startswith(
                "https://www.sec.gov/Archives/edgar/data/"
            )
            assert entry["accession_number"] == filing["accession_number"]
    edges = [
        edge
        for level in analysis["contagion_graph"].values()
        if isinstance(level, list)
        for edge in level
    ]
    cited = [
        edge["provenance"]
        for edge in edges
        if isinstance(edge, dict) and "provenance" in edge
    ]
    assert cited, "the flagship book has disclosed customer and supplier links"
    for provenance in cited:
        ticker = provenance["doc_id"].split("-")[0]
        assert (
            provenance["url"] == dataset["companies"][ticker]["filing"]["url"]
        )


def test_no_link_is_made_up_for_data_without_a_filing_record() -> None:
    dataset = copy.deepcopy(fsi_engine.load_sample_book())
    for company in dataset["companies"].values():
        company.pop("filing", None)
    analysis = fsi_engine.analyze_book(
        "next27_flagship", rate_bps="100", oil_pct="10", dataset=dataset
    )
    for holding in analysis["holdings"]:
        for entry in holding["provenance"]:
            assert "url" not in entry and "accession_number" not in entry
    assert fsi_engine.filing_link(None) == {}
    assert (
        fsi_engine.filing_link(
            {"filing": {"url": "", "accession_number": None}}
        )
        == {}
    )


def test_reported_financials_filings_include_archive_index_url() -> None:
    result = tools.call_tool("get_reported_financials", {"tickers": ["DAL"]})
    assert result["status"] == "ok"
    company = result["companies"][0]
    assert company["filings"], "DAL cites at least one Form 10-K accession"
    for accession, meta in company["filings"].items():
        clean = accession.replace("-", "")
        assert (
            meta["url"]
            == f"https://www.sec.gov/Archives/edgar/data/{int(company['cik'])}/{clean}/{accession}-index.htm"
        )

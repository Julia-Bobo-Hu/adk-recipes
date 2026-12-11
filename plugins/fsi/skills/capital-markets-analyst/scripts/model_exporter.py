"""Zero-dependency OpenXML (.xlsx) live-formula model exporter and Google Sheets payload builder.

Builds a genuine multi-tab spreadsheet workbook where:
- Sheet 1 (`Scenario_Control`) stores editable Rate (bps) and Oil (%) shock assumptions.
- Sheet 2 (`Portfolio_Shock_Model`) binds 10-K/XBRL inputs and real Excel `<f>` formulas
  for scaled pre-tax impact, after-tax impact, Diluted EPS delta, and the guardrail status
  (`>2x` the stated move, or a direction of move the filing states no figure for).
- Sheet 3 (`Supply_Chain_Graph`) records 1st-to-3rd-order contagion edges & citations.
- Sheet 4 (`Provenance_Audit`) records each excerpt SHA-256, source posture, disclosure
  status and quoted passage.

The basis and amount cells are left blank when the filing gives no annual income sensitivity
for that factor. The formulas treat a blank basis as "nothing to scale" instead of dividing
by it. Where a filing states a figure for further rate moves, those moves and figures are
input cells too, and the rate formula of that row returns the filing's figure at a stated
move, interpolates between two stated moves and scales from the nearest one otherwise, as
`fsi_engine.read_stated_points` does. The Sheets payload is built here; nothing in this
module calls the Sheets API.
"""

from __future__ import annotations

import argparse
import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from scripts import fsi_engine  # noqa: E402


def _col_letter(idx_1based: int) -> str:
    result = ""
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


NON_COMPARABLE = "NON-COMPARABLE"
BASIS_OK = "OK"
# Values of the guardrail column (O). A row can be beyond 2x and in an unstated direction at once.
WITHIN_LIMIT = "WITHIN 2x"
BEYOND_LIMIT = "EXTRAPOLATION >2x"
DIRECTION_NOT_STATED = "DIRECTION NOT STATED"
BEYOND_AND_DIRECTION = f"{BEYOND_LIMIT}; {DIRECTION_NOT_STATED}"

RATE_CELL = "Scenario_Control!$B$2"
OIL_CELL = "Scenario_Control!$B$3"

# Input columns added to the right of the model, so that every earlier column keeps its letter:
# the direction of move each figure is stated for, then the further rate moves a filing states.
RATE_STATED_FOR_COLUMN = "R"
OIL_STATED_FOR_COLUMN = "S"
_FIRST_OTHER_MOVE_COLUMN = (
    20  # column T; each further stated move takes two columns
)
FIXED_MODEL_COLUMNS = 19  # A to S


def other_move_columns(position: int) -> tuple[str, str]:
    """Columns of the move (bps) and of the filing's figure ($M) for the further stated rate move at ``position``."""
    first = _FIRST_OTHER_MOVE_COLUMN + 2 * position
    return _col_letter(first), _col_letter(first + 1)


@dataclass(frozen=True)
class _CellPoint:
    """A stated rate move as a model row holds it: its value, used only to order the moves, and its two cells."""

    move: Decimal
    move_ref: str
    figure_ref: str


def _curve(points: list[_CellPoint], move: str, within: str) -> str:
    """Formula for the figure at ``move`` on one side of zero, from that side's stated moves in order of size.

    ``within`` is ``<=`` for increases and ``>=`` for decreases, so that ``move within m`` is true
    while the move is no larger than the stated move ``m``. Up to the smallest stated move and
    beyond the largest, the nearest stated figure is scaled; between two stated moves the figure
    lies on the straight line between them.
    """
    first, last = points[0], points[-1]
    formula = f"{last.figure_ref}*({move}/{last.move_ref})"
    if len(points) == 1:
        return formula
    for low, high in reversed(list(pairwise(points))):
        between = f"{low.figure_ref}+({high.figure_ref}-{low.figure_ref})*({move}-{low.move_ref})/({high.move_ref}-{low.move_ref})"
        formula = f"IF({move}{within}{high.move_ref},{between},{formula})"
    return f"IF({move}{within}{first.move_ref},{first.figure_ref}*({move}/{first.move_ref}),{formula})"


def _beyond(points: list[_CellPoint], move: str, past: str) -> str:
    """Formula that is true when ``move`` is more than 2x the largest stated move of its side."""
    last = points[-1]
    return f"AND({last.figure_ref}<>0,{move}{past}2*{last.move_ref})"


def _stated_rate_formulas(
    r: str,
    rate_basis: Decimal,
    rate_either: bool,
    other_moves: Sequence[Decimal],
) -> tuple[str, str]:
    """The rate figure and the 2x test of a row whose filing states a figure for more than one rate move.

    A direction with no stated move reads the other direction's moves at the opposite move and
    changes the sign, which is what the engine does before it raises the direction flag.
    """
    points = [_CellPoint(rate_basis, f"C{r}", f"D{r}")]
    if rate_either:
        points.append(_CellPoint(-rate_basis, f"(-C{r})", f"(-D{r})"))
    for position, other in enumerate(other_moves):
        move_column, figure_column = other_move_columns(position)
        points.append(
            _CellPoint(other, f"{move_column}{r}", f"{figure_column}{r}")
        )
    up = sorted(
        (point for point in points if point.move > 0),
        key=lambda point: point.move,
    )
    down = sorted(
        (point for point in points if point.move < 0),
        key=lambda point: -point.move,
    )

    opposite = f"(-{RATE_CELL})"
    increase = (
        _curve(up, RATE_CELL, "<=")
        if up
        else f"-({_curve(down, opposite, '>=')})"
    )
    decrease = (
        _curve(down, RATE_CELL, ">=")
        if down
        else f"-({_curve(up, opposite, '<=')})"
    )
    beyond_up = (
        _beyond(up, RATE_CELL, ">") if up else _beyond(down, opposite, "<")
    )
    beyond_down = (
        _beyond(down, RATE_CELL, "<") if down else _beyond(up, opposite, ">")
    )
    return (
        f'IF(C{r}="",0,IF({RATE_CELL}>0,{increase},{decrease}))',
        f'IF(C{r}="",FALSE,IF({RATE_CELL}>0,{beyond_up},{beyond_down}))',
    )


def row_formulas(
    row: int | str,
    *,
    rate_basis: Decimal | None = None,
    rate_either: bool = False,
    other_moves: Sequence[Decimal] = (),
) -> dict[str, str]:
    """Formulas (without the leading ``=``) for one model row, keyed by column letter.

    A blank basis (column C or E) means the filing gives no annual income sensitivity, so
    the scaled impact is 0 and that factor cannot trigger a flag. The guardrail (column O)
    follows the engine: ``EXTRAPOLATION >2x`` when a figure is scaled to more than 2x the move
    it is stated for, ``DIRECTION NOT STATED`` when the scenario moves a factor in a direction
    the filing states no figure for (columns R and S name the stated direction), both when
    both hold.

    Args:
        row: The row number in the sheet.
        rate_basis: The quoted rate basis in basis points. Needed only with ``other_moves``.
        rate_either: Whether the quoted passage states a rate change in either direction.
        other_moves: The further rate moves, in basis points, for which the filing states a
            figure, in the order of their input columns (``other_move_columns``). The rate
            formula then follows ``fsi_engine.read_stated_points`` instead of scaling one figure.
    """
    r = str(row)
    if other_moves and rate_basis:
        rate_figure, rate_beyond = _stated_rate_formulas(
            r, rate_basis, rate_either, other_moves
        )
    else:
        rate_figure = f'IF(C{r}="",0,D{r}*({RATE_CELL}/C{r}))'
        rate_beyond = f'IF(C{r}="",FALSE,AND(D{r}<>0,ABS({RATE_CELL}/C{r})>2))'
    oil_beyond = f'IF(E{r}="",FALSE,AND(F{r}<>0,ABS({OIL_CELL}/E{r})>2))'
    # A figure in a direction the filing does not state is the stated figure with the opposite sign.
    rate_direction = f'AND(G{r}<>0,OR(AND({RATE_CELL}>0,R{r}="decrease"),AND({RATE_CELL}<0,R{r}="increase")))'
    oil_direction = f'AND(H{r}<>0,OR(AND({OIL_CELL}>0,S{r}="decrease"),AND({OIL_CELL}<0,S{r}="increase")))'
    beyond = f"OR({rate_beyond},{oil_beyond})"
    direction = f"OR({rate_direction},{oil_direction})"
    return {
        "G": rate_figure,
        "H": f'IF(E{r}="",0,F{r}*({OIL_CELL}/E{r}))',
        "I": f"G{r}+H{r}",
        "K": f"I{r}*(1-J{r})",
        "M": f"K{r}/L{r}",
        "O": (
            f'IF({direction},IF({beyond},"{BEYOND_AND_DIRECTION}","{DIRECTION_NOT_STATED}"),'
            f'IF({beyond},"{BEYOND_LIMIT}",IF(P{r}="{NON_COMPARABLE}","{NON_COMPARABLE}","{WITHIN_LIMIT}")))'
        ),
    }


def guardrail_status(holding: dict[str, Any]) -> str:
    """The value column O shows for a holding: what the engine flagged, in the workbook's words."""
    beyond, direction = (
        holding["extrapolation_warning"],
        holding["direction_warning"],
    )
    if beyond and direction:
        return BEYOND_AND_DIRECTION
    if beyond:
        return BEYOND_LIMIT
    if direction:
        return DIRECTION_NOT_STATED
    return NON_COMPARABLE if holding["non_comparable_warning"] else WITHIN_LIMIT


def _row_formulas_for(
    row: int | str, holding: dict[str, Any]
) -> dict[str, str]:
    """``row_formulas`` for one holding of an analysis."""
    basis = holding["disclosed_basis"]
    return row_formulas(
        row,
        rate_basis=Decimal(basis["rate_basis_bps"])
        if basis["rate_basis_bps"] is not None
        else None,
        rate_either=basis["rate_direction"] == fsi_engine.DIRECTION_EITHER,
        other_moves=[
            Decimal(other["move_bps"])
            for other in basis["rate_other_stated_moves"]
        ],
    )


def build_formula_grid(analysis: dict[str, Any]) -> dict[str, Any]:
    """Return UI-inspectable cell & Excel-formula representation of the portfolio model."""
    scenario = analysis["scenario"]
    rows: list[dict[str, Any]] = []

    for idx, h in enumerate(analysis["holdings"], start=5):
        r_str = str(idx)
        # The further rate moves a filing states a figure for, each with the two cells that hold it.
        other_moves = []
        for position, other in enumerate(
            h["disclosed_basis"]["rate_other_stated_moves"]
        ):
            move_column, figure_column = other_move_columns(position)
            other_moves.append(
                {
                    **other,
                    "move_cell": f"{move_column}{r_str}",
                    "figure_cell": f"{figure_column}{r_str}",
                }
            )
        rows.append(
            {
                "excel_row": idx,
                "ticker": h["ticker"],
                "name": h["name"],
                "other_stated_moves": other_moves,
                "inputs": {
                    f"C{r_str}": h["disclosed_basis"]["rate_basis_bps"],
                    f"D{r_str}": h["disclosed_basis"]["rate_pre_tax_m"],
                    f"E{r_str}": h["disclosed_basis"]["oil_basis_pct"],
                    f"F{r_str}": h["disclosed_basis"]["oil_pre_tax_m"],
                    # The rate the engine applied: the XBRL effective rate, or the statutory rate when that
                    # one is not usable (the citation column then says so).
                    f"J{r_str}": h["scaled_impact"]["tax_rate_applied"],
                    f"L{r_str}": h["xbrl"]["diluted_shares_m"],
                    f"N{r_str}": h["xbrl"]["diluted_eps"],
                    f"P{r_str}": NON_COMPARABLE
                    if h["non_comparable_warning"]
                    else BASIS_OK,
                    # The direction of move each figure is stated for: increase, decrease or either.
                    f"{RATE_STATED_FOR_COLUMN}{r_str}": h["disclosed_basis"][
                        "rate_stated_for"
                    ],
                    f"{OIL_STATED_FOR_COLUMN}{r_str}": h["disclosed_basis"][
                        "oil_stated_for"
                    ],
                    **{
                        other["move_cell"]: other["move_bps"]
                        for other in other_moves
                    },
                    **{
                        other["figure_cell"]: other["pre_tax_m"]
                        for other in other_moves
                    },
                },
                "formulas": {
                    f"{column}{r_str}": formula
                    for column, formula in _row_formulas_for(idx, h).items()
                },
                "evaluated": {
                    "rate_scaled_m": h["scaled_impact"]["rate_pre_tax_m"],
                    "oil_scaled_m": h["scaled_impact"]["oil_pre_tax_m"],
                    "total_pre_tax_m": h["scaled_impact"]["total_pre_tax_m"],
                    "after_tax_m": h["scaled_impact"]["after_tax_m"],
                    "eps_delta": h["scaled_impact"]["eps_delta"],
                    "guardrail_status": guardrail_status(h),
                },
                "tax_rate_basis": h["scaled_impact"]["tax_rate_basis"],
                "conversion_notes": list(h.get("conversion_notes", [])),
                "citation_doc_id": h["provenance"][0]["doc_id"],
                "rate_section": h["provenance"][0]["filing_section"],
                "oil_section": h["provenance"][1]["filing_section"],
                "rate_status": h["disclosed_basis"]["rate_status"],
                "oil_status": h["disclosed_basis"]["oil_status"],
            }
        )

    end_row = 4 + len(rows)
    return {
        # How many pairs of columns the further stated rate moves take in this book (0 in most books).
        "other_move_slots": max(
            (len(row["other_stated_moves"]) for row in rows), default=0
        ),
        "scenario_cells": {
            "Scenario_Control!B2": scenario["rate_bps"],
            "Scenario_Control!B3": scenario["oil_pct"],
            "Scenario_Control!B4": scenario["label"],
        },
        "summary_formulas": {
            f"I{end_row + 1}": f"SUM(I5:I{end_row})",
            f"K{end_row + 1}": f"SUM(K5:K{end_row})",
        },
        "rows": rows,
    }


def _render_sheet_xml(rows_spec: list[list[dict[str, Any]]]) -> bytes:
    """Serialize worksheet rows containing string, number, or live Excel formula cells."""
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        "<sheetData>",
    ]
    for r_idx, row_cells in enumerate(rows_spec, start=1):
        parts.append(f'<row r="{r_idx}">')
        for c_idx, cell in enumerate(row_cells, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            kind = cell.get("kind", "str")
            style_attr = f' s="{cell["style"]}"' if "style" in cell else ""
            if kind == "num":
                val = escape(str(cell["value"]))
                parts.append(f'<c r="{ref}"{style_attr}><v>{val}</v></c>')
            elif kind == "formula":
                f_expr = escape(str(cell["formula"]))
                cached = escape(str(cell.get("cached", "0")))
                t_attr = ' t="str"' if cell.get("result_type") == "str" else ""
                parts.append(
                    f'<c r="{ref}"{t_attr}{style_attr}><f>{f_expr}</f><v>{cached}</v></c>'
                )
            else:
                text = escape(str(cell.get("value", "")))
                parts.append(
                    f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{text}</t></is></c>'
                )
        parts.append("</row>")
    parts.append("</sheetData></worksheet>")
    return "".join(parts).encode("utf-8")


def _basis_cell(value: Any) -> dict[str, Any]:
    """A numeric input cell, or an empty cell when the filing gives no basis or amount."""
    return {"value": ""} if value is None else {"kind": "num", "value": value}


def _other_move_refs(row: dict[str, Any], slots: int) -> list[str]:
    """The cells of a model row that hold further stated rate moves, for every slot of the book."""
    excel_row = row["excel_row"]
    return [
        f"{column}{excel_row}"
        for position in range(slots)
        for column in other_move_columns(position)
    ]


def _scenario_note(scenario: dict[str, Any]) -> str:
    odds = scenario.get("market_odds_pct")
    if odds:
        return f"Market odds: {odds}%"
    return "Assumption chosen by the user; no probability is attached"


def _provenance_note(holding: dict[str, Any], prefix: str) -> str:
    """Flags and notes that belong to one factor ("Rate" or "Oil") of a holding."""
    notes = [
        note
        for key in ("non_comparable_flags", "coverage_notes", "basis_notes")
        for note in holding.get(key, [])
        if note.startswith(f"{prefix}:")
    ]
    return " ".join(notes)


def export_workbook_bytes(
    book_id: str = "next27_flagship",
    *,
    rate_bps: str = "25",
    oil_pct: str = "0",
    scenario_id: str | None = None,
    dataset: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build a valid 4-sheet OpenXML .xlsx workbook with live formulas and full provenance."""
    analysis = fsi_engine.analyze_book(
        book_id,
        rate_bps=rate_bps,
        oil_pct=oil_pct,
        scenario_id=scenario_id,
        dataset=dataset,
    )
    grid = build_formula_grid(analysis)
    sc = analysis["scenario"]

    # Sheet 1: Scenario_Control
    sheet1_rows: list[list[dict[str, Any]]] = [
        [
            {"value": "FSI Capital Markets Analyst — Scenario Control"},
            {"value": "Value"},
            {"value": "Units / Governance"},
        ],
        [
            {"value": "Interest Rate Shock"},
            {"kind": "num", "value": sc["rate_bps"]},
            {"value": "bps parallel shift"},
        ],
        [
            {"value": "Crude / Jet Fuel Shock"},
            {"kind": "num", "value": sc["oil_pct"]},
            {"value": "% commodity move"},
        ],
        [
            {"value": "Scenario Label"},
            {"value": sc["label"]},
            {"value": _scenario_note(sc)},
        ],
        [
            {"value": "Packet SHA-256"},
            {"value": analysis["governance"]["packet_sha256"]},
            {"value": analysis["governance"]["approval_phrase"]},
        ],
    ]

    # Sheet 2: Portfolio_Shock_Model
    headers = [
        "Ticker",
        "Company Name",
        "Rate Basis (bps)",
        "Disclosed Rate Impact ($M)",
        "Oil Basis (%)",
        "Disclosed Oil Impact ($M)",
        "Scaled Rate Pre-Tax ($M) [FORMULA]",
        "Scaled Oil Pre-Tax ($M) [FORMULA]",
        "Total Pre-Tax Impact ($M) [FORMULA]",
        "Tax Rate Applied (XBRL effective rate unless column Q says otherwise)",
        "After-Tax Impact ($M) [FORMULA]",
        "XBRL Diluted Shares (M)",
        "Diluted EPS Impact ($/sh) [FORMULA]",
        "Baseline FY Diluted EPS ($/sh)",
        "Linear Scaling Guardrail [FORMULA]",
        "Basis Check (from the disclosure status)",
        "Primary SEC 10-K Citation",
        "Rate Figure Stated For (direction of move)",
        "Oil Figure Stated For (direction of move)",
    ]
    for position in range(grid["other_move_slots"]):
        headers += [
            f"Other Stated Rate Move {position + 1} (bps)",
            f"Filing's Figure For Move {position + 1} ($M)",
        ]
    sheet2_rows: list[list[dict[str, Any]]] = [
        [
            {"value": f"Book: {analysis['book_label']}"},
            {"value": f"As-Of: {analysis['governance']['as_of_utc']}"},
        ],
        [
            {
                "value": "Every output column (G, H, I, K, M, O) is computed dynamically from Scenario_Control!$B$2:$B$3."
            }
        ],
        [
            {
                "value": (
                    "A blank basis and amount mean the filing gives no annual income sensitivity for that factor. An oil "
                    "basis taken from a per-gallon or per-barrel disclosure is its percent equivalent at the "
                    "filing's average fuel price (see Provenance_Audit). Columns R and S name the direction of move each "
                    "figure is stated for; a scenario in the other direction uses the figure with the opposite sign and "
                    "column O says DIRECTION NOT STATED. Where a filing states a figure for further rate moves (column T "
                    "onward), the rate formula returns the filing's figure at a stated move, interpolates between two "
                    "stated moves and scales from the nearest one otherwise."
                )
            }
        ],
        [{"value": h} for h in headers],
    ]

    for r in grid["rows"]:
        er = r["excel_row"]
        inp = r["inputs"]
        frm = r["formulas"]
        ev = r["evaluated"]
        sheet2_rows.append(
            [
                {"value": r["ticker"]},
                {"value": r["name"]},
                _basis_cell(inp[f"C{er}"]),
                _basis_cell(inp[f"D{er}"]),
                _basis_cell(inp[f"E{er}"]),
                _basis_cell(inp[f"F{er}"]),
                {
                    "kind": "formula",
                    "formula": frm[f"G{er}"],
                    "cached": ev["rate_scaled_m"],
                },
                {
                    "kind": "formula",
                    "formula": frm[f"H{er}"],
                    "cached": ev["oil_scaled_m"],
                },
                {
                    "kind": "formula",
                    "formula": frm[f"I{er}"],
                    "cached": ev["total_pre_tax_m"],
                },
                {"kind": "num", "value": inp[f"J{er}"]},
                {
                    "kind": "formula",
                    "formula": frm[f"K{er}"],
                    "cached": ev["after_tax_m"],
                },
                {"kind": "num", "value": inp[f"L{er}"]},
                {
                    "kind": "formula",
                    "formula": frm[f"M{er}"],
                    "cached": ev["eps_delta"],
                },
                {"kind": "num", "value": inp[f"N{er}"]},
                {
                    "kind": "formula",
                    "formula": frm[f"O{er}"],
                    "cached": ev["guardrail_status"],
                    "result_type": "str",
                },
                {"value": inp[f"P{er}"]},
                {
                    "value": (
                        f"{r['citation_doc_id']} | rate ({r['rate_status']}): {r['rate_section']} | "
                        f"oil ({r['oil_status']}): {r['oil_section']}"
                        + "".join(
                            f" | {note}" for note in r["conversion_notes"]
                        )
                    )
                },
                {"value": inp[f"{RATE_STATED_FOR_COLUMN}{er}"] or ""},
                {"value": inp[f"{OIL_STATED_FOR_COLUMN}{er}"] or ""},
                *(
                    _basis_cell(inp.get(ref))
                    for ref in _other_move_refs(r, grid["other_move_slots"])
                ),
            ]
        )

    end_row = 4 + len(grid["rows"])
    # The engine reports only the combined total, so the saved values of the two factor
    # totals are summed here from the same row values their SUM formulas add up.
    rate_total_m = sum(
        (Decimal(r["evaluated"]["rate_scaled_m"]) for r in grid["rows"]),
        Decimal("0"),
    )
    oil_total_m = sum(
        (Decimal(r["evaluated"]["oil_scaled_m"]) for r in grid["rows"]),
        Decimal("0"),
    )
    sheet2_rows.append(
        [
            {"value": "TOTAL"},
            {"value": "Portfolio Aggregate"},
            {"value": ""},
            {"value": ""},
            {"value": ""},
            {"value": ""},
            {
                "kind": "formula",
                "formula": f"SUM(G5:G{end_row})",
                "cached": fsi_engine.q2(rate_total_m),
            },
            {
                "kind": "formula",
                "formula": f"SUM(H5:H{end_row})",
                "cached": fsi_engine.q2(oil_total_m),
            },
            {
                "kind": "formula",
                "formula": f"SUM(I5:I{end_row})",
                "cached": analysis["portfolio_totals"][
                    "aggregate_pre_tax_impact_m"
                ],
            },
            {"value": ""},
            {
                "kind": "formula",
                "formula": f"SUM(K5:K{end_row})",
                "cached": analysis["portfolio_totals"][
                    "aggregate_after_tax_impact_m"
                ],
            },
            {"value": ""},
            {"value": ""},
            {"value": ""},
            {"value": ""},
            {"value": ""},
            {
                "value": "Cached values come from the Decimal engine; the formulas recompute in a spreadsheet"
            },
        ]
    )

    # Sheet 3: Supply_Chain_Graph
    sheet3_rows: list[list[dict[str, Any]]] = [
        [
            {"value": "Edge ID"},
            {"value": "Hop Order"},
            {"value": "Source Ticker"},
            {"value": "Destination Ticker"},
            {"value": "Disclosed Relationship"},
            {"value": "Disclosed Share (%)"},
            {"value": "Share Note"},
            {"value": "Filing Doc ID"},
            {"value": "Section"},
            {"value": "Verbatim 10-K Quote"},
        ]
    ]
    for edge in analysis["contagion_graph"]["edges"]:
        prov = edge["provenance"]
        sheet3_rows.append(
            [
                {"value": edge["edge_id"]},
                {"kind": "num", "value": edge["hop_order"]},
                {"value": edge["src"]},
                {"value": edge["dst"]},
                {"value": edge["relationship"]},
                _basis_cell(edge.get("revenue_share_pct")),
                {"value": edge.get("share_note", "")},
                {"value": prov["doc_id"]},
                {"value": prov["filing_section"]},
                {"value": prov["verbatim_quote"]},
            ]
        )

    # Sheet 4: Provenance_Audit
    sheet4_rows: list[list[dict[str, Any]]] = [
        [
            {"value": "Ticker"},
            {"value": "Risk Factor"},
            {"value": "Doc ID"},
            {"value": "Excerpt SHA-256"},
            {"value": "Source Posture"},
            {"value": "Disclosure Status"},
            {"value": "Passage Role"},
            {"value": "Filing Section"},
            {"value": "Verbatim Quote"},
            {"value": "Flags and Notes"},
        ]
    ]
    for h in analysis["holdings"]:
        for p, prefix in zip(h["provenance"], ("Rate", "Oil"), strict=True):
            common = [
                {"value": h["ticker"]},
                {"value": p["factor"]},
                {"value": p["doc_id"]},
                {"value": p["sha256"]},
                {"value": p["source_posture"]},
                {"value": p.get("disclosure_status", "")},
            ]
            sheet4_rows.append(
                [
                    *common,
                    {
                        "value": "quoted"
                        if p.get("verbatim_quote")
                        else "no passage"
                    },
                    {"value": p["filing_section"]},
                    {"value": p.get("verbatim_quote", "")},
                    {"value": _provenance_note(h, prefix)},
                ]
            )
            for extra in p.get("supporting_passages", []):
                sheet4_rows.append(
                    [
                        *common,
                        {"value": "supporting"},
                        {"value": extra["section"]},
                        {"value": extra["text"]},
                        {"value": ""},
                    ]
                )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _ROOT_RELS_XML)
        zf.writestr("xl/workbook.xml", _WORKBOOK_XML)
        zf.writestr("xl/_rels/workbook.xml.rels", _WORKBOOK_RELS_XML)
        zf.writestr("xl/styles.xml", _STYLES_XML)
        zf.writestr("xl/worksheets/sheet1.xml", _render_sheet_xml(sheet1_rows))
        zf.writestr("xl/worksheets/sheet2.xml", _render_sheet_xml(sheet2_rows))
        zf.writestr("xl/worksheets/sheet3.xml", _render_sheet_xml(sheet3_rows))
        zf.writestr("xl/worksheets/sheet4.xml", _render_sheet_xml(sheet4_rows))

    return buf.getvalue(), grid


def inspect_xlsx_formulas(xlsx_bytes: bytes) -> dict[str, Any]:
    """Verify that an exported .xlsx binary contains live OpenXML <f> formulas."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        sheet2_xml = zf.read("xl/worksheets/sheet2.xml")
    root = ET.fromstring(sheet2_xml)  # noqa: S314 - parses workbook XML generated by this module
    formulas = [el.text or "" for el in root.findall(".//s:f", ns)]
    return {
        "formula_cell_count": len(formulas),
        "has_scenario_sheet_refs": any(
            "Scenario_Control!$B$2" in f for f in formulas
        ),
        "sample_formulas": formulas[:6],
    }


def build_google_sheets_batch_payload(
    analysis: dict[str, Any],
) -> dict[str, Any]:
    """Build a Google Sheets API v4 `spreadsheets.values.batchUpdate` USER_ENTERED payload."""
    grid = build_formula_grid(analysis)
    holdings = {holding["ticker"]: holding for holding in analysis["holdings"]}
    values: list[list[Any]] = [
        [
            "Ticker",
            "Company",
            "Rate Basis (bps)",
            "Rate Impact ($M)",
            "Oil Basis (%)",
            "Oil Impact ($M)",
            "Scaled Rate ($M)",
            "Scaled Oil ($M)",
            "Total Pre-Tax ($M)",
            "Tax Rate",
            "After-Tax ($M)",
            "Diluted Shares (M)",
            "dEPS ($/sh)",
            "FY EPS",
            "Guardrail",
            "Basis Check",
            "Tax Rate Basis",
            "Rate Stated For",
            "Oil Stated For",
        ],
    ]
    for position in range(grid["other_move_slots"]):
        values[0] += [
            f"Other Rate Move {position + 1} (bps)",
            f"Filing's Figure {position + 1} ($M)",
        ]

    def number_or_blank(value: Any) -> Any:
        return "" if value is None else float(value)

    def tax_rate_basis(row: dict[str, Any]) -> str:
        """Which rate column J holds: the filing's effective rate, or the engine's note when it applied another."""
        if row["tax_rate_basis"] != fsi_engine.TAX_BASIS_STATUTORY:
            return "XBRL effective tax rate"
        return next(
            (
                note
                for note in row["conversion_notes"]
                if note.startswith("Tax:")
            ),
            "US federal statutory rate",
        )

    for r in grid["rows"]:
        er = (
            r["excel_row"] - 3
        )  # Offset for compact Google Sheet starting at row 2
        inp = r["inputs"]
        old_er = r["excel_row"]
        # The same formulas as the workbook, for the row the holding has in the Sheet.
        formulas = _row_formulas_for(er, holdings[r["ticker"]])
        values.append(
            [
                r["ticker"],
                r["name"],
                number_or_blank(inp[f"C{old_er}"]),
                number_or_blank(inp[f"D{old_er}"]),
                number_or_blank(inp[f"E{old_er}"]),
                number_or_blank(inp[f"F{old_er}"]),
                f"={formulas['G']}",
                f"={formulas['H']}",
                f"={formulas['I']}",
                float(inp[f"J{old_er}"]),
                f"={formulas['K']}",
                float(inp[f"L{old_er}"]),
                f"={formulas['M']}",
                float(inp[f"N{old_er}"]),
                f"={formulas['O']}",
                inp[f"P{old_er}"],
                tax_rate_basis(r),
                inp[f"{RATE_STATED_FOR_COLUMN}{old_er}"] or "",
                inp[f"{OIL_STATED_FOR_COLUMN}{old_er}"] or "",
                *(
                    number_or_blank(inp.get(ref))
                    for ref in _other_move_refs(r, grid["other_move_slots"])
                ),
            ]
        )
    return {
        "valueInputOption": "USER_ENTERED",
        "data": [
            {
                "range": "Scenario_Control!A1:B3",
                "values": [
                    ["Parameter", "Shock"],
                    [
                        "Interest Rate Shock (bps)",
                        float(analysis["scenario"]["rate_bps"]),
                    ],
                    [
                        "Oil / Fuel Shock (%)",
                        float(analysis["scenario"]["oil_pct"]),
                    ],
                ],
            },
            {"range": "Portfolio_Shock_Model!A1", "values": values},
        ],
    }


_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet4.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"""

_ROOT_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""

_WORKBOOK_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Scenario_Control" sheetId="1" r:id="rId1"/>
    <sheet name="Portfolio_Shock_Model" sheetId="2" r:id="rId2"/>
    <sheet name="Supply_Chain_Graph" sheetId="3" r:id="rId3"/>
    <sheet name="Provenance_Audit" sheetId="4" r:id="rId4"/>
  </sheets>
</workbook>"""

_WORKBOOK_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet4.xml"/>
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="10"/><name val="Calibri"/></font></fonts>
  <fills count="1"><fill><patternFill patternType="none"/></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
</styleSheet>"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the live-formula Form 10-K .xlsx model"
    )
    parser.add_argument("--book", default="next27_flagship")
    parser.add_argument("--scenario", default="fed_up_50_oil_spike")
    parser.add_argument(
        "--output",
        default=str(
            fsi_engine.SKILL_ROOT
            / "_output"
            / "sp500_read_the_fine_print_model.xlsx"
        ),
    )
    args = parser.parse_args()

    xlsx_bytes, grid = export_workbook_bytes(
        args.book, scenario_id=args.scenario
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(xlsx_bytes)
    stats = inspect_xlsx_formulas(xlsx_bytes)
    print(
        f"Exported {out_path} ({len(xlsx_bytes):,} bytes, "
        f"{len(grid['rows'])} holdings, {stats['formula_cell_count']} live Excel formulas)."
    )


if __name__ == "__main__":
    main()

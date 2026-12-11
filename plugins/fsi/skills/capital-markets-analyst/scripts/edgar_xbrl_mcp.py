"""Lookup helpers over the bundled SEC EDGAR 10-K excerpts, us-gaap XBRL facts, and supply-chain links.

Reads the bundled sample book and nothing else. This module makes no network request;
reported figures for a company outside the bundle are looked up by ``scripts/sec_lookup.py``.
"""

from __future__ import annotations

from typing import Any

from scripts import fsi_engine

VALID_FACTORS: frozenset[str] = frozenset(
    {"", "interest_rate", "commodity_oil"}
)
FACTOR_TO_SENSITIVITY_KEY: dict[str, str] = {
    "interest_rate": "rate",
    "commodity_oil": "oil",
}
VALID_SECTIONS: frozenset[str] = frozenset(
    {"xbrl", "filing", "sensitivities", "supply_chain_links"}
)
MAX_BATCH_TICKERS = 20


def _project_company(
    comp: dict[str, Any],
    *,
    active_sections: set[str],
    norm_factor: str,
) -> dict[str, Any]:
    """Project one company record to its metadata plus requested company-level sections."""
    entry: dict[str, Any] = {
        "ticker": comp["ticker"],
        "name": comp["name"],
        "cik": comp["cik"],
        "filing_doc_id": comp["filing_doc_id"],
        "excerpt_sha256": comp["excerpt_sha256"],
    }
    if "xbrl" in active_sections:
        entry["xbrl"] = comp["xbrl"]
        entry["xbrl_sources"] = comp.get("xbrl_sources", {})
    if "filing" in active_sections:
        entry["filing"] = comp.get("filing", {})
    if "sensitivities" in active_sections:
        sensitivities = comp["sensitivities"]
        if norm_factor:
            mapped_key = FACTOR_TO_SENSITIVITY_KEY[norm_factor]
            entry["sensitivities"] = (
                {mapped_key: sensitivities[mapped_key]}
                if mapped_key in sensitivities
                else {}
            )
        else:
            entry["sensitivities"] = sensitivities
    return entry


def _incident_supply_chain_links(
    dataset: dict[str, Any],
    matched_tickers: list[str],
    *,
    include_all: bool,
) -> list[dict[str, Any]]:
    """Return static disclosed supply-chain links in dataset order, omitting synthetic hop_order."""
    companies = dataset["companies"]
    posture = dataset["metadata"]["source_posture"]
    matched_set = set(matched_tickers)
    links: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for edge in dataset["supply_chain_edges"]:
        edge_id = edge["edge_id"]
        if edge_id in seen_ids:
            continue
        if (
            include_all
            or edge["src"] in matched_set
            or edge["dst"] in matched_set
        ):
            seen_ids.add(edge_id)
            links.append(
                fsi_engine._format_graph_edge(
                    edge, companies, hop_order=None, source_posture=posture
                )
            )
    return links


def lookup_company_xbrl_and_item7a(ticker: str) -> dict[str, Any]:
    """Return the XBRL facts and market-risk disclosure records held in the bundled sample book.

    Raises:
        KeyError: the ticker is not in the book. Disclosed sensitivities of other issuers
            are not looked up at run time; ``scripts/build_sample_book.py`` builds the book.
    """
    norm = ticker.strip().upper()
    dataset = fsi_engine.load_sample_book()
    if norm not in dataset["companies"]:
        raise KeyError(
            f"Ticker '{norm}' is not in the bundled sample book ({sorted(dataset['companies'])}). "
            "Disclosed sensitivities of other issuers are not looked up at run time; add the issuer to "
            "scripts/build_sample_book.py and rebuild the book."
        )
    comp = dataset["companies"][norm]
    return {
        "ticker": comp["ticker"],
        "name": comp["name"],
        "cik": comp["cik"],
        "filing_doc_id": comp["filing_doc_id"],
        "excerpt_sha256": comp["excerpt_sha256"],
        "source_posture": dataset["metadata"]["source_posture"],
        "xbrl": comp["xbrl"],
        "xbrl_sources": comp.get("xbrl_sources", {}),
        "filing": comp.get("filing", {}),
        "sensitivities": comp["sensitivities"],
    }


def lookup_single_projected_xbrl_and_item7a(
    ticker: str,
    *,
    factor: str = "",
    sections: set[str] | None = None,
) -> dict[str, Any]:
    """Return one covered issuer's projected metadata, sections, and incident supply-chain links."""
    norm_factor = factor.strip().lower()
    if norm_factor not in VALID_FACTORS:
        raise ValueError(
            f"Unknown factor {factor!r}. Valid factors: 'interest_rate', 'commodity_oil', or empty."
        )
    active_sections = (
        set(VALID_SECTIONS)
        if not sections
        else {str(s).strip().lower() for s in sections}
    )
    if not active_sections <= VALID_SECTIONS:
        unknown = sorted(active_sections - VALID_SECTIONS)
        raise ValueError(
            f"Unknown section(s): {unknown}. Valid sections: {sorted(VALID_SECTIONS)}."
        )

    norm = ticker.strip().upper()
    dataset = fsi_engine.load_sample_book()
    if norm not in dataset["companies"]:
        raise KeyError(
            f"Ticker '{norm}' is not in the bundled sample book ({sorted(dataset['companies'])})."
        )
    comp = dataset["companies"][norm]
    posture = dataset["metadata"]["source_posture"]
    entry = _project_company(
        comp, active_sections=active_sections, norm_factor=norm_factor
    )
    entry["source_posture"] = posture
    if "supply_chain_links" in active_sections:
        links = _incident_supply_chain_links(dataset, [norm], include_all=False)
        entry["supply_chain_links"] = links
        entry["supply_chain_link_count"] = len(links)
    return entry


def lookup_companies_xbrl_and_item7a(
    tickers: list[str],
    *,
    factor: str = "",
    sections: set[str] | None = None,
) -> dict[str, Any]:
    """Return batched XBRL, Item 7A, and/or incident supply-chain records for 1-20 tickers or ['ALL']."""
    norm_factor = factor.strip().lower()
    if norm_factor not in VALID_FACTORS:
        raise ValueError(
            f"Unknown factor {factor!r}. Valid factors: 'interest_rate', 'commodity_oil', or empty."
        )
    active_sections = (
        set(VALID_SECTIONS)
        if not sections
        else {str(s).strip().lower() for s in sections}
    )
    if not active_sections <= VALID_SECTIONS:
        unknown = sorted(active_sections - VALID_SECTIONS)
        raise ValueError(
            f"Unknown section(s): {unknown}. Valid sections: {sorted(VALID_SECTIONS)}."
        )

    cleaned = list(
        dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip())
    )
    if not cleaned:
        raise ValueError("Provide between 1 and 20 tickers, or ['ALL'].")
    if "ALL" in cleaned and len(cleaned) > 1:
        raise ValueError(
            "tickers=['ALL'] cannot be combined with specific tickers."
        )
    if len(cleaned) > MAX_BATCH_TICKERS:
        raise ValueError(
            f"Give between 1 and {MAX_BATCH_TICKERS} tickers (or ['ALL'])."
        )

    dataset = fsi_engine.load_sample_book()
    posture = dataset["metadata"]["source_posture"]
    companies_map = dataset["companies"]
    is_all = cleaned == ["ALL"]
    if is_all:
        matched_tickers = list(companies_map.keys())
        not_in_coverage: list[str] = []
    else:
        matched_tickers = [t for t in cleaned if t in companies_map]
        not_in_coverage = [t for t in cleaned if t not in companies_map]

    company_sections = active_sections - {"supply_chain_links"}
    if company_sections:
        companies_out = [
            _project_company(
                companies_map[t],
                active_sections=active_sections,
                norm_factor=norm_factor,
            )
            for t in matched_tickers
        ]
    else:
        companies_out = []

    result: dict[str, Any] = {
        "source_posture": posture,
        "companies": companies_out,
        "not_in_coverage": not_in_coverage,
    }
    if "supply_chain_links" in active_sections:
        links = _incident_supply_chain_links(
            dataset, matched_tickers, include_all=is_all
        )
        result["supply_chain_links"] = links
        result["supply_chain_link_count"] = len(links)
    if not_in_coverage:
        result["covered_tickers"] = sorted(companies_map)
    return result

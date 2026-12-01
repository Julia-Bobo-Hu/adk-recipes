# Form 10-K `Item 7A` Market-Risk Sensitivity & XBRL EPS Rules

## 1. Extraction Rules
1. **Locate Quantitative Disclosures First:** Search SEC Form 10-K `Item 7A` (*Quantitative and Qualitative Disclosures About Market Risk*) and the debt and derivative footnotes. Some issuers put the disclosure elsewhere (in MD&A, or in an exhibit incorporated by reference); cite the section the passage actually sits under.
2. **Give every disclosure a status.** Only the first converts to earnings:

   | Status | Meaning | In the bundled book (rates) |
   | :--- | :--- | :--- |
   | `income_statement` | States an annual pre-tax income or expense effect for a stated move | `DAL`, `UAL`, `WMT`, `AAPL`, `JPM`, `INTC` |
   | `fair_value_only` | States only a change in the fair value of debt or investments | `FDX`, `MSFT`, `NVDA`, `RTX` |
   | `not_quantified` | Says the effect is not material, or gives no amount | `BA`, `HXL`, `PG`, `AMZN`, `CAT`, `QRVO`, `SWKS`, `SMCI` |
   | `not_convertible` | Gives an amount that cannot be signed or annualised as stated | `GE` |
   | `incorporated_by_reference` | Points to an exhibit that is not in the primary document | `CLX` |
   | `none_found` | No passage was located (for fuel: no sentence matched the build-time keyword screen) | none for rates; 15 issuers for fuel |

3. **Never** put a fair-value or balance-sheet sensitivity into an income-statement EPS column. A record whose status is not `income_statement` carries no `pre_tax_impact_m`; it carries the quoted passage and a `non_comparable_flag` (or, for `none_found`, a `coverage_note`) that says why. Its modelled impact is zero, and that zero means "no figure to convert", not "no exposure".
4. **Sign Convention:** `pre_tax_impact_m` is the signed change in annual pre-tax income for the stated move, and the basis carries the sign of that move. Every basis in the bundled book is an increase, so a positive `pre_tax_impact_m` means pre-tax income rises when the risk factor rises (`+bps` or `+%`): `UAL` and `JPM` gain when rates rise, `DAL`, `WMT`, `AAPL` and `INTC` lose, and both airlines lose when fuel prices rise.
5. **Say when a figure is derived.** Three bundled figures are computed from quoted ones and carry a `derivation` note:
   - `UAL` rates: the filing states more interest income and more interest expense separately; the net of the two is not stated in the filing.
   - `DAL` fuel: stated per one cent per gallon; converted to a percent move with the average price per gallon in the same filing.
   - `UAL` fuel: stated per one dollar per barrel; converted with the average price per gallon in the same filing and 42 gallons per barrel.
6. **Record the direction of move the passage states the figure for** (`disclosed_direction`). `increase` and `decrease` are a figure stated for that direction only; a decrease is written with a negative basis. `either` is a passage that states a change in either direction ("a 100 basis point change ... would change ..."). In the bundled book `DAL` (rates and fuel), `UAL` (rates), `AAPL`, `JPM` and `INTC` quote an increase, and `WMT` (rates) and `UAL` (fuel) state a change in either direction.
7. **Record every move the filing states a figure for.** When a filing gives a table of scenarios, the quoted row is the basis and each further row goes into `other_stated_moves` with its move, its figure and the bundled passage that states it. `JPM` is the one such record: +100 bps is the basis, and -100, +200 and -200 bps are the other stated moves.

## 2. Deterministic `Decimal` Scaling & XBRL EPS Conversion
All calculations execute in `scripts/fsi_engine.py` using `decimal.Decimal` (`ROUND_HALF_UP`):

The pre-tax figure for a scenario move is read off the moves the filing states (`fsi_engine.read_stated_points`):

1. **A move the filing states** returns the filing's figure, unscaled (`stated`; `derived` when the figure at the basis is itself computed from several stated figures, as `UAL`'s net rate figure is).
2. **A move between two stated moves of the same direction** lies on the straight line between their figures (`interpolated`).
3. **Any other move** is the nearest stated figure of that direction scaled to the move (`scaled`):

$$\text{Scaled Pre-Tax Impact (\$M)} = \text{Stated Pre-Tax Impact} \times \left(\frac{\text{Scenario Shock}}{\text{Stated Move}}\right)$$

4. **A move in a direction for which the filing states no figure** takes the figure for the opposite move and changes its sign (section 4).

With one stated move, which is every bundled record except `JPM`, rules 1 and 3 are the scaling this skill always did. `JPM` at +150 bps is halfway between 2,100 and 3,700, so 2,900; at +250 bps it is 1.25 times the +200 bps figure; at -50 bps it is half the -100 bps figure.

$$\text{After-Tax Impact (\$M)} = \text{Scaled Pre-Tax Impact} \times (1 - \text{Effective Tax Rate}_{\text{XBRL}})$$

$$\Delta \text{Diluted EPS (\$/sh)} = \frac{\text{After-Tax Impact (\$M)}}{\text{Weighted-Average Diluted Shares (M)}_{\text{XBRL}}}$$

The effective tax rate and the diluted share count are the XBRL facts of the same filing (`us-gaap:EffectiveIncomeTaxRateContinuingOperations`, `us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding`). Scaling and interpolation are linear. They ignore hedges that reset, rate floors, pass-through to customers and any change in volumes, so a figure that is not `stated` is an estimate by the tool and is labelled as one (`scaled_impact.rate_method`, `oil_method` and `method_notes`).

**When the filed tax rate is not usable.** The effective tax rate is the year's average rate, and it stands in for the marginal rate only in an ordinary year. When the XBRL rate is below 0% or above 50% (a loss or near-breakeven year, a valuation allowance, a one-off item), `fsi_engine.conversion_tax_rate` does not apply it. The after-tax impact and EPS then use the US federal statutory rate of 21%. The holding says so in `conversion_notes` and in `scaled_impact.tax_rate_basis` (`us_federal_statutory_rate`), and the workbook says so in its citation column; `xbrl.effective_tax_rate` still reports the filed rate. The statutory rate is an assumption of this tool, not a figure from the filing: an issuer with a valuation allowance may get no tax benefit at all from a further loss. In the bundled book this applies to `INTC`, whose filed rate is 98.3% (income tax of USD 1,531 million on pre-tax income of USD 1,557 million).

**What a book total adds up.** A total is the sum of the holdings whose filing states a figure that converts to earnings. A holding without one adds nothing: that is the absence of a disclosed figure, not zero exposure. Every surface that shows a total therefore says how many holdings it covers ("5 of 12 holdings"), and the others are listed with the reason.

**EPS as a percentage of fiscal-year EPS** is reported only when reported diluted EPS is positive. A percentage of a zero or negative base is not meaningful, so `eps_pct_of_fy` is then null and a note says why.

## 3. Mandatory `> 2x` Linear-Extrapolation Warning
`Item 7A` disclosures describe a stated hypothetical move with everything else held constant. Whenever a figure is scaled to more than twice the move it is stated for, $|\text{Scenario Shock}| > 2 \times |\text{Stated Move}|$ (for example `+250 bp` on a `100 bp` basis, or `+25%` oil against a one-cent-per-gallon basis), emit `extrapolation_warning = True` so analysts review convexity, cap strikes and fuel-surcharge pass-throughs. The stated move is the one the figure is scaled from: for `JPM`, whose filing states `+200 bps`, a `+250 bp` scenario is 1.25 times a stated move and is not flagged, and `+450 bp` is. A fuel sensitivity stated per cent or per dollar is a small basis, so almost any percent scenario exceeds it and is flagged.

## 4. Mandatory Direction Warning
A passage that states "an increase of 100 basis points would increase interest expense by ..." says nothing about a cut. When a scenario moves a factor in a direction for which the filing states no figure, the tool uses the figure for the opposite move with the opposite sign and emits `direction_warning = True` with the reason in `direction_flags`. The figure is an assumption of symmetry, not a statement of the filing: floors on floating rates, hedges and asymmetric repricing can break it, and `JPM`'s own table shows it (+100 bps: 2.1 billion; -100 bps: (2.4) billion). No warning is raised when the passage states a change in either direction, or when the filing states a figure of its own for that direction.

# MOE Hybrid v1.2

This package is independent of the original MOE pipeline. It reads existing
`data/raw/data_channel.csv`, `data/raw/data_constraints.csv`, and
`data/raw/data_funnel.csv` without modifying them.

## Run

From the repository root:

```bash
python -m pip install -r hybrid/requirements.txt
python -m hybrid.run
```

## Settings

In `hybrid/config/settings.json`:

- `reporting.frequency`: `daily`, `weekly`, or `monthly`.
- `constraints.frequency`: `daily`, `weekly`, or `monthly`.
- Weekly periods begin Monday; monthly periods begin the first of the month.
- Missing funnel actuals for channel days are excluded and audited, not replaced with zero.
- Missing hard minimums are **errors**, not zeros.
- Hard minimums are validated at the selected constraint frequency.

The `constraint_period` field in the raw constraints file is not used to
select frequency in v1.2; the global settings frequency applies to all
channels. This avoids conflicting period definitions.

## Outputs

All written under `hybrid/outputs/`:

- `coverage_report.csv`: included/excluded row and spend coverage by market.
- `excluded_channels.csv`: unmapped and daily target-missing exclusions.
- `validation_report.csv` and `floor_checks.csv`: checks and hard-floor feasibility.
- `features.csv`, `model_diagnostics_daily.csv`, `model_coefficients.csv`.
- `channel_daily_modelled.csv`: daily constrained allocations.
- `channel_report.csv`: aggregated to reporting frequency with CPQS and projections.
- `report.html`: interactive market tabs and reporting periods.

## Interpretation

The model uses exposure and platform-attributed QS as two explanatory signals.
It produces a **constrained historical QS contribution allocation**, not a
causally identified estimate of incremental QS. Last-click floors are business
constraints. Projected OP/CAC use placeholder conversion assumptions until
actual cohort rates are connected. Cost values are in local currency.

Reporting frequency and constraint frequency can differ. A weekly report
under monthly constraints is not guaranteed to meet weekly floors.


### v1.3: insufficient training history
Markets with fewer than `minimum_training_days` target days are skipped rather than stopping the entire run.
`outputs/market_status.csv` lists valid and invalid markets and the number of available days.
The HTML report includes an **Invalid data** tab for each skipped market.
Other markets continue to fit and allocate normally. Global validation errors still stop the run.

## v1.8 Actuals row
The report adds an Actuals row beneath Total for each period, with actual OP and blended CAC (channel spend / actual OP), sourced from data_funnel.csv. Actual QS, CP and OP appear in each period summary. Outputs include actuals_by_period.csv.

## Cohort conversion rates (v1.11)
Default conversion_rate_source is projected_cohort: sum(op_projection) / sum(qs) by market and reporting period. Optional cp_projection enables separate QS-to-CP and CP-to-OP rates; otherwise these are unavailable. Missing or invalid cohort OP uses configured fallback assumptions. Set conversion_rate_source to fixed to use configured assumptions. Shared rates do not independently validate CAC.

## v1.12: Maximum QS constraints
Optional `maximum_source` (`attributed_qs` or blank) and `maximum_multiplier` (nonnegative number or blank) columns in data_constraints.csv. Blank pairs mean unlimited. Caps and 10% discounted hard floors apply at settings.json `constraints.frequency` (weekly by default), not the legacy per-channel constraint_period field. Missing attributed QS for capped channels stops validation. From v1.13, conflicting caps are raised to the adjusted hard floor at constraint-period grain; each override is logged in validation_report.csv. Hard floors exceeding total actual QS still stop validation. Daily cap fields retain configured values. Baseline remains uncapped. Missing channel/day rows are emitted with null observed metrics so allocated QS is not lost. Daily allocations are reconciled to constraint-period totals; daily caps are not enforced independently.

## v1.14 — discount control

Set `discounts.enabled` in settings.json to toggle the same-day redeemed discount proxy. Input `data/raw/data_discount.csv` requires date_day,country_code,brand,discount_pct. Values such as 47.54% or 47.54 are percentage points. Missing values are not zero. Markets with incomplete coverage or constant discount use the original model; see discount_coverage.csv. Duplicate keys and invalid percentages fail validation. Ridge fits a nonnegative discount coefficient; raw contribution is coefficient times discount fraction (relative to zero discount, potentially extrapolated). Reserve this contribution up to daily QS and period QS remaining after hard media floors; allocate the rest using the existing algorithm. Daily media + discount + baseline reconciles to actual QS. Discount is not media spend and is not included in channel CAC. Daily and period CSVs include raw and allocated discount signals; period totals repeat on channel rows, so deduplicate before summing. This is association, not causal impact. Compare runs with enabled true/false; no automatic out-of-sample comparison is included.

# MER v1.17 (MOE Hybrid)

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

All written under a new timestamped run directory, `hybrid/outputs/YYYYMMDD_HHMMSS_UTC/`:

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
`market_status.csv` in the run directory lists valid and invalid markets and the number of available days.
The HTML report includes an **Invalid data** tab for each skipped market.
Other markets continue to fit and allocate normally. Global validation errors still stop the run.

## v1.8 Actuals row
The report adds an Actuals row beneath Total for each period, with actual OP and blended CAC (channel spend / actual OP), sourced from data_funnel.csv. Actual QS, CP and OP appear in each period summary. Outputs include actuals_by_period.csv.

## Cohort conversion rates (v1.11)
Default conversion_rate_source is projected_cohort: sum(op_projection) / sum(qs) by market and reporting period. Optional cp_projection enables separate QS-to-CP and CP-to-OP rates; otherwise these are unavailable. Missing or invalid cohort OP uses configured fallback assumptions. Set conversion_rate_source to fixed to use configured assumptions. Shared rates do not independently validate CAC.

## v1.12: Maximum QS constraints
Optional `maximum_source` (`attributed_qs` or blank) and `maximum_multiplier` (nonnegative number or blank) columns in data_constraints.csv. Blank pairs mean unlimited. Caps and 10% discounted hard floors apply at settings.json `constraints.frequency` (weekly by default), not the legacy per-channel constraint_period field. Missing attributed QS for capped channels stops validation. From v1.13, conflicting caps are raised to the adjusted hard floor at constraint-period grain; each override is logged in validation_report.csv. Hard floors exceeding total actual QS still stop validation. Daily cap fields retain configured values. Baseline remains uncapped. Missing channel/day rows are emitted with null observed metrics so allocated QS is not lost. Daily allocations are reconciled to constraint-period totals; daily caps are not enforced independently.

## v1.15 — partial discount coverage

Same-day redeemed discount proxy: data/raw/data_discount.csv (date_day,country_code,brand,discount_pct). Bare 47.54 and 47.54% both mean 47.54 percent. Duplicate keys and invalid percentages fail validation. Configure discounts.enabled, minimum_days (60), minimum_distinct_values (5). All eligible media training days are retained. Observed discounts are centered around their market mean; missing centered values are zero with a separate unconstrained missingness indicator. This is mean imputation for fitting, not a claim that missing discounts equal zero or the mean. Ridge constrains the discount slope nonnegative. Allocation reserves only positive fitted uplift above the observed mean, zero on missing days; below-mean effects remain in the regression but are not negative allocations. Media floors take priority, and media + baseline + discount reconcile to actual QS. Discount coverage reports observed dates, reference, eligibility reason and fitted slope (QS per unit fraction). Missingness and redeemed discounts may be endogenous; no causal interpretation. Thresholds are heuristic. Full-history fit is descriptive, not out-of-sample validation. Compare enabled/disabled runs separately.

### v1.16 — Discount reporting tab
Reporting-only update. Adds descriptive daily Pearson and Spearman correlations, weekly discount and QS charts, scatter plots, coverage and raw/final discount allocation diagnostics. Missing discounts are excluded pairwise; correlations require at least three matched days and variation in both variables. Markets below regression eligibility remain visible. New CSVs: `discount_relationships.csv`, `discount_weekly.csv`. No regression or allocation changes. Weekly chart totals can include partial weeks. Redeemed discounts do not measure promotional messaging.

## v1.17 — Timestamped output folders
Each invocation creates a unique UTC timestamped folder under `hybrid/outputs/`. Same-second runs receive a numeric suffix. All CSVs and HTML are written there; the absolute output path is printed at startup and the report path at successful completion. Failed runs may retain partial diagnostics. Existing output files and folders are not overwritten or moved. No model changes.

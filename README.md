# MOE (Marketing Optimisation Engine)

MOE takes daily marketing spend and funnel data across Eucalyptus brands and markets and answers one question: **how many quiz starts (QS) should each channel get credit for, and what does that imply for cost per QS, cost per patient and blended CAC?**

It has two parts:

| Part | Location | Status |
|---|---|---|
| **Hybrid allocator** (v1.13) | `hybrid/` | Active. The main product. |
| **Data and early modelling outputs** | `data/` | Raw inputs, planning inputs, and outputs from the earlier pipeline |
| **Old model code** | `archive/` | Frozen v0.1 backups, kept for reference |

> The original "MOE pipeline v1" notebook, `src/`, `tests/`, `config/` and `metadata/` were removed on 15 Dec 2026. `data/engineered/` and `data/outputs/models|predictions` are leftovers from that pipeline and are not produced by anything left in the repo.

---

## Quick start

From the repository root:

```bash
python -m pip install -r hybrid/requirements.txt
python -m hybrid.run
```

Outputs land in `hybrid/outputs/`. Open `hybrid/outputs/report.html` for the interactive report, which has market tabs and reporting periods.

The top-level `requirements.txt` is a superset (pandas, numpy, scikit-learn, xgboost, plotly, matplotlib, jupyter, google-cloud-bigquery, pytest). The hybrid run itself needs only the packages in `hybrid/requirements.txt`.

---

## How the hybrid allocator works

`hybrid/run.py` runs these steps in order:

1. **Load** (`load_data.py`): reads `hybrid/config/settings.json` and the three input files below.
2. **Prepare and validate** (`validate_data.py`): maps channels to constraints and drops unmapped channels and channel-days with no funnel actuals. Each drop is audited and never zero-filled. Then checks that hard minimums exist and are feasible. Any error stops the run.
3. **Coverage** (`coverage_report.py`): reports included and excluded rows and spend by market.
4. **Features** (`build_features.py`): builds per-market daily features from channel exposure and platform-attributed QS.
5. **Fit** (`fit_markets`): fits a ridge model per country and brand market (alpha 100). Markets with fewer than 28 target days are skipped and flagged **Invalid data** rather than stopping the run.
6. **Allocate** (`allocate_qs.py`): splits actual QS across channels plus a baseline. It respects the hard floors, which are last-click, HDYHAU or code-based minimums, discounted by 10% tolerance. It also applies optional caps, reconciled at the constraint-period grain (weekly by default).
7. **Project** (`project_outcomes.py`): converts allocated QS to CP and OP and computes CPQS, CPCP, CPOP and CAC.
8. **Report** (`build_report.py`): writes the HTML report. It includes an Actuals row (actual OP and blended CAC) under each period's Total.

### What the numbers mean

The result is a **constrained historical QS contribution allocation**. It is not a causal estimate of incremental QS. Last-click floors are business constraints. Projected OP and CAC use the conversion rates described below. Costs are in local currency.

---

## Inputs

### `data/raw/` (used by `hybrid/`)

| File | Grain | Key columns | Coverage |
|---|---|---|---|
| `data_channel.csv` | country × brand × day × channel | `spend_local, impressions, attributed_qs, minimum_qs_source, minimum_qs` | AU (hers, hims), DE (hims, juniper), ES (juniper), GB (hers, hims). Earliest start 2023, latest 14 Dec 2026. |
| `data_constraints.csv` | channel (17 rows) | see below | n/a |
| `data_funnel.csv` | country × brand × day | `qs, cp, op, cp_projection, op_projection` | 1 Jan 2025 to 13 Dec 2026. The target for the model. |

**`data_constraints.csv`** has one row per channel:
`channel, enabled, model_group, exposure_metric, attributed_source, minimum_source, minimum_multiplier, constraint_type, constraint_period, constraint_weight, maximum_source, maximum_multiplier`

- `exposure_metric` is `impressions` for performance and social channels and `spend` for offline, affiliate and sponsorship channels.
- `minimum_source` is one of `last-click`, `hdyhau` (how did you hear about us) or `code`. Today every channel is a `hard` floor with multiplier 1.
- `maximum_source=attributed_qs` caps `search_brand`, `search_nb`, `search_pmax` and `search_shopping` at 1× their platform-attributed QS. Blank means unlimited.
- `constraint_period` is ignored in v1.2 and later. `settings.json` sets the frequency globally.
- Channels covered: meta, tiktok, search (brand, nb, pmax, shopping, bing, dg, youtube), reddit, snapchat, affiliates, display, tv_vod, audio, ooh, article, sponsorship.

### Other `data/raw/` files (not read by `hybrid/`)

| File | Grain | Contents |
|---|---|---|
| `data_media_inputs.csv` | day | Wide `spend_*` columns by channel. Spans 2024-01-01 to 2026-12-31. |
| `data_digital_platforms.csv` | day × platform × channel × metric | Platform-reported `clicks, cp, impressions, qs, spend` for bing, google, meta, tiktok. 1 Dec 2025 to 8 Nov 2026. |
| `data_attribution.csv` | day × platform × channel × metric | `last_click_sessions / qs / cp` by source (ai_tools, crm, direct, google, meta, organic, referral, tiktok, other). 10 Apr 2025 to 8 Nov 2026. |
| `data_external.csv` | day × metric | `avg_gross_order_revenue, avg_net_order_revenue, avg_discount, discount_pct_of_revenue, market_impressions`. 3 Feb 2024 to 8 Nov 2026. |
| `data_funnel_cohorted.csv` and `data_funnel_uncohorted.csv` | day | Funnel stages `us, qs, qc, qe, cp, op, rv`. The cohorted view attributes outcomes back to the quiz-start date. About 637 days each. |
| `data_dates.csv` | day (2020 to 2035) | Calendar dimension: week, month and quarter keys, UK bank holidays, days to Christmas and Black Friday, trend terms, and day-of-week sin/cos. |

### `data/planning_inputs/`

Forward-looking plan data, not yet wired into `hybrid/`:

- `budgets.csv`: monthly budget by total, media, search, YouTube, Meta, TikTok, Reddit, TV, VOD, OOH and creator. Starts Jan 2026.
- `targets.csv`: monthly targets for uncohorted QS, uncohorted OP and media budget.
- `flighting_profiles.csv`: daily weights that spread a monthly budget across days (for example `standard_monthly`), keyed by `days_in_month` and `day_of_month`.

### `data/outputs/` and `data/engineered/` (legacy pipeline)

- `validation_report.csv`: 51 checks on the raw files, all passing at last run.
- `engineered/data_features.csv`: daily feature table (spend, external, lag, rolling and log features). It begins in 2020 and is empty until the data starts.
- `outputs/models/`: saved models (`qs_ridge.joblib`, `qs_hist_gradient_boosting.joblib`), the feature list, permutation importances and a model comparison.
- `outputs/predictions/qs_predictions.csv`: 90 days of actual vs predicted total QS.

---

## Configuration (`hybrid/config/settings.json`)

| Setting | Default | Meaning |
|---|---|---|
| `channel_file`, `constraint_file`, `target_file` | `data/raw/...` | Input paths, relative to the repo root |
| `target_qs_column`, `target_date_column`, `target_filters` | `qs`, `date_day`, `{}` | Which column and slice to model |
| `ridge_alpha` | 100 | Ridge regularisation |
| `minimum_training_days` | 28 | Markets with fewer days are skipped |
| `baseline_prior_share`, `baseline_weight`, `channel_signal_weight` | 0.15, 0.5, 1.0 | Allocation tuning |
| `reporting.frequency` | `weekly` | `daily`, `weekly` or `monthly`. Weeks start Monday. |
| `constraints.frequency` | `weekly` | Grain at which floors and caps are enforced |
| `minimum_qs_tolerance` | 0.1 | Hard floors are discounted by 10% |
| `conversion_rate_source` | `projected_cohort` | `projected_cohort` uses Σ`op_projection` / Σ`qs` per market and period. `fixed` uses the defaults. |
| `default_qs_to_cp`, `default_cp_to_op` | 0.15, 0.75 | Fallback conversion assumptions |
| `cohort_conversion_file` | `null` | Optional CSV: `country_code, brand, problem_type, qs_to_cp, cp_to_op` |
| `strict_validation`, `unmapped_channel_policy`, `missing_target_market_policy`, `validation.*` | | How missing or unmapped data is handled |

A weekly report under monthly constraints is not guaranteed to meet weekly floors. Keep the two frequencies aligned unless that is intended.

---

## Outputs (`hybrid/outputs/`)

| File | Contents |
|---|---|
| `report.html` | Interactive report with market tabs, reporting periods and an Invalid data tab per skipped market |
| `channel_report.csv` | Per channel and period: allocated QS, CPQS and projected CP, OP and CAC |
| `channel_daily_modelled.csv` | Daily constrained allocation |
| `actuals_by_period.csv` | Actual QS, CP and OP by market and period |
| `features.csv`, `model_coefficients.csv`, `model_diagnostics_daily.csv` | Model inputs and fit |
| `market_status.csv` | Valid or invalid per market, with available days |
| `coverage_report.csv`, `excluded_channels.csv` | Audit of rows and spend dropped |
| `validation_report.csv`, `floor_checks.csv` | Validation messages and floor feasibility |

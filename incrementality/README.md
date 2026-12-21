# MOE incrementality V1

Copy this entire folder into the MOE repository root, next to `hybrid` and `data`. Run from the MOE root in VS Code terminal. No changes to MER required.

## Setup (macOS)

```sh
python3 -m venv incrementality/.venv
source incrementality/.venv/bin/activate
python -m pip install -r incrementality/requirements.txt
```

Install R (if not already installed): `brew install r` (requires Homebrew), or use https://cran.r-project.org/ . Then install the original Google R package:

```sh
Rscript -e 'install.packages("CausalImpact", repos="https://cloud.r-project.org")'
python incrementality/run.py
```

Python orchestrates the original R CausalImpact model, avoiding TensorFlow/Python 3.13 compatibility issues. R package installation and execution have not been verified in the authoring environment. For a quick Python-only diagnostic:

```sh
python incrementality/run.py --engine ols
```

OLS is not CausalImpact; its daily intervals assume independent errors and are not suitable for causal significance claims. No cumulative interval is reported for OLS.

## Inputs

Default `data/raw/data_geo_targets.csv` relative to MOE root. Override with `--data-dir PATH`. Required columns: date_day,country_code,brand,problem_type,region,cp,qs,op. One row per date/scope/region. Common aliases are supported; her/hers are mapped together. Region labels are lowercased and punctuation/spaces replaced with underscores. Missing dates are not treated as zero. Explicitly include zero counts when known. Verify regional definitions and that all days including Dec 20 are complete. No personal data needed.

The supplied experiment config is preserved. Media and dates files are not consumed in V1; review them manually for spillover, concurrent interventions, calendar effects and actual incremental spend. The spend in config is used for point-estimate cost calculations only.

## Method

Select one eligible control per metric using a chronological pre-period holdout, ranking regression forecast RMSE (with weekday and trend terms). This is a simple screening heuristic, not a guarantee of causal validity or optimal BSTS control selection. Exclude treatment and configured excluded regions; require complete observations. Refit using full pre-period; original CausalImpact uses weekly seasonality and 5,000 iterations. The intervention and lag window are evaluated jointly. Results are exploratory, particularly with 43 pre-days and seven post-days. No placebo testing, power analysis or multiple-testing correction yet. Do not interpret absence of detected lift as proof of no effect. Control selection uncertainty is not included in intervals.

## Outputs

Open the printed `outputs/<experiment_id>_<timestamp>/report.html` in a browser. Keep its sibling PNGs with it. Includes actual/counterfactual, incremental counts, relative lift, cumulative interval (R only), configured spend per incremental outcome, control rankings, daily series and R summaries. Errors are shown in report and return nonzero exit status. A missing metric does not prevent other metrics running. The live repository schemas could not be inspected; adjust aliases if necessary.

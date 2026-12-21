# MOE Incrementality V2 — Ridge
From MOE root, activate your existing Python environment and run:

    python -m pip install -r incrementality/requirements.txt
    python incrementality/run.py

No R or Homebrew. Keep shared data in data/raw. Optional --data-dir and --config override paths. Each enabled experiment writes a timestamped folder; report.html embeds charts and diagnostics. Back up existing outputs and custom config before replacing V1. The bundled config uses GB/hers/WEIGHT_LOSS and the supplied dates.

All complete, nonconstant eligible control regions are used jointly; excluded and treatment regions never enter the model. Features are standardised within each training fold. Alpha is chosen by expanding-window seven-day CV (up to eight folds); calendar-only Ridge is a benchmark. Final fit uses only configured pre-period. Calendar features are allowlisted; media is diagnostic only. Missing outcomes are not zero-filled. Region aliases are limited; inspect exclusions and control table.

Historical placebo windows are nonoverlapping evaluation windows with the same training length and measurement horizon, independently tuned, up to 100 windows. Training windows may overlap. They use the final eligible donor set; verify historical interventions and comparability. Empirical error intervals are withheld without sufficient windows (40 for 95%, subject to rounding); they are not causal confidence intervals. No formal significance or power claim. Short training and campaign windows are flagged. Pre-period plotted predictions are fitted, not out-of-sample. No automatic causal claim or forecast clipping. Verify media delivery, concurrent changes, geographic spillover and data freshness. Configured spend is not inferred from media.

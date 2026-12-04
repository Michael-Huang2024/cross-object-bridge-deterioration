# New randomized developer comparison

Original workspace: `D:/P2_0927_01`. This directory is a wholly new developer experiment. It is not an update or rename of the prior quick comparison, D00, R1, or the original controlled experiments.

## Read first

- `quick_direction_report_zh.md`: actual final errors, paired comparisons, limits.
- `data_feasibility_report_zh.md`: random population, qualification gates, window support.
- `protocol_frozen.md`: group definitions, observation generation, loss, leakage boundaries.
- `frozen_config.json` + SHA: data and model design frozen before generation.
- `budget_frozen.json` + SHA: common update limit frozen after discarded GPU timing, before comparison training. Together these two files define the effective configuration; the original first-phase file intentionally retains its pending-budget note rather than being overwritten after training. `effective_config.json` is a derived convenience view.

## Files and isolation

`source/complete_source.npz` contains complete newly generated latent/noisy values and parameters. `visible/database.npz` contains only masked values (NaN outside the final mask), the independent reason masks, configuration, identity and schedule. Only `prepare.py` reads the visible package to construct `cache/train_*` and `cache/validation_*`. `train.py` reads those caches and training statistics, never the complete source or retained-test evaluation data. No test cache exists.

`object_plan.csv` records the one-time, fixed object plans. `variable_combination_counts.csv` lists all32 combinations, including zero-count patterns. The five-bit integer pattern uses Deff as the least significant bit; `variables` is the explicit unambiguous channel list. Block selection is independent Bernoulli0.5 per object, not an exact250-object quota; the realized count is recorded in `mask_probability_realization.json`. Point deletions are shared across measured variables at a visit; there is no additional independent channel-time dropout.

The independently generated source uses the original formula with T720, so it makes no historical-prefix recovery claim. The original source code is not changed. `snapshots/source_simulator.py` captures the exact draws/parameters used. No complete age0 observation exists. Model month1 corresponds to original-style loop index0 after one state update. IDs index records and do not enter predictors.

Reference provenance for every retained query is `cache/<partition>_<arm>/source_object.npy` and `source_time.npy`, shape(query,9,5), with −1 for missing. All other cache fields are NPY, memory mapped by the loader. The `counts` and `reference` fields record donor count and aggregated staleness. G0 has constant missing reference features.

`init_*/G*/best.pt` and `last.pt` are development weights only. Each folder contains logs, history, and validation predictions with object,cell,window,origin,horizon,target keys, true visible labels and label mask. Missing truth stays NaN. No retained-test predictions are created. The best checkpoint uses common visible T validation, including G55.

## Environment and commands

Runtime: `C:/Python314/python.exe`; environment details in `hardware_environment.json`. CUDA is mandatory. No dependencies were installed. PNG learning curves use Matplotlib; CSV/JSON and NPZ/NPY use the existing NumPy/pandas libraries.

Actual command sequence from project root (already completed; do not rerun build/train into this completed directory):

```powershell
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/build.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/prepare.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/document.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/train.py benchmark
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/additional_checks.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/train.py train
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/analyze.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/finalize.py
& C:/Python314/python.exe -X utf8 -B outputs/quick_new_direction/20261008_144752_ET/refresh_manifest.py
```

Build/cache/train contain overwrite guards. For an explicitly authorized future reproduction, copy only these local scripts and adapter to a new directory at `outputs/<experiment>/<timestamp>/`. Keep the same seeds. Re-run build,prepare,document,additional_checks. To reproduce the exact frozen update cap, copy this run's `budget_frozen.json` and SHA into that new directory and invoke training; do not silently remeasure and change the cap. For a new hardware-timing experiment, run benchmark first and record its different budget as a different run. No old weights are loaded. PyTorch's recorded cuDNN interpolation backward warning means bitwise retraining is not guaranteed.

To recompute metrics only, `analyze.py` uses saved validation predictions and cache metadata, without invoking TFT. It writes this run's derived result files; copy the run to a separately authorized analysis directory if preserving its output manifest is required.

## Interpretation

`metrics_by_arm_target.csv` reports each initializer, group, target and horizon, including pooled residual RMSE/MAE. `paired_improvements.csv` uses100×(control−experiment)/control; zero denominators are NA. `initialization_summary.csv` describes two initializations of ONE dataset, not independent generated populations. All ages are model months and error units are simulation units.

The fixed actual-U subgroup requires both U variables to have causal G2 donors. Age groups use origin ages1–240,241–480,481–720; horizons crossing a boundary remain assigned to the origin group. Empty groups remain NA. Loss averages supported per-variable pooled-horizon RMSE, not raw-unit variables. G55's U evaluation is auxiliary on the same E3 validation list.

The no-reference baseline is this development implementation choice. G2/G0 tests only external specified-U assistance under fixed own history/supervision. G5/G2 changes own variables, donor information and supervision simultaneously. G55/G5 changes output task and label support. Validation is also used for model selection. None of these results establishes independent-test performance, causal effects, or real-bridge validation.

Local progress is updated at validation checkpoints and every15minutes; offline chat notifications are not promised. The original all-file SHA list covers2305preexisting files (exact totals in final status), excluding VCS/dependency caches and this new directory; it is a checksum inventory, not a backup.

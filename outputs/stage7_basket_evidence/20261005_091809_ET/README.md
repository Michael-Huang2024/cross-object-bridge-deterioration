# Stage7 D00 basket evidence

Read-only analysis of frozen Stage4B/5B/6 files. No training, inference, model imports, data regeneration or new scenarios. Six separately labelled composition datasets (101 development + five formal seeds); error statistics use only the five formal seeds. All numerical exports retain17 significant digits where applicable.

## Reproduce

Copy `analyze_stage7.py`, `report_and_figures.py`, `run_stage7.py`, `finalize_stage7.py` and this README into a new timestamped directory under `D:\P2_0927_01\outputs\stage7_basket_evidence\`. Run the new directory's entry script. A completed output directory is protected by an assertion; never replace the original Stage7 run or its input files.

```powershell
& 'C:\Python314\python.exe' -X utf8 -B '<new directory>\run_stage7.py'
# Inspect all three PNGs and the PDF-rendered previews, then:
& 'C:\Python314\python.exe' -X utf8 -B '<new directory>\finalize_stage7.py' --visual-reviewed
```

Use a timestamp directory named `YYYYMMDD_HHMMSS_ET` for elapsed-time metadata. Existing NumPy, pandas, Matplotlib and PyMuPDF only; no dependencies installed. Original run analysis/render commands used the same two component scripts sequentially, followed by final visual review and packaging. The report renderer may be rerun for document corrections without recomputing statistics.

## Files and statistical meaning

- `dataset_composition.csv`: each dataset, partition, A/B use; object/cell/grid/visits/band/interval/count composition. `supervision_and_reference_usage.csv` separates visible B supervision from potential donor objects and fixed independent test queries.
- `variable_subset_counts.csv`: exact measured subsets with object denominators. `missingness_summary.csv`: each channel and combined scalar slots, full720 versus assigned240-month denominators. True zeros remain visible.
- `missingness_reason_counts.csv`: overlapping independent reason masks, never add them. `ordered_mask_reductions.csv`: explicit fixed-order disjoint incremental reductions.
- `paired_errors_by_seed.csv`: actual errors, absolute and relative paired differences at full precision. `paired_error_summary.csv`: seed means/SD/median/min/max and positive count, plus separately labelled relative change of mean errors. `leave_one_seed_out.csv`: descriptive four-seed sensitivity, without refitting or seed exclusion.
- `conditional_cell_bootstrap.csv`: each seed and equal-five-seed mean; RMSE matched versus self only; absolute/relative conditional intervals. `statistical_protocol.md` documents exact RNG and assumptions. `cell_sufficient_statistics.csv`, `bootstrap_cell_draws.npz`, per-seed RNG JSONs and `bootstrap_mean_effect_draws.csv.gz` reproduce the10,000 draws. Wrong-reference cross-cell connections preclude applying these intervals to matched versus wrong.
- `mask_example_selection.csv` and mask-only `mask_example_data.npz`: fixed plan/missing-type/ID selection; no forecast-error selection. Nine development examples do not represent all populations. Complete source and hidden measurements are not embedded.
- `figs`: exactly three scientific figures, PNG/vectorPDF; PDF QA preview PNGs are local review artifacts and excluded from ZIP. Captions and plot data supplied.
- `input_manifest.csv`: before hashes and historical manifest gates. `protected_inputs_final.csv`, `delivery_status.json` and `zip_verification.json`: final source checks and package verification. Hash scope is the files read in this analysis, not a full baseline backup.

The ZIP includes only new Stage7 reports, summary tables, small mask examples, bootstrap resamples, scripts and figures. No weights, full source data, original prediction arrays, large prediction long tables or backups. ZIP SHA lives in external `zip_verification.json` to avoid recursive archive hashes; QA previews are excluded. `output_manifest_sha256.csv` excludes its own hash and the subsequently created ZIP verification record. No significance stars or p-value-driven analysis choices.

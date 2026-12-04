# Stage6 D00 results analysis

Only fixed Stage5B saved predictions, independent saved noisy test truth, frozen object plans/query/donor metadata, existing saturation CSV diagnostics and design/protocol files are read. No model/checkpoint loading, torch import, inference, training, data regeneration, mask modification or scenario generation. Original files are SHA checked before/after. This directory is independent of baseline and Stage5B.

```powershell
& 'C:\Python314\python.exe' -X utf8 -B 'D:\P2_0927_01\outputs\stage6_d00_results\20261005_081948_ET\run_stage6.py'
```

To reproduce, copy the three Python scripts plus README into a new uniquely named Stage6 directory and execute its run_stage6.py. analyze.py refuses to overwrite existing main_metrics.csv. report_and_figures.py may be rerun locally to render already computed results. Frozen original sources are never edited. Existing dependencies only (NumPy, pandas, Matplotlib, PyMuPDF); no installs.

main_metrics.csv and paired_improvements.csv contain complete seed/target/horizon and pooled RMSE/MAE; aggregate_improvements.csv and arm_summary.csv report mean/sampleSD and positive seed counts independently by metric. subgroup_metrics.csv, subgroup_paired_improvements.csv and their summaries preserve one-factor post-test exploratory groups and support counts, with NA for unsupported or undefined ratios. Assigned age groups use object plan record ranges, not data-driven cut points. Complete test noisy targets are evaluated even when not configured measurable by the object. Zero denominators are undefined with no epsilon. CSV reconciliation uses1e-12 solely for serialized numerical values; identity and truth alignment is exact.

Three scientific figures are exported PNG/vectorPDF with source tables in figure_data, English captions and PDF-rendered previews. Figures2 SD bars are between-seed sampleSD, notCI. No p-values or confidence intervals. A final visual inspection follows automatic PDF/text checks. Input and output hash manifests record scope; they are not a full baseline backup. delivery_status.json is a post-manifest completion record.

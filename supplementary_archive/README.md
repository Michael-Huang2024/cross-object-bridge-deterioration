# Paper 2 — Supplementary data and code archive

Derived data and scripts behind Supplementary Sections S11.13 and S13–S18 and the corresponding main-text tables
(Tables 6–7, 11, 14–19). No model was retrained; all values come from frozen-model inference or re-analysis of the
archived study outputs (simulated sources, checkpoints and predictions), which are described in Supplementary Section S11.
`manifest.csv` lists every file with its size and SHA-256 hash.

| Folder | Supplementary / main-text use | Contents |
|---|---|---|
| analysis_plan/ | Section S11.13 | Analysis plan v1.0 (draft) and v1.1 (locked before results), written in Chinese |
| S13_S14_object_level/ | Table S18; main-text Tables 6–7, 11, 14 | Object- and run-level paired gains of the independent evaluation; nine-run classes; group-bootstrap intervals; transport-free stratum; objects worsened in all nine runs |
| S14_D00/ | Tables S19–S19c; main-text Table 16 | D00 per-object pairs; distributions and cell-bootstrap intervals by seed; largest adverse objects; object characteristics; all 315 seed-level association coefficients (Table S19b full); Damage-stage results |
| S15_similarity/ | Table S20; main-text Table 15 | Object-level training and reference distances; all 54 similarity coefficients with intervals; thresholds (ρ, IQR) |
| S16_replay/ | Tables S21–S21a | Array-level SHA-256 checks of reconstructed inputs; run-level replay against archived error summaries; re-scored object error sums; re-scored contrasts |
| S17_grid/ | Table S22; main-text Tables 18–19 | D00 four-cell scoring by seed and summary; target alignment check |
| scripts/ | all of the above | Analysis scripts (Python 3; numpy, pandas, scipy; inference with pytorch-forecasting 1.8.0 and torch 2.13 CPU) |

Verification scope: prediction-level replay (tolerance 10⁻⁶) was checked for one complete G5 run; the other 53 runs were
checked at the level of object error sums and record counts (`S16_replay/replay_check_vs_archive.csv`).

## Reproducibility scope and external dependencies

What this archive supports:

- All CSV, CSV.GZ and JSON files can be inspected directly and compared with the tables of the article and the Supplementary Material (folder-to-table mapping above).
- The analysis plans and scripts document how the derived results were produced.

What it does not support:

- **No script in `scripts/` runs on this archive alone.** Each script reads inputs from the original internal study archive: simulated source blocks, evaluation caches and manifests, D00 test targets and archived predictions, and the 54 frozen noise-matrix checkpoints. None of these inputs is included.
- `infer_cpu.py` (line 4) and `run_all_inference.py` (lines 1–2) contain hard-coded absolute paths of the original analysis environment (`/mnt/user-data/uploads/P2_0927_1113/...`, `/home/claude/p2`). The other scripts take their input and output folders as command-line arguments, but those folders must contain the internal-archive inputs named above.
- Without checkpoints, source arrays and archived predictions, the archive does not allow independent retraining, frozen-model inference, or regeneration of the derived CSV files. It also contains no editable figure source files.
- Prediction-level replay was verified for one of the 54 runs; the other 53 runs were checked through object-level error sums and record counts (`S16_replay/replay_check_vs_archive.csv`).

Software used in the original analysis environment, recorded for information only and not tested as an independent installation: Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18; frozen-model inference with pytorch-forecasting 1.8.0 and torch 2.13 on CPU.

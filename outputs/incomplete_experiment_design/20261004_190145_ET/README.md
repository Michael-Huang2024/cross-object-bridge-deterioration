# Stage4A: common heterogeneous incomplete-record database design

This is a design/mask precheck, not a formal numeric training dataset. D00 is one joint database per500-object population. Five formal seeds remain distinct populations;101 is development only. Source data, checkpoints, historical outputs, backups, stage1–3 and manuscript are read-only.

## Reproduce in a fresh version

Use existing Python/NumPy/pandas, no installs:

```powershell
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\incomplete_experiment_design\20261004_190145_ET\run_all.py' --output 'D:\P2_0927_01\outputs\incomplete_experiment_design\NEW_UNIQUE_VERSION'
```

Replace NEW_UNIQUE_VERSION with an unused directory name. No existing config or mask file is overwritten. All output writes are restricted to the specified design directory. No simulator or training module is imported. Numeric input loading is limited to `seed_101/monthly_source.npz::noisy` for standalone causal preprocessing tests. Formal data files are hashed but their trajectory fields are never deserialized; formal reads use object identity/configuration metadata. Script source hashes are frozen in the recommendation.

Order: verify source SHA → write candidate config → seed101 mask-only candidate-history comparisons → freeze recommendation/SHA → seed101 preprocessing checks → six-seed metadata/mask counts → final hash check and reports. No recommendation is changed after formal prechecks.

## Exact mask schema

`masks/seed_<s>/<condition>.npz` contains only identities, ages, plans, masks and fixed wrong-cell map. NumPy arrays:

- `within_age_range`, `scheduled_observation`, `random_point_dropout`, `block_dropout`: [500,720] boolean.
- `variable_measured`: [500,5] boolean, constant over time, channel order Deff/Jcl/Csurf/Crebar/Damage.
- `final_observed`: [500,720,5] boolean = within & scheduled & variable & ~point & ~block.
- `random_point_dropout` stores the preassigned threshold outcome on every grid row; it only removes a visit when scheduled and within range. Multiple cause flags may overlap, including outside record bounds. Block flags are confined to assigned within-record60-month blocks.
- `query_eligible`: [500,720] boolean; only B objects and origins whose full history grid and3 future months lie within record bounds. This is identical across methods, independent of observed values/counts/donors. No training tensors or target values are stored.
- `record_start/end`, `interval`, `phase`, `point_probability`, `block_start`: [500]. A block_start of−1 means no block.
- `wrong_cell`: [50], fixed same-partition derangement; no target matching. Wrong references exclude the query object's within-cell slot from the source cell.
- `age_months`:1..720; original step index=age−1. Original IDs andkind/cell are retained; key=(dataset_seed,original_object_id,age_months).

`*_object_plans.csv` provides exact per-object age/frequency/variables/configuration. `*_scheduled_visits.csv.gz` enumerates actual planned times and overlapping loss flags, plus final visibility per variable; no measurement values. Structural off-age and unscheduled rows remain available in the720-row masks, even though the visit list omits non-visits. `record_type_summary.csv` shows heterogeneity within the same D00 population, not separate homogeneous training populations.

Window feasibility rows with stage=development cover4 candidates on D00 seed101; recommended_development/formal_metadata_only cover the frozen recommendation. `development_window_strata.csv` isolates interval×point severity with actual block loss retained. Coverage is descriptive, not a prediction-performance estimate. No GPU duration is estimated.

Full protocol, implementation gates and supervisor requirement mapping are in the Markdown reports and `supervisor_requirements_traceability.csv`. Complete noisy is reserved for the future independent evaluator and masked data construction; latent is not a model input. Current old models are not asserted to implement age or masked losses.

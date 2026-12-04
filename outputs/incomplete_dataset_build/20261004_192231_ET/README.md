# D00 Stage4B build and data interfaces

Only D00; no scenario resampling, no E01–E05/R00, no models/optimizer/training. Six separate populations. Source values are simulation units and ages are conventional model months. Original B objects alone are supervised targets; A and B peer records can donate visible channels.

## Reproduction

Existing Python3.14, NumPy/pandas/PyTorch; no installation:

```powershell
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\incomplete_dataset_build\20261004_192231_ET\run_all.py' --output 'D:\P2_0927_01\outputs\incomplete_dataset_build\NEW_UNIQUE_VERSION'
```

Use a fresh version. Config and seed directories refuse overwrite. Scripts write only under outputs/incomplete_dataset_build. `build.py` checks frozen source/design hashes, freezes build/loss definitions before numeric construction, masks source noisy, exports visible and isolated test data. `validate.py` uses exact array checks plus seed101 memory perturbations and hand tensor autograd tests, never a TFT. `finalize.py` rehashes protected files and writes reports/manifest. Failed versions remain available; no tolerance relaxation or mask changes.

## Readers (from this script directory)

```python
from interfaces import QueryDataset
train = QueryDataset('.../seed_101', 'train', 'matched_basket')
features, (target_values_normalized, target_observed_mask), query = train[0]
test_inputs = QueryDataset('.../seed_101', 'test', 'matched_basket')
features, no_labels, query = test_inputs[0]  # no_labels is None
```

Methods: self_only/matched_basket/wrong_basket. Training and validation default to the same stored active-supervision list across methods; `active_only=False` allows examining excluded rows without treating their placeholders as supervision. Test filtering is forbidden. Features are NumPy arrays, float64; a future minimal TFT adapter must explicitly batch/cast and select named fields, never feed provenance IDs or label masks as predictors. Feature schema lists all positions. No repeated60-month windows are stored: shared500×720 arrays and on-demand slices.

For a loss fixture or future integration, `masked_loss.masked_rmse(pred,target,mask)` returns a scalar and component accounting. Always honor `skip_update`; this includes skipping optimizer weight decay for empty batches. `EpochAccumulator` accumulates SSE/effective counts and raises on missing epoch support. It does not average batch RMSE. No model/optimizer was constructed in this stage.

Offline test truth is under `isolated_evaluation/seed_*/test_truth.npz`, outside ordinary seed packages. Only `evaluation_only.EvaluationReader(..., purpose='offline_test_evaluation')` provides the explicit evaluator API. Normal input/supervision loaders reject that role. Do not import this reader into fitting or checkpoint selection. This separation is logical, not filesystem access control.

Visible common NPZ contains only masked values, masks, static approved fields, identities, age/schedule and frozen wrong-cell mapping. `frozen_masks.npz` and object plans preserve overlapping causes; future realized missingness is metadata, not decoder input. Complete noisy/latent are never backup fields in these packages. Full source paths/hashes are separately recorded in source_provenance.csv. No full validation truth is exported.

Query ID=(dataset_seed,window_id), window_id=original_object_id*720+forecast_origin; origin is original0-based simulation index, age=origin+1. Inputs cover origin−59..origin; targets origin+[1,2,3] and channels[2,3,4]. Donor timestamps are0-based, missing−1; source_age_months is index+1 for valid sources,−1 otherwise. Nine IDs are the fixed potential pool; validity is channel-specific. Invalid source times never index measurement values.

All losses/gradient checks are hand or fixed-residual development fixtures, not model predictions or performance metrics. Data/schema verification does not establish model age benefit. The next authorized step would be minimal seed101 TFT integration checks, not immediate formal training.

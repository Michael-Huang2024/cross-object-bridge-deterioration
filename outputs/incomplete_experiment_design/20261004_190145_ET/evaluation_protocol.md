# Evaluation and supervision protocol

## Three boundaries

1. **Visible history:** D00 records only final_observed values; no latent and no complete-noisy lookup outside the mask. 60 consecutive monthly grid rows ending at origin age a; origin-month observations are included. Targets are a+1,a+2,a+3 model months, never three next scheduled inspections. Grid gaps stay in place.
2. **Train/validation labels:** for each original B and each of9 target/horizon cells, include only an actual final_observed measurement. Missing targets have finite computational placeholders plus a separate boolean label mask; a placeholder is not supervision. Zero-label windows are counted, and excluded from the training/validation loss only, never from test queries. No complete noisy for training, interpolation, validation labels or checkpoint selection.
3. **Independent test truth:** a separate evaluator reads complete noisy for the fixed test queries, including unmeasured target channels. This is privileged synthetic offline evaluation, not observed field validation. Do not hand this source handle to a model, scaler or loader. Latent is excluded from the primary evaluation.

## Query identity and ages

Query key=(dataset_seed,original_object_id,origin_age,horizon,target). Targets remain all300 original B objects, with60 B per test partition. Keep a global query universe origin age=60..717. A scenario is eligible when its full history grid and all3 future months are within the object's fixed record range. No eligibility filter uses observed counts, donor presence or y values. Its primary query set is identical across all methods. D00 has equal240-month records at1–240/241–480/481–720, so each object has240-L-2 eligible origins. Coverage outside the eligible range is reported as unavailable, not silently deleted.

All720 monthly rows remain in source/mask files. Cross-condition comparisons must use query_overlap.csv and additionally report the exact intersection of query keys. E01 versus D00 changes age composition; only the early-band objects have overlapping queries. Pooled errors on different ages cannot be a pure missingness effect. R00's broader age coverage and record length also preclude that interpretation. Do not remove late Damage records or replace the designated Crebar focus because Damage error is small.

## Normalization and loss recommendation (implementation choice)

Input scalers: per variable, unique actually visible training-partition object-month values, with a fixed shared scaler rule across three learned methods. Target center/scale: unique training B object-month target labels reachable by at least one eligible training window and final_observed, independently by target. Deduplicate overlapping-window labels for fitting. Standardize only with those statistics. No support is a blocking target, never filled from val/test. Constant scale: record constant target and use scale1.

For target j and horizon h, accumulate SSE_jh=sum(mask_jh*(prediction_jh-normalized_target_jh)^2) and N_jh=sum(mask_jh). Joint loss/validation criterion is equally weighted masked RMSE over3 targets and3 horizons: (1/9)sum_jh sqrt(SSE_jh/N_jh), where epoch-level support must be positive for all9 components. Do not count zero placeholders or use sequence length as denominator. In minibatches, absent components contribute no gradient; use observed-component accounting and an explicitly tested strategy to approximate the same fixed epoch objective without overweighting frequent targets. An all-empty batch is skipped. This exact denominator/gradient behavior must be validated before training; this round does not implement training loss. Checkpoint selection uses the observed-label-only epoch joint criterion; target-specific masked metrics also logged. Retain max100 epochs/patience10 and existing model hyperparameters as continuity defaults, not a new hyperparameter search.

Primary test summary remains Crebar pooled three monthly horizons RMSE in simulation units. Report all3 targets, each horizon, MAE as secondary; correct versus self and correct versus wrong, absolute and relative changes. Equal method queries and labels; no model-specific filtering. Describe five independent regenerated populations/seeds, not independent overlapping windows. Test cell is the cluster unit for any later paired uncertainty analysis; no statistical tests computed here.

## Four fair methods

- SELF_AVAILABLE: all own actually observed channels, masks, recency, age, original configuration. It is **not 3D-only** when own AB is measured.
- MATCHED_BASKET: identical own input + other9 same-cell objects' allowed observations. Reference can include B peers, but never query object's labels or future peer measurements.
- WRONG_PARTITION_SAFE: same input slots and9 potential donors from a fixed wrong cell in the same partition. Exclude peer with same original within-cell B slot to preserve4A+5B potential pool; map is a deterministic random cycle, no fixed points. Actual per-channel counts/ages need not match and are explicitly audited; no claim of strict availability-matched control. No mapping uses targets or similarity.
- PERSISTENCE_UNTRAINED: plan only; per target use last own observed value inside history; no own history uses the train observed-label mean for that target. No complete-noisy fallback. It has not been run this round.

All three learned methods should use the same planned tensor dimensions and backbone/init/budget; Self sets reference values/counts to0 and missing flags to1. Whether parameters are exactly identical must be checked when the new adapter is implemented, not asserted now. Wrong/Matched references use the same training-visible scaling rule. Original A0/A1/A2 checkpoints, inputs and results remain historical and untouched; R00 is a new protocol, not confirmation A1.

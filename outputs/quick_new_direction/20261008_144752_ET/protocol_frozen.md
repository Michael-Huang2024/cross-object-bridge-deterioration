# Frozen new development protocol

This is one NEW synthetic developer population, not D00, R1, or a renamed prior run. The supervisor requested comparison of filtered records and the data basket. Choosing a no-explicit-reference baseline here is a development implementation choice, not a verbatim supervisor instruction.

## Data and observations

Source PCG64 seed20261008; split610081; observations610082; model initializations610083/610084. Source formulas and parameter distributions follow src/run_experiment.py::simulate, lines30–81 (exact span in source/provenance.json). The standalone snapshot sets T720 for a wholly new population; it does not extend or replace any historical prefix. Complete noisy and latent are confined to source/. The model caches derive only from visible/database.npz. No retained-test inference or evaluation is permitted.

All500 original-style object slots remain,50cells×10. Dataset identity is (20261008,object_id). Old A/B kinds remain metadata and do not determine new measurement eligibility. Whole-cell30/10/10 split uses a separate PCG64 stream. Simulation index0 is the first update after Crebar=.015,Damage=0. Model age=index+1. No complete age0 measurement is fabricated. Model months are an uncalibrated synthetic convention, not real calendar alignment or60-year engineering validation.

Observation draws are frozen in order: age category uniformly early/late/full and cutoff uniformly integer60..660 inclusive; early1..cutoff,latecutoff..720,full1..720. Interval uniformly1/6/12 with uniform phase0..interval−1 on the common age axis. Point deletion probability uniformly0/.2/.5, applied once per scheduled visit within age range; all measured channels share that visit deletion. Independently50% probability of one60-month block, start uniform among positions wholly inside age range. Five independent Bernoulli(.5) channel choices, fixed over time, including0D. No additional per-channel per-time dropout. Masks retain each layer independently; overlapping causes are not additive. No reseeding/retry on feasibility or performance.

## Four arms

G0: train E3 only; own T visible history; all reference slots constant missing. G2: exactly G0 supervision/own features plus only U from other same-cell E2 donors, never donor T or own U. G5: all train objects with visible T labels, own five visible channels and other same-cell five-channel references. G55: G5 input/reference but five outputs, allowing U-only supervision. E3 includes all T, E2 includes both U, overlap allowed.

History60 monthly grid rows; horizons1/2/3. Candidate origins have full grid history and origin/future targets within each object's assigned range; any pre-range history remains explicitly missing. No backward fill or hidden-value imputation. Each donor/channel contributes its latest visible value in [origin−59,origin]; aggregate median,count/9,median staleness/60,missing. Exclude self. Own values causally held only within the60-month window, with original mask,recency,never markers. Static inputs are EnvironmentClass=0,CoverThickness,and fixed MaterialClass bins. IDs and latent generation parameters are not predictors. Future age/720 and known schedule are allowed; realized future masks/labels are not inputs.

T normalization uses unique actually visible train-E3 object/month values. U uses unique actually visible train object/month values. Population SD; if constant scale1, if unsupported center0/scale1 (recorded). Static transform fit train E3. Shared transformations all arms; placeholders do not enter fitting.

## Loss, selection and validation

For each output variable j, L_j=sqrt(sum(mask*(p-y)^2)/sum(mask)), summing batch records and horizons. Loss is the equal mean over variables having labels in that batch. Unsupported components are omitted, and all-empty batches skip optimizer.step including momentum. Validation selection is the equal mean of THREE T normalized pooled RMSEs accumulated over the entire common validation list; G55 uses the same T score. U outputs are auxiliary. No averaging of batch RMSEs or horizon RMSEs for pooled results.

Common validation is E3 validation objects, all candidate origins, all three horizons, and only actually observed T labels. Empty-label queries remain in predictions, but do not enter errors. Fixed subgroup has BOTH U channels available under G2 before the origin; it is based on visibility, not errors. Age subgroups are origin ages1–240,241–480,481–720, fixed before training. All groups, including unsupported NA, are reported. A target horizon can extend beyond its origin-age subgroup; grouping follows origin, not target. These are developmental descriptive results on model-selection validation, not independent test evidence.

## TFT and GPU budget

Official pytorch-forecasting TFT core; hidden32,continuous16,heads4,LSTM1,dropout.1; fixed slots22encoder,2decoder,3static,20reference. G0/G2/G5 have identical model initialization per init; G55 changes only necessary output heads/MultiLoss metadata. Adam.001,weight_decay0,clipnorm.5,batch128,float32; noAMP/TF32/compile. Data order seed is independent of model/dropout seed. G0/G2 identical query lists and permutations. No old weights loaded.

The benchmark uses discarded models for one complete training and validation pass per arm. Before comparison training, budget_frozen.json records a common optimizer-update cap, validation every100updates, patience5 validation checks, min_delta0 and strict best improvement. Timing-only budget targets45min with5min overhead reserve, capped at3000updates; both initializations run only if projected within60min. Training checks are not evidence of method effectiveness. cuDNN warn-only deterministic limitations are retained; bitwise retraining is not promised. All current first-iteration failures are retained, including an eval-mode cuDNN backward precheck corrected to train mode for the discarded test model.

G5/G2 changes supervision,own variables and reference composition together; no pure2D/3D/data-size attribution. G55/G5 also changes task and label support. Two initializations share one generated population. Negative results and short-budget uncertainty must be retained.

# D00 Results draft (simulation study)

The D00 evaluation used five independently regenerated synthetic populations (seeds 613, 827, 1031, 1217 and 1459), each containing 500 objects in 50 cells. Within each population, heterogeneous record age ranges, monthly/semiannual/annual schedules, point and block missingness, and fixed two- or three-variable measurement subsets coexisted in one common database. The TFT received 60 model months of causally processed visible history, observation indicators, recency, static configuration, and known ages and schedules. Self-only, matched-basket and within-partition wrong-basket models were evaluated using the same 10,680 test queries from 60 B objects in ten held-out cells per seed. Checkpoints were selected solely using visible validation labels before opening the independent test truth package.

All errors were calculated against complete noisy test targets in simulation units, including targets unavailable in the input records. Three-step pooled RMSE was calculated from all residuals rather than by averaging horizon-specific RMSEs. Relative reductions were first calculated within each seed and then averaged across five seeds; reported SDs are sample SDs across seeds. RMSE and MAE were summarized separately.

## Csurf

For Csurf, mean pooled RMSE (between-seed SD) was 0.165800 (0.027775) for self only, 0.149241 (0.013229) for matched basket, 0.169534 (0.027187) for wrong basket.

The matched-basket RMSE reduction relative to self-only averaged 8.843% (SD 8.715 percentage points), with positive reductions in 4/5 seeds.

The matched-basket RMSE reduction relative to wrong basket averaged 11.149% (SD 6.826 percentage points), with positive reductions in 5/5 seeds.

For Csurf, mean pooled MAE (between-seed SD) was 0.122781 (0.018914) for self only, 0.111595 (0.007741) for matched basket, 0.126202 (0.018323) for wrong basket.

The matched-basket MAE reduction relative to self-only averaged 7.973% (SD 9.356 percentage points), with positive reductions in 4/5 seeds.

The matched-basket MAE reduction relative to wrong basket averaged 10.765% (SD 7.314 percentage points), with positive reductions in 5/5 seeds.

Matched-versus-self RMSE reductions at H+1, H+2 and H+3 averaged 9.972%, 9.012%, 7.515%, respectively. Horizon-specific three-method errors are supplied in main_metrics.csv.

## Crebar

For Crebar, mean pooled RMSE (between-seed SD) was 0.104869 (0.027116) for self only, 0.090435 (0.017945) for matched basket, 0.100291 (0.015986) for wrong basket.

The matched-basket RMSE reduction relative to self-only averaged 12.405% (SD 9.886 percentage points), with positive reductions in 5/5 seeds.

The matched-basket RMSE reduction relative to wrong basket averaged 10.177% (SD 7.098 percentage points), with positive reductions in 5/5 seeds.

For Crebar, mean pooled MAE (between-seed SD) was 0.074371 (0.022252) for self only, 0.066168 (0.015303) for matched basket, 0.070191 (0.013418) for wrong basket.

The matched-basket MAE reduction relative to self-only averaged 8.658% (SD 14.593 percentage points), with positive reductions in 3/5 seeds.

The matched-basket MAE reduction relative to wrong basket averaged 6.093% (SD 8.400 percentage points), with positive reductions in 4/5 seeds.

Matched-versus-self RMSE reductions at H+1, H+2 and H+3 averaged 12.761%, 12.296%, 12.152%, respectively. Horizon-specific three-method errors are supplied in main_metrics.csv.

## Damage

For Damage, mean pooled RMSE (between-seed SD) was 0.048264 (0.019148) for self only, 0.049307 (0.020480) for matched basket, 0.050629 (0.017296) for wrong basket.

The matched-basket RMSE reduction relative to self-only averaged -3.144% (SD 14.499 percentage points), with positive reductions in 2/5 seeds.

The matched-basket RMSE reduction relative to wrong basket averaged 4.141% (SD 9.167 percentage points), with positive reductions in 3/5 seeds.

For Damage, mean pooled MAE (between-seed SD) was 0.028117 (0.014098) for self only, 0.029224 (0.012418) for matched basket, 0.029755 (0.009726) for wrong basket.

The matched-basket MAE reduction relative to self-only averaged -14.192% (SD 36.303 percentage points), with positive reductions in 2/5 seeds.

The matched-basket MAE reduction relative to wrong basket averaged 2.126% (SD 21.236 percentage points), with positive reductions in 3/5 seeds.

Matched-versus-self RMSE reductions at H+1, H+2 and H+3 averaged -3.673%, -3.026%, -2.691%, respectively. Horizon-specific three-method errors are supplied in main_metrics.csv.

## Exploratory record-group results

The age, observation-interval and variable-subset analyses were performed after viewing the overall test results and are exploratory. Each analysis used one pre-existing design dimension at a time, retained identical evaluation records across methods and summarized effects within each seed before cross-seed description. Assigned record age bands were 1–240, 241–480 and 481–720 model months; the actual forecast-origin age ranges were 60–237, 300–477 and 540–717 months. Measurement-subset membership identifies channels configured as measurable, not guaranteed monthly observations.

For Csurf, matched-versus-self pooled RMSE reductions across the three assigned age bands averaged 11.054% (4/5 positive seeds), 9.619% (4/5 positive seeds), 6.657% (4/5 positive seeds).

For Crebar, matched-versus-self pooled RMSE reductions across the three assigned age bands averaged 10.859% (5/5 positive seeds), 14.232% (5/5 positive seeds), 6.216% (3/5 positive seeds).

For Damage, matched-versus-self pooled RMSE reductions across the three assigned age bands averaged -3.485% (1/5 positive seeds), -33.497% (2/5 positive seeds), -29.529% (2/5 positive seeds).

## Interpretation limits

The pooled Crebar results support an additional predictive value of the matched basket within this fixed synthetic D00 protocol. They do not establish universal or statistically significant improvement. Csurf and Damage must be reported separately, including the negative mean Damage result relative to self-only. Existing generator diagnostics show eventual latent Damage saturation, but neither these diagnostics nor the exploratory age associations establish that saturation caused the Damage performance difference. Matched and wrong references differ in actual availability and staleness, preventing attribution of the entire contrast to a causal physical-matching effect. Overlapping windows and horizons are not independent experimental replications. Model months are a new synthetic convention, and reconstruction provenance and annual seasonal aliasing remain limitations. Only D00 was built, trained and tested; E01–E05 and R00 remain unimplemented designs. These expanded five-channel basket results cannot be directly compared as identical conditions with the original four-A AB-reference baseline, and no real-bridge validation is claimed.

# Stage 3 reproducible monthly-source continuation

This version freezes the explicitly authorized synthetic model-month convention, copies the six graded 32-step sources, appends 688 updates, and diagnoses the resulting arrays. No model training/inference, no scenario masking, no modification of protected inputs. Simulation units only.

## Run

Use existing `C:\Python314\python.exe` and installed NumPy, pandas, matplotlib. No dependency installation. From PowerShell:

```powershell
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\extended_monthly_source\20261004_184616_ET\run_stage3.py' --output 'D:\P2_0927_01\outputs\extended_monthly_source\NEW_UNIQUE_VERSION'
```

Replace NEW_UNIQUE_VERSION with a new, unused directory name. The runner refuses an existing frozen config; seed and figure directories refuse overwrite. All writes stay within the specified extension directory. Run scripts from their saved location; configuration records the actual implementation hashes. For the initial execution, output is the script directory itself. Python `-B` avoids creating bytecode caches. This is not a general resume mechanism: failed versions remain available; implementation errors require an explicitly recorded new version, with unchanged formulas/seeds/tolerances.

`prepare.py` verifies Stage2 completion, its historical array inventory, all baseline and backup hashes; it writes configuration and SHA before any future RNG draw. `extend.py` copies prefix, applies original recurrences from latent endpoints, exports arrays and long tables. `diagnose.py` checks serialization and longitudinal behavior. `plot_diagnostics.py` uses fixed IDs and all seeds. `finalize.py` rehashes protected sources/backup and creates report/status/output manifest.

The full noiseless state is `latent`; complete noisy realizations are `noisy`; original measured subset is `observed` with `mask`. Long tables contain only complete **noisy** values and explicit original visibility flags. Prefix hidden noisy has no direct historical counterpart. Formal populations retain Stage2's limited historical validation grade. `initial_state.csv` is not a complete observation at month 0.

New future streams: explicit PCG64, SeedSequence([503203, dataset_seed, stream_id]), wet stream1 and measurement stream2. Time-outer draws allow exact chunk continuation using saved states. Prefix never recomputed. Damage saturation thresholds are numerical diagnostics, not failure limits. Future use must preserve these limitations and the absence of calibrated monthly engineering meaning.

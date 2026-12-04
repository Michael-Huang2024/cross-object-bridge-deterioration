# D00 Stage5B formal GPU queue

Only new output directory is written. Stage4B immutable visible inputs/statistics and exact Stage5A adapter are reused. No source regeneration, masking changes, new scenarios, hidden source arrays, seed101 weights, or hyperparameter search. Five formal seeds × self_only/matched_basket/wrong_basket, sequential CUDA. 100 epochs maximum, strict improvement, min_delta0, patience10. Missing labels use unchanged Stage4B masked loss; empty batch returns before optimizer calls. All effective train rows and all validation queries are retained. Training online errors and end-of-epoch fixed-model validation errors are distinct.

## Entry and recovery

```powershell
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\tft_formal_gpu\20261004_200259_ET\freeze.py'
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\tft_formal_gpu\20261004_200259_ET\train_queue.py'
# Only after interruption, with the previous process stopped:
& 'C:\Python314\python.exe' -B 'D:\P2_0927_01\outputs\tft_formal_gpu\20261004_200259_ET\train_queue.py' --resume
```

The actual hidden Windows background launch is saved in launch.ps1. No CPU fallback or automatic configuration change. freeze.py refuses an existing config; reproducing from scratch requires a new independent directory. --resume acquires an OS process lock, checks all frozen source/code hashes and completed checkpoint hashes, restores last committed epoch including Adam/scheduler, Python/NumPy/torch/CUDA RNG and early stopping, regenerates exactly the next epoch permutation. A partially completed epoch is replayed from its preceding checkpoint. This is continuation, not selecting the best of retries. Failure diagnostics remain. Missing complete state requires a reviewed identical-configuration restart, not an automatic replacement or best-of-runs selection.

Each atomic last.pt also contains best weights so interrupted best-file replacement can be recovered from the authoritative committed state. Model best is chosen only by complete visible-validation nine-component masked RMSE, not test truth. Per-epoch JSON contains batch losses, pooled train/validation components, timings, counts and order hash. Last checkpoint history commits model state before post-write timing; the matching epoch JSON supplies finalized timing on recovery. If power fails between checkpoint commit and epoch JSON, the last epoch checkpoint duration is unavailable, never fabricated.

## Progress and independent test

progress.json / progress.md and timestamped history are written at queue/task events and every900 seconds from the first queue start by a separate lightweight monitoring thread. These are local files, not a promise of background chat delivery. A native Codex thread heartbeat, if successfully configured, can read and report them; availability is recorded separately. Queue_state is refreshed each epoch. Times include timezone offsets; America/New_York is the reporting timezone. Conservative ETA assumes all remaining runs reach100. Reference ETA requires at least3 completed runs and2 actual early stops; otherwise convergence is explicitly unknown. ETA excludes final test evaluation.

Only after all15 training tasks complete and fixed_checkpoint_manifest.csv plus its SHA are written, train_queue launches evaluate.py in a separate process. The test reader is imported after this gate, and frozen script/protocol hashes are checked. Evaluation retains all fixed queries, inverts target scaling once to simulation units, saves identified NPZ/CSV.gz predictions, RMSE/MAE for horizons1/2/3 and pooled residuals, seed-level paired differences and five-seed descriptive summaries. No significance or independent-window inference is performed. All negative results remain. stage5b_formal_gpu_report.md is finalized only after test completion.

Three methods share architecture and own features; self uses a constant missing-reference context, no donor values/count/staleness. Actual matched/wrong donor availability remains unequal. Age is a synthetic model-month convention; late Damage saturation, annual aliasing and reconstructed-source limitations remain. GPU interpolate backward lacks deterministic implementation in this installed version: seeds/order/state are retained, but bitwise repeatability across CUDA runs is not promised.

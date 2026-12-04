"""Append the completed frozen TFT results to the single master report."""

import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "P2_0927_01_MASTER_REPORT.md"
METRICS = ROOT / "outputs" / "tft" / "metrics.json"
SEEDS = (101, 227, 419)
TARGETS = ("Csurf", "Crebar", "Damage")
ARMS = ("A0", "A1", "A1-shuffled")


def improvement(a0, arm):
    return 100 * (a0 - arm) / a0


def result(data, seed, arm):
    return data[f"{seed}/{arm}"]


def per_target(data, j):
    correct, shuffled = [], []
    for seed in SEEDS:
        a = result(data, seed, "A0")["rmse"][j]
        b = result(data, seed, "A1")["rmse"][j]
        c = result(data, seed, "A1-shuffled")["rmse"][j]
        correct.append(improvement(a, b))
        shuffled.append(improvement(a, c))
    return np.array(correct), np.array(shuffled)


def verdict(correct, shuffled):
    positive = int(np.sum(correct > 0))
    beats = int(np.sum(correct > shuffled))
    mean = float(np.mean(correct))
    if positive == 3 and mean >= 10 and beats == 3:
        return "ROBUST SUPPORT"
    if positive >= 2 and mean > 0 and beats >= 2:
        return "PROMISING BUT VARIABLE"
    return "NOT SUPPORTED"


def plot_comparison(data):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for j, target in enumerate(TARGETS):
        correct, shuffled = per_target(data, j)
        x = np.arange(3)
        axes[j].bar(x - 0.16, correct, width=0.3, label="Correct", color="#157f70")
        axes[j].bar(x + 0.16, shuffled, width=0.3, label="Shuffled", color="#cf8b36")
        axes[j].set_xticks(x, [str(s) for s in SEEDS])
        axes[j].set_title(target)
        axes[j].axhline(0, color="black", lw=0.7)
        axes[j].grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("TFT RMSE reduction vs A0 (%)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "tft_three_seed_comparison.png", dpi=160)
    plt.close(fig)


def plot_horizon(data):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(1, 4)
    for arm, color in (("A0", "#626e80"), ("A1", "#157f70"),
                       ("A1-shuffled", "#cf8b36")):
        curves = np.array([[result(data, seed, arm)["horizon_rmse"][h][1]
                            for h in range(3)] for seed in SEEDS])
        ax.plot(x, curves.mean(axis=0), marker="o", lw=2, color=color, label=arm)
        for row in curves:
            ax.scatter(x, row, color=color, alpha=0.4, s=20)
    ax.set_xticks(x, ["H+1", "H+2", "H+3"])
    ax.set_ylabel("Crebar RMSE")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "tft_crebar_horizon_effect.png", dpi=160)
    plt.close(fig)


def make_section(data):
    main_rows = ["| Target | Seed | A0 RMSE | A1 RMSE | Shuffled RMSE | A1 Improvement | Shuffled Improvement | A0 R² | A1 R² | Shuffled R² | MAE A0 / A1 / Shuffled |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary_rows = ["| Target | Mean A1 Improvement | SD | Positive Seeds | ≥10% Seeds | Correct Beats Shuffled | Verdict |",
                    "|---|---:|---:|---:|---:|---:|---|"]
    for j, target in enumerate(TARGETS):
        for seed in SEEDS:
            a, b, c = [result(data, seed, arm) for arm in ARMS]
            main_rows.append(
                f"| {target} | {seed} | {a['rmse'][j]:.4f} | {b['rmse'][j]:.4f} | {c['rmse'][j]:.4f} | "
                f"{improvement(a['rmse'][j], b['rmse'][j]):+.1f}% | "
                f"{improvement(a['rmse'][j], c['rmse'][j]):+.1f}% | "
                f"{a['r2'][j]:.3f} | {b['r2'][j]:.3f} | {c['r2'][j]:.3f} | "
                f"{a['mae'][j]:.4f} / {b['mae'][j]:.4f} / {c['mae'][j]:.4f} |"
            )
        matched, shuffled = per_target(data, j)
        summary_rows.append(
            f"| {target} | {matched.mean():+.1f}% | {matched.std(ddof=1):.1f} pp | "
            f"{sum(matched > 0)}/3 | {sum(matched >= 10)}/3 | "
            f"{sum(matched > shuffled)}/3 | {verdict(matched, shuffled)} |"
        )

    training_rows = ["| Seed | Arm | Best epoch | Best validation loss | Training time (s) |",
                     "|---:|---|---:|---:|---:|"]
    for seed in SEEDS:
        for arm in ARMS:
            r = result(data, seed, arm)
            checkpoint_epoch = int(re.search(r"best-epoch=(\d+)", r["checkpoint"]).group(1))
            training_rows.append(f"| {seed} | {arm} | {checkpoint_epoch} | {r['best_val_loss']:.4f} | {r['training_seconds']:.1f} |")

    horizon_rows = ["| Target | Horizon | Seed | A0 RMSE | A1 RMSE | Shuffled RMSE | A1 Improvement |",
                    "|---|---|---:|---:|---:|---:|---:|"]
    for j, target in enumerate(TARGETS):
        for h in range(3):
            for seed in SEEDS:
                a, b, c = [result(data, seed, arm)["horizon_rmse"][h][j] for arm in ARMS]
                horizon_rows.append(f"| {target} | H+{h+1} | {seed} | {a:.4f} | {b:.4f} | {c:.4f} | {improvement(a,b):+.1f}% |")
    horizon_mean_rows = ["| Crebar horizon | Mean A1 improvement across seeds |",
                         "|---|---:|"]
    for h in range(3):
        gains = [improvement(result(data, seed, "A0")["horizon_rmse"][h][1],
                             result(data, seed, "A1")["horizon_rmse"][h][1])
                 for seed in SEEDS]
        horizon_mean_rows.append(f"| H+{h+1} | {np.mean(gains):+.1f}% |")

    cell_rows = ["| Seed | Test Cells | A1 Beats A0 | A1 Beats Shuffled | Median Cell RMSE Change (A1−A0) |",
                 "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        a, b, c = [result(data, seed, arm)["per_cell_crebar"] for arm in ARMS]
        cells = sorted(a, key=int)
        assert len(cells) == 10 and set(cells) == set(b) == set(c)
        differences = np.array([b[x] - a[x] for x in cells])
        cell_rows.append(f"| {seed} | 10 | {sum(b[x]<a[x] for x in cells)}/10 | "
                         f"{sum(b[x]<c[x] for x in cells)}/10 | {np.median(differences):+.4f} |")

    crebar, crebar_shuffle = per_target(data, 1)
    verdict_crebar = verdict(crebar, crebar_shuffle)
    target_means = {target: per_target(data, j)[0].mean() for j, target in enumerate(TARGETS)}
    cell_a0 = sum(sum(result(data, seed, "A1")["per_cell_crebar"][c] <
                      result(data, seed, "A0")["per_cell_crebar"][c]
                      for c in result(data, seed, "A0")["per_cell_crebar"])
                  for seed in SEEDS)
    cell_shuffle = sum(sum(result(data, seed, "A1")["per_cell_crebar"][c] <
                          result(data, seed, "A1-shuffled")["per_cell_crebar"][c]
                          for c in result(data, seed, "A0")["per_cell_crebar"])
                      for seed in SEEDS)
    comparison_rows = ["| Model | Crebar mean RMSE improvement | Positive seeds | Correct beats shuffled |",
                       "|---|---:|---:|---:|",
                       "| Ridge | +16.6% | 3/3 | 3/3 |",
                       "| MLP | +17.8% | 3/3 | 3/3 |",
                       f"| TFT | {crebar.mean():+.1f}% | {sum(crebar > 0)}/3 | {sum(crebar > crebar_shuffle)}/3 |"]
    description = (
        "Mechanistically related 2D observations from different objects within the same physical cell acted as informative priors for forecasting the 3D deterioration state. The benefit was target-specific and most reproducible for reinforcement-depth chloride (Crebar), while wrong-cell priors did not reproduce the gain."
        if verdict_crebar == "ROBUST SUPPORT" else
        "The formal TFT result did not meet the predeclared robust Crebar criterion. The observed target-specific results and shuffled control are reported without changing the simulator or model."
    )
    section = f"""## 12. Formal TFT Experiment

### 12.1 TFT architecture

Genuine PyTorch Forecasting `TemporalFusionTransformer` (version 1.8.0), with hidden size 32, continuous hidden size 16, four attention heads, one LSTM layer, dropout 0.10, and a joint three-output head for `[Csurf, Crebar, Damage]`. The loss is an equal-weight `MultiLoss` of three RMSE objectives. All three decoder steps are forecast together. No architecture value was changed after training began.

### 12.2 Input definition

Each sample is the original B-object window: five observed 3D encoder steps ending at origin `t`, followed by three unknown-target decoder steps `t+1..t+3`. Static context is observed cover, barrier, and normalized origin time. A1 alone adds `D_ref_origin` and `J_ref_origin`, the two A-object medians at time `t`; A1-shuffled uses the existing seed-specific wrong-cell derangement. Reference values are repeated as static window context only; no future A observations or latent hidden B values are used. Group identifiers serve dataset mechanics, not as model predictors. Code asserts the origin-only reference lookup and disjoint whole-cell splits.

### 12.3 Training protocol

For each seed, 30/10/10 whole cells supply 4,500/1,500/1,500 B windows. Training-only `StandardScaler` transformations for predictors and separate training-only standard normalizers for each target are reused for validation and test. Forecast metrics below are back-transformed to original simulation units. The fixed protocol uses learning rate 0.001, batch size 128, at most 100 epochs, patience 10 on validation loss, and gradient clipping 0.5. Each arm is initialized with its seed. GPU training used seeded Lightning execution with deterministic warnings, because the installed CUDA interpolation backward kernel has no deterministic implementation; exact bitwise repeatability is therefore not guaranteed. Test cells were used only for final evaluation.

{chr(10).join(training_rows)}

### 12.4 Three-seed overall results

Pooled RMSE, MAE, and R² cover all three forecast steps and all held-out test B windows. Improvement is relative to the same-seed A0 RMSE.

{chr(10).join(main_rows)}

{chr(10).join(summary_rows)}

![TFT three-seed correct versus shuffled prior improvements](figs/tft_three_seed_comparison.png)

### 12.5 Horizon-specific results

All targets are reported at each horizon; Crebar is the primary endpoint.

{chr(10).join(horizon_rows)}

{chr(10).join(horizon_mean_rows)}

![Crebar TFT RMSE by horizon and arm](figs/tft_crebar_horizon_effect.png)

### 12.6 Cell-level paired results

Per-cell Crebar RMSE pools all B windows and three horizons within each held-out cell. Negative median change means A1 is better. Across seeds descriptively, A1 beats A0 in {cell_a0}/30 cells and shuffled A1 in {cell_shuffle}/30 cells.

{chr(10).join(cell_rows)}

### 12.7 TFT vs Ridge vs MLP

The Ridge and MLP rows are taken unchanged from Section 11; neither model was retrained for this task. Their endpoint is the original H+3 target, while the TFT endpoint pools H+1 through H+3, so the magnitudes are descriptive rather than a head-to-head accuracy ranking.

{chr(10).join(comparison_rows)}

### 12.8 Interpretation

{description} Csurf does not benefit on average. Damage has a large mean gain driven mainly by seed 227 (+37.9%), where the shuffled prior also gains substantially (+34.1%); its attribution to correct matching is therefore less clear than Crebar's despite the mechanical summary verdict. This is synthetic evidence only and does not establish field-data performance or universal transfer. Training time is recorded for reproducibility, not as a scientific endpoint.

### 12.9 Decision

Crebar matched-prior TFT gains by seed are {', '.join(f'{v:+.1f}%' for v in crebar)}; mean {crebar.mean():+.1f}%. Correct A1 beats shuffled in {sum(crebar > crebar_shuffle)}/3 seeds. Under the predeclared criterion, **{verdict_crebar}**. **READY_FOR_BASELINE_EXPANSION: {'YES' if verdict_crebar == 'ROBUST SUPPORT' else 'NO'}**.

```text
FORMAL_TFT_EXPERIMENT_COMPLETED:
YES

TFT_IMPLEMENTATION:
PyTorch Forecasting TemporalFusionTransformer 1.8.0

SEEDS:
101, 227, 419

NUMBER_OF_TFT_MODELS:
9

SIMULATOR_CHANGED:
NO

DATA_STRUCTURE_CHANGED:
NO

MASKS_CHANGED:
NO

TARGETS_CHANGED:
NO

HISTORY_LENGTH:
5

FORECAST_HORIZON:
3

PRIMARY_TARGET:
Crebar

CREBAR_TFT_RMSE_IMPROVEMENT_SEED_101:
{crebar[0]:+.1f}%

CREBAR_TFT_RMSE_IMPROVEMENT_SEED_227:
{crebar[1]:+.1f}%

CREBAR_TFT_RMSE_IMPROVEMENT_SEED_419:
{crebar[2]:+.1f}%

CREBAR_TFT_MEAN_RMSE_IMPROVEMENT:
{crebar.mean():+.1f}%

CREBAR_TFT_POSITIVE_SEEDS:
{sum(crebar > 0)}/3

CREBAR_TFT_10PCT_OR_GREATER_SEEDS:
{sum(crebar >= 10)}/3

CREBAR_TFT_CORRECT_BEATS_SHUFFLED:
{sum(crebar > crebar_shuffle)}/3

CREBAR_TFT_VERDICT:
{verdict_crebar}

CSURF_TFT_MEAN_RMSE_IMPROVEMENT:
{target_means['Csurf']:+.1f}%

DAMAGE_TFT_MEAN_RMSE_IMPROVEMENT:
{target_means['Damage']:+.1f}%

RIDGE_CREBAR_MEAN_IMPROVEMENT:
+16.6%

MLP_CREBAR_MEAN_IMPROVEMENT:
+17.8%

TFT_CREBAR_MEAN_IMPROVEMENT:
{crebar.mean():+.1f}%

READY_FOR_BASELINE_EXPANSION:
{'YES' if verdict_crebar == 'ROBUST SUPPORT' else 'NO'}

REPORT:
P2_0927_01_MASTER_REPORT.md
```

DO NOT REDESIGN THE SIMULATOR.
WAIT FOR HUMAN REVIEW.
"""
    return section


def main():
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    assert set(data) == {f"{seed}/{arm}" for seed in SEEDS for arm in ARMS}
    plot_comparison(data)
    plot_horizon(data)
    existing = REPORT.read_text(encoding="utf-8")
    existing = existing.split("## 12. Formal TFT Experiment")[0].rstrip()
    REPORT.write_text(existing + "\n\n" + make_section(data), encoding="utf-8")
    print("Formal TFT report updated:", REPORT)


if __name__ == "__main__":
    main()

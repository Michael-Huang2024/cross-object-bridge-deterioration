"""Write stages 1 and 2 into the single master scientific report."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_experiment import ROOT, TARGETS

REPORT = ROOT / "P2_0927_01_MASTER_REPORT.md"
STAGE1 = (101, 227, 419)
CONFIRM = (613, 827, 1031, 1217, 1459)
ALL = STAGE1 + CONFIRM
ARMS = ("A0", "A1", "A1-shuffled")


def value(data, seed, arm, metric="rmse", target=1):
    return data[f"{seed}/{arm}"][metric][target]


def gain(data, seed, arm, target=1):
    baseline = value(data, seed, "A0", target=target)
    return 100 * (baseline - value(data, seed, arm, target=target)) / baseline


def stage1_pass(data):
    correct = np.array([gain(data, s, "A1") for s in STAGE1])
    shuffled = np.array([gain(data, s, "A1-shuffled") for s in STAGE1])
    return bool(np.all(correct > 0) and np.all(correct > shuffled)
                and np.mean(correct) > 0)


def confirm_verdict(correct, shuffled):
    positive = int(np.sum(correct > 0))
    beats = int(np.sum(correct > shuffled))
    mean = float(np.mean(correct))
    if positive == 5 and beats == 5 and mean >= 5:
        return "STRONG SUPPORT"
    if positive >= 4 and beats >= 4 and mean > 0:
        return "SUPPORT"
    return "NOT CONFIRMED"


def main_table(data, seeds, confirm=False):
    if confirm:
        lines = ["| Seed | A0 RMSE | A1 RMSE | Shuffled RMSE | Correct Improvement | Shuffled Improvement | Correct Beats A0 | Correct Beats Shuffled |",
                 "|---:|---:|---:|---:|---:|---:|---|---|"]
    else:
        lines = ["| Seed | A0 Crebar RMSE | Correct Prior RMSE | Shuffled RMSE | Correct Improvement | Shuffled Improvement |",
                 "|---:|---:|---:|---:|---:|---:|"]
    for seed in seeds:
        a, b, c = [value(data, seed, arm) for arm in ARMS]
        matched, shuffled = gain(data, seed, "A1"), gain(data, seed, "A1-shuffled")
        row = f"| {seed} | {a:.5f} | {b:.5f} | {c:.5f} | {matched:+.1f}% | {shuffled:+.1f}%"
        if confirm:
            row += f" | {'YES' if b < a else 'NO'} | {'YES' if b < c else 'NO'}"
        lines.append(row + " |")
    return "\n".join(lines)


def secondary_table(data, seeds):
    lines = ["| Target | Seed | A0 RMSE | A1 RMSE | Shuffled RMSE | Correct Improvement | Shuffled Improvement |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for target in (0, 2):
        for seed in seeds:
            a, b, c = [value(data, seed, arm, target=target) for arm in ARMS]
            lines.append(f"| {TARGETS[target]} | {seed} | {a:.5f} | {b:.5f} | {c:.5f} | "
                         f"{gain(data, seed, 'A1', target):+.1f}% | "
                         f"{gain(data, seed, 'A1-shuffled', target):+.1f}% |")
    return "\n".join(lines)


def horizon_table(data, seeds):
    lines = ["| Group | Seed | Horizon | A0 RMSE | A1 RMSE | Shuffled RMSE | A1 Improvement |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for seed in seeds:
        group = "Original" if seed in STAGE1 else "Confirmatory"
        for h in range(3):
            a, b, c = [data[f"{seed}/{arm}"]["horizon_rmse"][h][1]
                       for arm in ARMS]
            lines.append(f"| {group} | {seed} | H+{h+1} | {a:.5f} | {b:.5f} | {c:.5f} | "
                         f"{100*(a-b)/a:+.1f}% |")
    return "\n".join(lines)


def cell_table(data, seeds):
    lines = ["| Group | Seed | Test Cells | A1 Beats A0 | A1 Beats Shuffled | Median Cell RMSE Difference (A1−A0) |",
             "|---|---:|---:|---:|---:|---:|"]
    totals = [0, 0]
    for seed in seeds:
        a, b, c = [data[f"{seed}/{arm}"]["per_cell_crebar"] for arm in ARMS]
        cells = sorted(a, key=int)
        assert len(cells) == 10 and set(cells) == set(b) == set(c)
        beat_a0 = sum(b[z] < a[z] for z in cells)
        beat_shuf = sum(b[z] < c[z] for z in cells)
        totals[0] += beat_a0
        totals[1] += beat_shuf
        delta = np.median([b[z] - a[z] for z in cells])
        group = "Original" if seed in STAGE1 else "Confirmatory"
        lines.append(f"| {group} | {seed} | 10 | {beat_a0}/10 | {beat_shuf}/10 | {delta:+.5f} |")
    return "\n".join(lines), totals


def plot_confirmations(data):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(8)
    matched = [gain(data, s, "A1") for s in ALL]
    shuffled = [gain(data, s, "A1-shuffled") for s in ALL]
    ax.bar(x - 0.16, matched, 0.3, color="#157f70", label="Correct")
    ax.bar(x + 0.16, shuffled, 0.3, color="#cf8b36", label="Shuffled")
    ax.axvline(2.5, color="#626e80", linestyle="--", lw=1)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x, [str(s) for s in ALL])
    ax.set_ylabel("Crebar RMSE reduction vs A0 (%)")
    ax.text(1, ax.get_ylim()[1]*0.92, "original seeds", ha="center", fontsize=9)
    ax.text(5, ax.get_ylim()[1]*0.92, "untouched confirmation", ha="center", fontsize=9)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "configuration_confirmation_crebar.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    x = np.arange(1, 4)
    horizon_gain = np.array([
        [100 * (data[f"{s}/A0"]["horizon_rmse"][h][1]
                - data[f"{s}/A1"]["horizon_rmse"][h][1])
         / data[f"{s}/A0"]["horizon_rmse"][h][1] for h in range(3)]
        for s in CONFIRM
    ])
    ax.plot(x, horizon_gain.mean(axis=0), marker="o", lw=2, color="#157f70",
            label="Confirmatory mean")
    for row in horizon_gain:
        ax.scatter(x, row, color="#157f70", alpha=0.4, s=25)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x, ["H+1", "H+2", "H+3"])
    ax.set_ylabel("Crebar RMSE reduction vs A0 (%)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "configuration_crebar_horizon_confirmation.png", dpi=160)
    plt.close(fig)


def write_report(data, snapshot=None):
    complete = all(f"{s}/{arm}" in data for s in CONFIRM for arm in ARMS)
    preserved = stage1_pass(data)
    assert not complete or (preserved and snapshot is not None)
    if complete:
        plot_confirmations(data)
    stage1_gain = np.array([gain(data, s, "A1") for s in STAGE1])
    stage1_shuf = np.array([gain(data, s, "A1-shuffled") for s in STAGE1])
    confirm_gain = np.array([gain(data, s, "A1") for s in CONFIRM]) if complete else None
    confirm_shuf = np.array([gain(data, s, "A1-shuffled") for s in CONFIRM]) if complete else None
    verdict = confirm_verdict(confirm_gain, confirm_shuf) if complete else "NOT RUN"
    confirmed = verdict in ("SUPPORT", "STRONG SUPPORT")
    cell_content, cell_totals = cell_table(data, ALL if complete else STAGE1)
    report = f"""## 13. Physically Interpretable Static Configuration

The prior baseline exposed two static real values, `cover` and `barrier`, plus separate normalized origin time. There was **no prior exposure/context field**. Under the user's strict no-new-information instruction, the replacement is:

| Old static field | New configuration field | Mapping |
|---|---|---|
| No old exposure field | EnvironmentClass | Constant class 0: broad chloride-exposed domain; adds no information. |
| `cover` | CoverThickness | Exact same continuous value. |
| `barrier` | MaterialClass | Fixed low/medium/high class using thresholds 0.94 and 1.06 on the old barrier factor; the continuous barrier is excluded from TFT inputs. |

`G_i = [EnvironmentClass_i, CoverThickness_i, MaterialClass_i]`; origin time remains separate. All three fields are observable nominal configuration. This is a deterministic, information-preserving-or-reducing mapping of the old static inputs. EnvironmentClass cannot distinguish environments under the strict information constraint because the old baseline had no exposure field. The latent realized cell regime `Phi_c = [E_c, K_c, W_c(t)]` remains hidden. `E_c` varies within the single nominal environment class; `K_c` remains a hidden cell transport factor while MaterialClass coarsens the object's old material/barrier factor. This preserves the simulator draws, equations, and entire latent dataset for each seed. No latent regime value enters TFT as a predictor.

## 14. Three-Seed Configuration Preservation Test

The preservation rule was fixed before training: correct A1 must improve Crebar versus A0 in 3/3 seeds, beat shuffled in 3/3, and have positive mean improvement. Same cells, 5-step history, 3-step joint TFT forecast, target normalization, architecture, and training protocol as Section 12.

{main_table(data, STAGE1)}

Mean correct-prior Crebar improvement: **{stage1_gain.mean():+.1f}%**; positive {sum(stage1_gain>0)}/3; correct beats shuffled {sum(stage1_gain>stage1_shuf)}/3. **CONFIGURATION_MECHANISM_PRESERVED: {'YES' if preserved else 'NO'}**.

Secondary targets (not part of the preservation decision):

{secondary_table(data, STAGE1)}

## 15. Frozen Confirmatory Experiment

"""
    if complete:
        report += f"""Stage 1 passed. Before these five untouched seeds ran, the simulator/configuration/TFT source and protocol were frozen in `outputs/configuration_confirmation/frozen_snapshot.json` with SHA-256 `{snapshot['sha256']}`. The same snapshot hash was checked before each confirmatory seed. No scientific parameter changed during confirmation.

{main_table(data, CONFIRM, confirm=True)}

Secondary targets (reported, not used for the confirmatory decision):

{secondary_table(data, CONFIRM)}

![Crebar matched versus shuffled improvement over original and confirmatory seeds](figs/configuration_confirmation_crebar.png)

"""
    else:
        report += "Confirmatory seeds were not run because the three-seed preservation rule failed.\n\n"
    report += "## 16. Confirmatory Summary\n\n"
    if complete:
        report += f"""| Crebar metric across untouched seeds | Value |
|---|---:|
| Mean correct improvement | {confirm_gain.mean():+.1f}% |
| Sample SD | {confirm_gain.std(ddof=1):.1f} percentage points |
| Median | {np.median(confirm_gain):+.1f}% |
| Minimum | {confirm_gain.min():+.1f}% |
| Maximum | {confirm_gain.max():+.1f}% |
| Positive seeds | {sum(confirm_gain>0)}/5 |
| Correct beats shuffled | {sum(confirm_gain>confirm_shuf)}/5 |

Predeclared verdict: **{verdict}**.

"""
    else:
        report += "Not run.\n\n"
    report += "## 17. Horizon-Specific Confirmation\n\n"
    report += horizon_table(data, ALL if complete else STAGE1) + "\n\n"
    if complete:
        means = []
        for h in range(3):
            gains = [100 * (data[f"{s}/A0"]["horizon_rmse"][h][1]
                            - data[f"{s}/A1"]["horizon_rmse"][h][1])
                     / data[f"{s}/A0"]["horizon_rmse"][h][1] for s in CONFIRM]
            means.append(np.mean(gains))
        report += ("Confirmatory mean Crebar improvements: "
                   + ", ".join(f"H+{h+1} {means[h]:+.1f}%" for h in range(3))
                   + ". Horizon trend is descriptive, not a decision rule.\n\n"
                   + "![Confirmatory Crebar benefit by horizon](figs/configuration_crebar_horizon_confirmation.png)\n\n")
    report += "## 18. Cell-Level Confirmation\n\n"
    report += ("Per-cell Crebar RMSE pools all B windows and horizons in each held-out cell. Negative median difference favors A1. "
               f"Across the listed seeds, A1 beats A0 in {cell_totals[0]}/{10*(8 if complete else 3)} cells "
               f"and shuffled in {cell_totals[1]}/{10*(8 if complete else 3)} cells.\n\n")
    report += cell_content + "\n\n"
    report += "## 19. Final Scientific Conclusion\n\n"
    if complete and confirmed:
        report += ("The benefit of physically matched cross-object 2D priors remained after replacing the old static descriptors with an interpretable cover/material configuration and a common nominal environment class. "
                   "It was reproduced on untouched random seeds without changing the simulator or TFT protocol. "
                   "The environment class is intentionally constant because the old baseline contained no exposure descriptor; this test cannot establish a benefit across distinct observed environment classes. "
                   "Results are synthetic and do not establish field performance.\n\n")
    elif complete:
        report += ("The configuration replacement passed Stage 1 but did not meet the predeclared confirmatory rule. "
                   "No simulator, configuration, or model change was made after seeing the results.\n\n")
    else:
        report += ("The configuration replacement did not preserve the original three-seed mechanism under the predeclared rule. "
                   "The confirmatory stage was stopped without redesign.\n\n")
    report += f"""```text
STATIC_CONFIGURATION_REFINED:
YES

STATIC_CONFIGURATION:
[EnvironmentClass, CoverThickness, MaterialClass]

OLD_OBJECT_DISTINGUISHING_FIELDS_REPLACED:
YES

EXTRA_BASELINE_INFORMATION_ADDED:
NO

LATENT_EC_EXPOSED_TO_TFT:
NO

LATENT_KC_EXPOSED_TO_TFT:
NO

LATENT_WC_EXPOSED_TO_TFT:
NO

SIMULATOR_EQUATIONS_CHANGED:
NO

SIMULATOR_PARAMETERS_CHANGED:
NO

DATA_STRUCTURE_CHANGED:
NO

MASKS_CHANGED:
NO

PRIOR_CONSTRUCTION_CHANGED:
NO

TFT_ARCHITECTURE_CHANGED:
NO

ORIGINAL_REPLICATION_SEEDS:
101, 227, 419

CONFIGURATION_CREBAR_IMPROVEMENT_101:
{stage1_gain[0]:+.1f}%

CONFIGURATION_CREBAR_IMPROVEMENT_227:
{stage1_gain[1]:+.1f}%

CONFIGURATION_CREBAR_IMPROVEMENT_419:
{stage1_gain[2]:+.1f}%

CONFIGURATION_THREE_SEED_MEAN:
{stage1_gain.mean():+.1f}%

CONFIGURATION_THREE_SEED_POSITIVE:
{sum(stage1_gain>0)}/3

CONFIGURATION_CORRECT_BEATS_SHUFFLED:
{sum(stage1_gain>stage1_shuf)}/3

CONFIGURATION_MECHANISM_PRESERVED:
{'YES' if preserved else 'NO'}

CONFIRMATORY_SEEDS:
613, 827, 1031, 1217, 1459

CONFIRMATORY_CREBAR_MEAN_IMPROVEMENT:
{f'{confirm_gain.mean():+.1f}%' if complete else 'NOT RUN'}

CONFIRMATORY_CREBAR_SD:
{f'{confirm_gain.std(ddof=1):.1f} percentage points' if complete else 'NOT RUN'}

CONFIRMATORY_CREBAR_MEDIAN:
{f'{np.median(confirm_gain):+.1f}%' if complete else 'NOT RUN'}

CONFIRMATORY_CREBAR_POSITIVE_SEEDS:
{f'{sum(confirm_gain>0)}/5' if complete else 'NOT RUN'}

CONFIRMATORY_CORRECT_BEATS_SHUFFLED:
{f'{sum(confirm_gain>confirm_shuf)}/5' if complete else 'NOT RUN'}

CONFIRMATORY_VERDICT:
{verdict}

BIG_BASKET_CORE_HYPOTHESIS_CONFIRMED:
{'YES' if confirmed else 'NO'}

MODEL_COMPARISON_RUN:
NO

REPORT:
P2_0927_01_MASTER_REPORT.md
```

DO NOT MODIFY THE SIMULATOR AFTER CONFIRMATORY RUNS.
WAIT FOR HUMAN REVIEW.
"""
    existing = REPORT.read_text(encoding="utf-8").split("## 13. Physically Interpretable Static Configuration")[0].rstrip()
    REPORT.write_text(existing + "\n\n" + report, encoding="utf-8")


if __name__ == "__main__":
    import json
    metrics = ROOT / "outputs" / "configuration_confirmation" / "metrics.json"
    data = json.loads(metrics.read_text(encoding="utf-8"))
    snapshot_path = ROOT / "outputs" / "configuration_confirmation" / "frozen_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.exists() else None
    write_report(data, snapshot)

"""Append the frozen reverse-direction exploration to the single master report."""

import json
from pathlib import Path

import numpy as np

from run_experiment import ROOT
from run_reverse import (ARMS, FAST_PATH, SEEDS, TARGETS, TFT_PATH,
                         fast_gate, improvement, verdict)

REPORT = ROOT / "P2_0927_01_MASTER_REPORT.md"
MARKER = "## 20. Reverse-Direction Big-Basket Exploration"


def fmt(value, digits=2):
    return f"{value:+.{digits}f}%"


def arm_metric(data, seed, model, arm, target, metric):
    return data[str(seed)][f"{model}/{arm}"]["test"][metric][target]


def fast_table(data):
    lines = ["| Model | Target | Seed | Arm | RMSE | MAE | R² | RMSE improvement vs R0 |",
             "|---|---|---:|---|---:|---:|---:|---:|"]
    for model in ("Ridge", "MLP"):
        for target, name in enumerate(TARGETS):
            for seed in SEEDS:
                for arm in ARMS:
                    rmse = arm_metric(data, seed, model, arm, target, "rmse")
                    mae = arm_metric(data, seed, model, arm, target, "mae")
                    r2 = arm_metric(data, seed, model, arm, target, "r2")
                    gain = 0.0 if arm == "R0" else improvement(data, seed, model, arm, target)
                    lines.append(f"| {model} | {name} | {seed} | {arm} | {rmse:.6f} | "
                                 f"{mae:.6f} | {r2:.3f} | {fmt(gain)} |")
    return "\n".join(lines)


def summary(data):
    lines = ["| Model | Target | Mean correct improvement | Positive seeds | Correct beats shuffled | Verdict |",
             "|---|---|---:|---:|---:|---|"]
    output = {}
    for model in ("Ridge", "MLP"):
        for target, name in enumerate(TARGETS):
            corr = np.array([improvement(data, s, model, "R1", target) for s in SEEDS])
            shuf = np.array([improvement(data, s, model, "R1-shuffled", target) for s in SEEDS])
            status = verdict(corr, shuf)
            output[(model, name)] = (corr, shuf, status)
            lines.append(f"| {model} | {name} | {fmt(np.mean(corr))} | "
                         f"{np.sum(corr > 0)}/3 | {np.sum(corr > shuf)}/3 | {status} |")
    return "\n".join(lines), output


def tft_section(results):
    if results is None:
        return ("The predeclared Jcl fast-check gate failed for both Ridge and MLP. "
                "Under the requested conditional design, **reverse TFT was not run**. "
                "There are no reverse TFT performance estimates or checkpoints.",
                "No reverse TFT horizon-specific results exist because the fast-check gate failed.",
                "No reverse TFT cell-level paired results exist because the fast-check gate failed.")
    lines = ["| Target | Seed | Arm | RMSE | MAE | R² | RMSE improvement vs R0 |",
             "|---|---:|---|---:|---:|---:|---:|"]
    horizon = ["| Target | Seed | Horizon | R0 RMSE | R1 RMSE | Shuffled RMSE | Correct improvement |",
               "|---|---:|---|---:|---:|---:|---:|"]
    cells = ["| Seed | Test cells | R1 beats R0 | R1 beats shuffled | Median cell RMSE difference (R1−R0) |",
             "|---:|---:|---:|---:|---:|"]
    for target, name in enumerate(TARGETS):
        for seed in SEEDS:
            base = results[f"{seed}/R0"]["rmse"][target]
            for arm in ARMS:
                row = results[f"{seed}/{arm}"]
                gain = 100 * (base - row["rmse"][target]) / base
                lines.append(f"| {name} | {seed} | {arm} | {row['rmse'][target]:.6f} | "
                             f"{row['mae'][target]:.6f} | {row['r2'][target]:.3f} | {fmt(gain)} |")
            for h in range(3):
                a, b, s = [results[f"{seed}/{arm}"]["horizon_rmse"][h][target] for arm in ARMS]
                horizon.append(f"| {name} | {seed} | H+{h+1} | {a:.6f} | {b:.6f} | {s:.6f} | "
                               f"{fmt(100 * (a-b)/a)} |")
    for seed in SEEDS:
        a, b, s = [results[f"{seed}/{arm}"]["per_cell_jcl"] for arm in ARMS]
        ids = sorted(a, key=int)
        aa, bb, ss = [np.array([d[c] for c in ids]) for d in (a, b, s)]
        cells.append(f"| {seed} | {len(ids)} | {np.sum(bb < aa)}/{len(ids)} | "
                     f"{np.sum(bb < ss)}/{len(ids)} | {np.median(bb-aa):+.6f} |")
    return "\n".join(lines), "\n".join(horizon), "\n".join(cells)


def write_report():
    data = json.loads(FAST_PATH.read_text(encoding="utf-8"))
    assert all(str(seed) in data for seed in SEEDS)
    gate = fast_gate(data)
    tft = json.loads(TFT_PATH.read_text(encoding="utf-8")) if gate and TFT_PATH.exists() else None
    if gate:
        assert tft is not None and all(f"{s}/{a}" in tft for s in SEEDS for a in ARMS)
    fast_summary, results = summary(data)
    tft_main, horizons, cells = tft_section(tft)
    # MLP is the temporal fast-check estimator used for the final block when TFT is absent.
    endpoint = "TFT" if tft is not None else "MLP fast check at H+3"
    final = {}
    for j, name in enumerate(TARGETS):
        if tft is None:
            corr, shuf, status = results[("MLP", name)]
        else:
            corr = np.array([100 * (tft[f"{s}/R0"]["rmse"][j]
                                    - tft[f"{s}/R1"]["rmse"][j])
                             / tft[f"{s}/R0"]["rmse"][j] for s in SEEDS])
            shuf = np.array([100 * (tft[f"{s}/R0"]["rmse"][j]
                                    - tft[f"{s}/R1-shuffled"]["rmse"][j])
                             / tft[f"{s}/R0"]["rmse"][j] for s in SEEDS])
            status = verdict(corr, shuf)
        final[name] = (corr, shuf, status)
    deff, jcl = final["Deff"], final["Jcl"]
    forward_supported = True  # Confirmatory forward Crebar: +4.0%, 5/5 positive, 5/5 beats shuffle.
    bidirectional = ("YES" if jcl[2] == "ROBUST" and tft is not None else
                     "PARTIAL" if jcl[2] in ("ROBUST", "PROMISING") else "NO")
    if tft is None:
        reverse_comparison = ("The reverse Jcl MLP fast-check mean is "
                              f"{fmt(np.mean(jcl[0]))}, versus the confirmed forward Crebar "
                              "+4.0% from TFT. The observed reverse signal is weaker, "
                              "but model class, target, and test seeds differ, so this is not "
                              "a controlled magnitude comparison. No reverse TFT was run.")
        htrend = "Not assessed: no reverse TFT horizon estimates were produced."
        cellanswer = "Not assessed: no reverse TFT cell-level estimates were produced."
    else:
        reverse_comparison = ("The reverse Jcl TFT mean is "
                              f"{fmt(np.mean(jcl[0]))}, versus the confirmed forward "
                              "Crebar TFT +4.0%; directions have different targets and seeds.")
        gains = []
        for h in range(3):
            gains.append(np.mean([100 * (tft[f"{s}/R0"]["horizon_rmse"][h][1]
                                         - tft[f"{s}/R1"]["horizon_rmse"][h][1])
                                  / tft[f"{s}/R0"]["horizon_rmse"][h][1]
                                  for s in SEEDS]))
        htrend = ("Jcl mean improvement by horizon is "
                  + ", ".join(f"H+{h+1} {fmt(v)}" for h, v in enumerate(gains))
                  + ". This trend is descriptive.")
        cellanswer = "Cell-level values use every held-out cell without exclusions."
    direction_table = ("| Direction | Baseline | Supplemental Prior | Primary Benefiting Target | Mean Improvement | Verdict |\n"
                       "|---|---|---|---|---:|---|\n"
                       "| 2D prior → 3D | B 3D history + frozen static configuration | "
                       "Same-cell A 2D median | Crebar | +4.0% | SUPPORT, confirmatory TFT (5 seeds) |\n"
                       f"| 3D prior → 2D | A 2D history + frozen static configuration | "
                       f"Same-cell B 3D median | Jcl (predeclared) | {fmt(np.mean(jcl[0]))} | "
                       f"{jcl[2]}, {endpoint} (3 seeds) |")
    section = f"""{MARKER}

### 20.1 Scientific Question

Can same-cell, cross-object 3D observations supplement A-object 2D history for forecasting Deff and Jcl? This is an exploratory reverse-direction test with Jcl predeclared as primary. The simulator, 50-cell/500-object population, A/B masks, configuration mapping, five-step history, three-step horizon, and whole-cell split remain frozen. Seed 101 was regenerated from the same simulator; seeds 227 and 419 use their specified draws and splits.

### 20.2 Reverse Prior Construction

For each cell and forecast origin `t`, the correct prior is the median observed `[Csurf, Crebar, Damage]` across all six B objects in that cell at **t**. The shuffled prior uses the same median at **t** from a wrong cell assigned by the forward experiment's `seed+1` deterministic derangement. R0 sees the A object's five observed `[Deff,Jcl]` values, `[EnvironmentClass,CoverThickness,MaterialClass]`, and `origin_time=t/31`; R1 and R1-shuffled add exactly three origin-time reference values. EnvironmentClass remains constant zero, CoverThickness is the original cover, and MaterialClass is the frozen three-bin mapping of the original barrier. Hidden A 3D channels and future B values are inaccessible. Each seed yields 5,000 A-object windows with 3,000/1,000/1,000 train/validation/test windows from 30/10/10 disjoint cells.

### 20.3 Ridge / MLP Signal Check

The fast check predicts **H+3** for both targets. Ridge uses the same standardized input and `alpha=20` as the forward quick experiment. MLP uses standardized inputs/targets, `(48,24)` ReLU hidden layers, `alpha=1`, early stopping, and seed-controlled initialization. All metrics below use held-out cells. Improvement is `100 × (RMSE_R0 − RMSE_arm) / RMSE_R0`.

{fast_table(data)}

The fixed exploratory labels are ROBUST for 3/3 positive, mean >5%, and 3/3 correct beats shuffled; PROMISING for at least 2/3 positive, mean >0, and at least 2/3 correct beats shuffled; otherwise NONE. A shuffled gain is considered comparable when it is positive in every matched-positive seed and averages at least 80% of those matched gains, as precommitted before inspecting the fast results.

{fast_summary}

Jcl does not reach PROMISING in either fast model: Ridge and MLP each improve in only one of three seeds. The matched Jcl prior never beats the shuffled prior in Ridge; MLP beats shuffled in all three seeds but remains worse than R0 in two. The negative signal is reported without changing the simulator or feature set.

### 20.4 TFT Reverse Experiment

{tft_main}

### 20.5 Horizon-Specific Results

{horizons}

{htrend}

### 20.6 Cell-Level Results

{cells}

{cellanswer}

### 20.7 Forward vs Reverse Interpretation

{direction_table}

{reverse_comparison}

1. **Can 3D act as prior information for 2D forecasting?** The frozen fast check does not support a reproducible reverse benefit; a positive effect remains unestablished here.
2. **Which target benefits more?** Neither meets support criteria. On the primary MLP check, mean Deff improvement is {fmt(np.mean(deff[0]))} and Jcl improvement is {fmt(np.mean(jcl[0]))}; Jcl is numerically less unfavorable, but neither is positive on average.
3. **Is the effect stable across seeds?** No. Matched Jcl improves in {np.sum(jcl[0] > 0)}/3 MLP seeds and {np.sum(results[("Ridge", "Jcl")][0] > 0)}/3 Ridge seeds.
4. **Does correct-cell 3D outperform shuffled 3D?** It does in {np.sum(jcl[0] > jcl[1])}/3 MLP seeds and {np.sum(results[("Ridge", "Jcl")][0] > results[("Ridge", "Jcl")][1])}/3 Ridge seeds for Jcl. That alone does not establish a benefit over R0.
5. **Is reverse transfer weaker, comparable, or stronger than forward transfer?** The observed reverse fast-check signal is weaker. A like-for-like TFT magnitude comparison is unavailable because the reverse TFT gate failed.
6. **Does the direction agree with the simulator causal structure?** The equation connects each object's Jcl to its own Deff, Csurf, and prior Crebar. Same-cell B medians share a regime but do not reveal the A object's private exposure and transport factors, so a weak cross-object reverse signal is compatible with the simulator. This is an interpretation, not proof of causal absence.

The final block reports the **{endpoint}** relative RMSE improvement, since {'the reverse TFT was not run' if tft is None else 'the reverse TFT was run'}. The forward row retains the existing confirmatory TFT result and its baseline information.

```text
REVERSE_EXPLORATION_COMPLETED:
YES

REVERSE_DIRECTION:
3D prior -> 2D forecasting

PRIMARY_REVERSE_TARGET:
Jcl

DEFF_MEAN_RMSE_IMPROVEMENT:
{fmt(np.mean(deff[0]))}

DEFF_POSITIVE_SEEDS:
{np.sum(deff[0] > 0)}/3

DEFF_CORRECT_BEATS_SHUFFLED:
{np.sum(deff[0] > deff[1])}/3

DEFF_REVERSE_VERDICT:
{deff[2]}

JCL_MEAN_RMSE_IMPROVEMENT:
{fmt(np.mean(jcl[0]))}

JCL_POSITIVE_SEEDS:
{np.sum(jcl[0] > 0)}/3

JCL_CORRECT_BEATS_SHUFFLED:
{np.sum(jcl[0] > jcl[1])}/3

JCL_REVERSE_VERDICT:
{jcl[2]}

REVERSE_TFT_RUN:
{'YES' if tft is not None else 'NO'}

FORWARD_PRIMARY_TARGET:
Crebar

FORWARD_CONFIRMATORY_MEAN_IMPROVEMENT:
+4.0%

REVERSE_PRIMARY_TARGET:
Jcl

REVERSE_PRIMARY_MEAN_IMPROVEMENT:
{fmt(np.mean(jcl[0]))}

BIDIRECTIONAL_SUPPLEMENTATION_SUPPORTED:
{bidirectional}

SIMULATOR_CHANGED:
NO

CONFIGURATION_CHANGED:
NO

MASKS_CHANGED:
NO
```

WAIT FOR HUMAN REVIEW.
"""
    original = REPORT.read_text(encoding="utf-8")
    before = original.split(MARKER, 1)[0].rstrip()
    REPORT.write_text(before + "\n\n" + section, encoding="utf-8")
    print("REVERSE_REPORT_WRITTEN", REPORT, "TFT_GATE", gate)


if __name__ == "__main__":
    write_report()

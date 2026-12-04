"""Frozen incomplete-5D basket proof of concept. Run: python src/run_experiment.py.

Data dictionary (arrays saved in data/basket.npz):
  latent [500, 32, 5]: complete noise-free [Deff, Jcl, Csurf, Crebar, Damage].
  observed [500, 32, 5]: noisy visible channels; hidden channels are NaN.
  cell [500]: physical cell id, 0..49; kind [500]: 0=A, 1=B.
  static [500, 2]: observed cover depth and barrier factor.
  reference [50, 32, 2]: median observed [Deff, Jcl] across 4 A objects.
No hidden dimension is used as a model input or target.
"""

from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEED = 101
N_CELL, N_PER, T = 50, 10, 32
HISTORY, HORIZON = 5, 3
TARGETS = ("Csurf", "Crebar", "Damage")


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    n = N_CELL * N_PER
    latent = np.zeros((n, T, 5))
    observed = np.full_like(latent, np.nan)
    cell = np.repeat(np.arange(N_CELL), N_PER)
    kind = np.tile(np.array([0] * 4 + [1] * 6), N_CELL)
    static = np.zeros((n, 2))

    # Shared cell regime: exposure, transport, and a persistent wetness anomaly.
    exposure = rng.uniform(0.72, 1.35, N_CELL)
    transport = rng.uniform(0.58, 1.48, N_CELL)
    wet = np.zeros((N_CELL, T))
    wet[:, 0] = rng.normal(0, 0.24, N_CELL)
    for t in range(1, T):
        wet[:, t] = 0.78 * wet[:, t - 1] + rng.normal(0, 0.15, N_CELL)

    for i in range(n):
        c = cell[i]
        cover = rng.uniform(0.75, 1.25)
        barrier = rng.uniform(0.82, 1.18)
        static[i] = [cover, barrier]
        obj_exp, obj_trans = rng.lognormal(0, 0.075, 2)
        crebar = 0.015
        damage = 0.0
        for t in range(T):
            season = 1 + 0.12 * np.sin(2 * np.pi * t / 12)
            # Exposure/wetness/transport -> surface concentration and diffusivity.
            csurf = (0.43 + 0.95 * exposure[c] * obj_exp * season)
            deff = 0.095 * transport[c] * obj_trans * barrier * np.exp(0.68 * wet[c, t])
            # Diffusivity + surface chloride -> inward chloride flux.
            jcl = deff * max(csurf - crebar, 0) * np.exp(-0.55 * cover)
            # Delayed accumulation at rebar -> thresholded degradation.
            crebar = crebar + 0.46 * jcl - 0.014 * crebar
            damage = damage + 0.052 * max(crebar - 0.30, 0) * (1 - damage)
            latent[i, t] = [deff, jcl, csurf, crebar, damage]

    # Moderate channel-specific measurement noise; visibility mask is strict.
    noise_sd = np.array([0.0025, 0.003, 0.015, 0.012, 0.003])
    noisy = np.maximum(latent + rng.normal(0, noise_sd, latent.shape), 0)
    observed[kind == 0, :, :2] = noisy[kind == 0, :, :2]
    observed[kind == 1, :, 2:] = noisy[kind == 1, :, 2:]
    reference = np.stack(
        [np.median(observed[(cell == c) & (kind == 0), :, :2], axis=0)
         for c in range(N_CELL)]
    )
    return latent, observed, cell, kind, static, reference


def build_samples(observed, cell, kind, static, reference, seed=SEED):
    rng = np.random.default_rng(seed + 1)
    permutation = rng.permutation(N_CELL)
    wrong = np.roll(permutation, 1)
    wrong_map = np.empty(N_CELL, dtype=int)
    wrong_map[permutation] = wrong
    assert np.all(wrong_map != np.arange(N_CELL))
    own, matched, shuffled, target, groups = [], [], [], [], []
    for i in np.flatnonzero(kind == 1):
        c = cell[i]
        for t in range(HISTORY - 1, T - HORIZON):
            hist = observed[i, t - HISTORY + 1:t + 1, 2:]
            # Same visible B history, static configuration, and forecast origin.
            x = np.r_[hist.ravel(), static[i], t / (T - 1)]
            own.append(x)
            matched.append(reference[c, t])
            shuffled.append(reference[wrong_map[c], t])
            target.append(observed[i, t + HORIZON, 2:])
            groups.append(c)
    own, matched, shuffled = map(np.asarray, (own, matched, shuffled))
    return {
        "A0": own,
        "A1": np.c_[own, matched],
        "A1-shuffled": np.c_[own, shuffled],
    }, np.asarray(target), np.asarray(groups), wrong_map


def splits(seed=SEED):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_CELL)
    return perm[:30], perm[30:40], perm[40:]


def score(y, pred):
    return np.array([(r2_score(y[:, j], pred[:, j]),
                      np.sqrt(mean_squared_error(y[:, j], pred[:, j])))
                     for j in range(3)])


def fit_all(features, y, groups, partitions, model_name, seed=SEED):
    train_cells, val_cells, test_cells = partitions
    train = np.isin(groups, train_cells)
    val = np.isin(groups, val_cells)
    test = np.isin(groups, test_cells)
    results = {}
    for arm, x in features.items():
        if model_name == "ridge":
            model = make_pipeline(StandardScaler(), Ridge(alpha=20.0))
            model.fit(x[train], y[train])
            pred_val = model.predict(x[val])
            pred_test = model.predict(x[test])
        else:
            # Flattened five-step history is a lightweight temporal MLP.
            sx, sy = StandardScaler(), StandardScaler()
            xt, yt = sx.fit_transform(x[train]), sy.fit_transform(y[train])
            model = MLPRegressor(hidden_layer_sizes=(48, 24), activation="relu",
                                 alpha=1.0, early_stopping=True,
                                 validation_fraction=0.15, n_iter_no_change=12,
                                 max_iter=180, random_state=seed)
            model.fit(xt, yt)
            pred_val = sy.inverse_transform(model.predict(sx.transform(x[val])))
            pred_test = sy.inverse_transform(model.predict(sx.transform(x[test])))
        results[arm] = {
            "val": score(y[val], pred_val),
            "test": score(y[test], pred_test),
            "test_pred": pred_test,
        }
    return results, test


def markdown_table(results, split="test"):
    rows = ["| Target | A0 R² / RMSE | A1 R² / RMSE | Shuffled R² / RMSE | ΔR² A1−A0 |",
            "|---|---:|---:|---:|---:|"]
    for j, target in enumerate(TARGETS):
        a, b, s = [results[k][split][j] for k in ("A0", "A1", "A1-shuffled")]
        fmt = lambda z: f"{z[0]:.3f} / {z[1]:.4f}"
        rows.append(f"| {target} | {fmt(a)} | {fmt(b)} | {fmt(s)} | {b[0]-a[0]:+.3f} |")
    return "\n".join(rows)


def make_figure(conditional, forecast):
    (ROOT / "figs").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, result) in zip(axes, (("Conditional ridge", conditional),
                                           ("Temporal MLP forecast", forecast))):
        x = np.arange(3)
        baseline = result["A0"]["test"][:, 1]
        for offset, arm, color in ((-0.15, "A1", "#157f70"),
                                   (0.15, "A1-shuffled", "#cf8b36")):
            gain = 100 * (baseline - result[arm]["test"][:, 1]) / baseline
            ax.bar(x + offset, gain, width=0.28, label=arm, color=color)
        ax.set_xticks(x, TARGETS)
        ax.set_title(title)
        ax.axhline(0, color="black", lw=0.7)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Held-out RMSE reduction vs A0 (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "heldout_rmse_reduction.png", dpi=160)
    plt.close(fig)


def evaluate_seed(seed, save_data=False):
    latent, observed, cell, kind, static, reference = simulate(seed)
    assert latent.shape == (500, 32, 5)
    assert np.sum(kind == 0) == 200 and np.sum(kind == 1) == 300
    assert np.isnan(observed[kind == 0, :, 2:]).all()
    assert np.isnan(observed[kind == 1, :, :2]).all()
    if save_data:
        (ROOT / "data").mkdir(exist_ok=True)
        filename = "basket.npz" if seed == SEED else f"basket_seed{seed}.npz"
        np.savez_compressed(ROOT / "data" / filename, latent=latent,
                            observed=observed, cell=cell, kind=kind,
                            static=static, reference=reference)
    features, y, groups, _ = build_samples(observed, cell, kind, static, reference, seed)
    partitions = splits(seed)
    ridge, _ = fit_all(features, y, groups, partitions, "ridge", seed)
    mlp, _ = fit_all(features, y, groups, partitions, "mlp", seed)
    return {"Ridge": ridge, "MLP": mlp}


def improvement(result, arm):
    baseline = result["A0"]["test"][:, 1]
    return 100 * (baseline - result[arm]["test"][:, 1]) / baseline


def verdict(correct, shuffled):
    positive = int(np.sum(correct > 0))
    beats = int(np.sum(correct > shuffled))
    mean = float(np.mean(correct))
    positive_mask = correct > 0
    comparable_shuffle = (
        positive >= 2
        and np.all(shuffled[positive_mask] > 0)
        and np.mean(shuffled[positive_mask]) >= 0.8 * np.mean(correct[positive_mask])
    )
    if positive == 3 and mean >= 10 and beats == 3:
        return "ROBUST SUPPORT"
    if positive >= 2 and mean > 0 and beats >= 2 and not comparable_shuffle:
        return "PROMISING BUT VARIABLE"
    return "NOT REPLICATED"


def replication_report(all_results):
    rows = ["| Model | Target | Seed | A0 RMSE | Correct 2D RMSE | Shuffled RMSE | Correct Improvement | Shuffled Improvement | R² A0 / Correct / Shuffled |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    summaries = ["| Model | Target | Mean Improvement | SD | Min | Max | Positive Seeds | ≥10% Seeds | Correct Beats Shuffled | Verdict |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for model in ("Ridge", "MLP"):
        for j, target in enumerate(TARGETS):
            correct_values, shuffled_values = [], []
            for seed in (101, 227, 419):
                result = all_results[seed][model]
                a, b, s = [result[arm]["test"][j] for arm in ("A0", "A1", "A1-shuffled")]
                correct, shuffled = improvement(result, "A1")[j], improvement(result, "A1-shuffled")[j]
                correct_values.append(correct)
                shuffled_values.append(shuffled)
                rows.append(f"| {model} | {target} | {seed} | {a[1]:.4f} | {b[1]:.4f} | {s[1]:.4f} | {correct:+.1f}% | {shuffled:+.1f}% | {a[0]:.3f} / {b[0]:.3f} / {s[0]:.3f} |")
            correct_values = np.asarray(correct_values)
            shuffled_values = np.asarray(shuffled_values)
            summaries.append(
                f"| {model} | {target} | {np.mean(correct_values):+.1f}% | "
                f"{np.std(correct_values, ddof=1):.1f} pp | {np.min(correct_values):+.1f}% | "
                f"{np.max(correct_values):+.1f}% | {np.sum(correct_values > 0)}/3 | "
                f"{np.sum(correct_values >= 10)}/3 | {np.sum(correct_values > shuffled_values)}/3 | "
                f"{verdict(correct_values, shuffled_values)} |"
            )
    crebar = np.array([improvement(all_results[s]["MLP"], "A1")[1] for s in (101, 227, 419)])
    crebar_shuffle = np.array([improvement(all_results[s]["MLP"], "A1-shuffled")[1] for s in (101, 227, 419)])
    crebar_verdict = verdict(crebar, crebar_shuffle)
    mean = {target: float(np.mean([improvement(all_results[s]["MLP"], "A1")[j]
                                  for s in (101, 227, 419)]))
            for j, target in enumerate(TARGETS)}
    section = f"""## 10. Three-Seed Replication

The frozen pipeline was rerun with seeds 227 and 419; seed 101 was recomputed unchanged. Each seed controls synthetic draws, wrong-cell assignment, whole-cell split, and MLP initialization. All rows are held-out test-cell results. R² values are ordered A0 / correct A1 / shuffled A1. Improvement is `100 × (RMSE_A0 − RMSE_arm) / RMSE_A0`.

{chr(10).join(rows)}

![Three-seed matched versus shuffled RMSE improvement](figs/three_seed_replication.png)

## 11. Replication Summary

SD is the sample standard deviation across three seeds, in percentage points. Verdicts apply the fixed rules in the replication request; “generally beats shuffled” means at least two of three seeds. Shuffled gains are treated as comparable when they are positive in every matched-positive seed and average at least 80% of those matched gains. This applies to MLP Csurf (shuffled mean +3.8% versus matched mean +3.9% over its two positive seeds).

{chr(10).join(summaries)}

For Crebar, the MLP matched prior improves RMSE by {', '.join(f'{v:+.1f}%' for v in crebar)} across seeds 101, 227, and 419. The corresponding shuffled changes are {', '.join(f'{v:+.1f}%' for v in crebar_shuffle)}. **Crebar verdict: {crebar_verdict}.** {'The three-seed result supports proceeding to a TFT comparison under the same design.' if crebar_verdict == 'ROBUST SUPPORT' else 'The three-seed result does not meet the preset TFT-readiness condition.'}

```text
THREE_SEED_REPLICATION_COMPLETED:
YES

SEEDS:
101, 227, 419

CSURF_MEAN_RMSE_IMPROVEMENT:
{mean['Csurf']:+.1f}%

CREBAR_MEAN_RMSE_IMPROVEMENT:
{mean['Crebar']:+.1f}%

DAMAGE_MEAN_RMSE_IMPROVEMENT:
{mean['Damage']:+.1f}%

CREBAR_POSITIVE_SEEDS:
{np.sum(crebar > 0)}/3

CREBAR_10PCT_OR_GREATER_SEEDS:
{np.sum(crebar >= 10)}/3

CREBAR_CORRECT_BEATS_SHUFFLED:
{np.sum(crebar > crebar_shuffle)}/3

CREBAR_REPLICATION_VERDICT:
{crebar_verdict}

READY_FOR_TFT_COMPARISON:
{'YES' if crebar_verdict == 'ROBUST SUPPORT' else 'NO'}

SIMULATOR_CHANGED:
NO

MASKS_CHANGED:
NO

TARGETS_CHANGED:
NO

MODEL_ARCHITECTURE_CHANGED:
NO
```

WAIT FOR HUMAN REVIEW.
"""
    return section, crebar_verdict


def make_replication_figure(all_results):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharey=True)
    for row, model in enumerate(("Ridge", "MLP")):
        for j, target in enumerate(TARGETS):
            ax = axes[row, j]
            seeds = (101, 227, 419)
            x = np.arange(3)
            correct = [improvement(all_results[s][model], "A1")[j] for s in seeds]
            shuffled = [improvement(all_results[s][model], "A1-shuffled")[j] for s in seeds]
            ax.bar(x - 0.16, correct, 0.3, color="#157f70", label="Correct")
            ax.bar(x + 0.16, shuffled, 0.3, color="#cf8b36", label="Shuffled")
            ax.axhline(0, color="black", lw=0.7)
            ax.set_xticks(x, [str(s) for s in seeds])
            ax.set_title(f"{model}: {target}")
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("RMSE reduction vs A0 (%)")
    axes[1, 0].set_ylabel("RMSE reduction vs A0 (%)")
    axes[0, 2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "three_seed_replication.png", dpi=160)
    plt.close(fig)


def main():
    latent, observed, cell, kind, static, reference = simulate()
    (ROOT / "data").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "data" / "basket.npz", latent=latent,
                        observed=observed, cell=cell, kind=kind,
                        static=static, reference=reference)
    assert latent.shape == (500, 32, 5)
    assert np.sum(kind == 0) == 200 and np.sum(kind == 1) == 300
    assert np.isnan(observed[kind == 0, :, 2:]).all()
    assert np.isnan(observed[kind == 1, :, :2]).all()
    features, y, groups, wrong_map = build_samples(observed, cell, kind, static, reference)
    partitions = splits()
    conditional, test_mask = fit_all(features, y, groups, partitions, "ridge")
    cond_gain = conditional["A1"]["test"][:, 0] - conditional["A0"]["test"][:, 0]
    cond_shuffle = conditional["A1-shuffled"]["test"][:, 0] - conditional["A0"]["test"][:, 0]
    cond_rmse_gain = (conditional["A0"]["test"][:, 1] - conditional["A1"]["test"][:, 1]) / conditional["A0"]["test"][:, 1]
    cond_shuf_rmse_gain = (conditional["A0"]["test"][:, 1] - conditional["A1-shuffled"]["test"][:, 1]) / conditional["A0"]["test"][:, 1]
    cond_pass = bool(np.any((cond_rmse_gain >= 0.10) & (cond_rmse_gain > cond_shuf_rmse_gain + 0.05)))
    if not cond_pass:
        raise RuntimeError("Conditional dependence gate failed; inspect simulator parameters.")
    forecast, _ = fit_all(features, y, groups, partitions, "mlp")
    fore_gain = forecast["A1"]["test"][:, 0] - forecast["A0"]["test"][:, 0]
    fore_shuffle = forecast["A1-shuffled"]["test"][:, 0] - forecast["A0"]["test"][:, 0]
    fore_rmse_gain = (forecast["A0"]["test"][:, 1] - forecast["A1"]["test"][:, 1]) / forecast["A0"]["test"][:, 1]
    fore_shuf_rmse_gain = (forecast["A0"]["test"][:, 1] - forecast["A1-shuffled"]["test"][:, 1]) / forecast["A0"]["test"][:, 1]
    success = bool(np.any((fore_rmse_gain >= 0.10) & (fore_rmse_gain > fore_shuf_rmse_gain + 0.05)))
    best = int(np.argmax(fore_rmse_gain))
    winner = TARGETS[best]
    assert abs(100 * fore_rmse_gain[1] - 26.1) < 0.1, "Seed 101 no longer reproduces the frozen result"
    all_results = {101: {"Ridge": conditional, "MLP": forecast}}
    for seed in (227, 419):
        all_results[seed] = evaluate_seed(seed)
    make_figure(conditional, forecast)
    make_replication_figure(all_results)
    replication, crebar_verdict = replication_report(all_results)
    report = f"""# P2_0927_01 master report

## 1. Objective

Test whether correctly matched 2D observations from A objects in a shared physical cell improve forecasts of 3D targets on B objects. A0 uses B history; A1 adds same-cell 2D reference; A1-shuffled assigns a wrong-cell reference.

## 2. Frozen design

Each object has a latent five-dimensional trajectory `[Deff, Jcl, Csurf, Crebar, Damage]`. Only `[Deff, Jcl]` is visible for type A and only `[Csurf, Crebar, Damage]` for type B. All objects follow the same simulator. The task forecasts B's three visible channels {HORIZON} steps ahead from its latest {HISTORY} visible 3D observations, static configuration, and time index. A1 adds the median visible A `[Deff, Jcl]` at the forecast origin in the same cell. The shuffled control substitutes a deranged wrong-cell reference at that time.

## 3. Simulator equations and logic

For cell `c`, sample shared exposure `E_c`, transport `K_c`, and persistent wetness `W_c(t) = 0.78 W_c(t−1) + ε_c(t)`. Object factors are small lognormal deviations. With object cover `h_i`, barrier `b_i`, and seasonal multiplier `S(t)`:

```
Csurf_i(t) = 0.43 + 0.95 E_c e_i S(t)
Deff_i(t)  = 0.095 K_c k_i b_i exp(0.68 W_c(t))
Jcl_i(t)   = Deff_i(t) max(Csurf_i(t) − Crebar_i(t−1), 0) exp(−0.55 h_i)
Crebar_i(t)= Crebar_i(t−1) + 0.46 Jcl_i(t) − 0.014 Crebar_i(t−1)
Damage_i(t)= Damage_i(t−1) + 0.052 max(Crebar_i(t) − 0.30, 0)(1 − Damage_i(t−1))
```

The directional chain is shared regime and object variation → exposure/transport → Deff and Csurf → Jcl → Crebar → Damage. Small independent observation noise is added before masks. Latent hidden channels never enter features or targets.

## 4. Dataset summary

- 50 cells × 10 objects = 500 objects; 4 A and 6 B per cell (200 A, 300 B).
- 32 time steps; 5 latent channels per object. Visible channels obey the strict A/B masks.
- 7,500 B forecast windows ({HISTORY} history steps; {HORIZON}-step horizon); 30/10/10 **whole cells** for train/validation/test, with seed {SEED}. The same windows and partitions serve all arms.
- `data/basket.npz` holds the arrays. See the data dictionary at the top of `src/run_experiment.py`.

## 5. Conditional dependence check

Ridge regression with standardized inputs, alpha 20, fitted on training cells. This is a pre-forecast gate using the same future target and visible inputs. Held-out **test-cell** metrics:

{markdown_table(conditional)}

Gate: at least one target has ≥10% relative RMSE reduction, exceeding the shuffled reduction by ≥5 percentage points. **{'PASS' if cond_pass else 'FAIL'}**. Crebar relative RMSE reductions: matched **{100 * cond_rmse_gain[1]:+.1f}%**, shuffled **{100 * cond_shuf_rmse_gain[1]:+.1f}%**. Validation cells were reserved and excluded from final test scoring.

## 6. Forecasting quick check

A lightweight temporal MLP receives the flattened five-step history (48 and 24 hidden units, early stopping, seed {SEED}); all arms use identical architecture and training cells. Held-out **test-cell** metrics:

{markdown_table(forecast)}

Quick-check criterion: at least one target has ≥10% relative RMSE reduction, exceeding the shuffled reduction by ≥5 percentage points. **{'PASS' if success else 'FAIL'}**. Crebar relative RMSE reductions: matched **{100 * fore_rmse_gain[1]:+.1f}%**, shuffled **{100 * fore_shuf_rmse_gain[1]:+.1f}%**.

## 7. Figure

![Relative held-out RMSE reduction for matched and shuffled priors](figs/heldout_rmse_reduction.png)

## 8. Final conclusion

The original seed-101 quick check supports the frozen big-basket prior hypothesis for **{winner}** ({100 * fore_rmse_gain[best]:+.1f}% RMSE reduction; ΔR² {fore_gain[best]:+.3f}). Across all three seeds, **Crebar has {crebar_verdict}** under the preset replication rule. The effect remains target-specific; the three channels show different gains. These are synthetic results, not evidence of field-data generalization.

## 9. Next recommendation

- Review the three-seed Crebar results and per-cell error changes.
- If approved, compare TFT under the same split, masks, and targets.
- Finally, test with real cross-object cell groupings when available.
"""
    report += "\n" + replication
    (ROOT / "P2_0927_01_MASTER_REPORT.md").write_text(report, encoding="utf-8")
    print(f"Three-seed replication: {crebar_verdict} | "
          f"READY_FOR_TFT_COMPARISON: {'YES' if crebar_verdict == 'ROBUST SUPPORT' else 'NO'}")


if __name__ == "__main__":
    main()

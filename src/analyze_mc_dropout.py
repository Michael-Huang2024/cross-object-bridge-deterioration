"""Summarize frozen forward-direction MC dropout outputs and make figures."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiment import ROOT, TARGETS
from run_configuration_confirmation import CONFIRM_SEEDS
from run_mc_dropout import OUT, ARMS, N_DRAWS, ORIGINAL, sha256


def rmse(y, p, horizon):
    if horizon == "pooled":
        return float(np.sqrt(np.mean((p - y) ** 2)))
    return float(np.sqrt(np.mean((p[:, horizon - 1] - y[:, horizon - 1]) ** 2)))


def load_one(seed, arm):
    directory = OUT / str(seed) / arm
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    assert progress["completed"] == N_DRAWS
    with np.load(directory / "aligned_test.npz") as data:
        index = {k: data[k].copy() for k in data.files}
    draws = np.load(directory / "mc_predictions.npy", mmap_mode="r")
    eval_pred = np.load(directory / "eval_prediction.npy")
    assert draws.shape == (N_DRAWS, 1500, 3, 3)
    return manifest, index, draws, eval_pred


def calculate():
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    summary_rows, draw_rows, sample_rows = [], [], []
    data = {}
    for seed in CONFIRM_SEEDS:
        for arm in ARMS:
            manifest, index, draws, eval_pred = load_one(seed, arm)
            truth = index["truth"]
            mean = np.mean(draws, axis=0, dtype=np.float64)
            std = np.std(draws, axis=0, ddof=1, dtype=np.float64)
            lo = np.quantile(draws, 0.025, axis=0)
            hi = np.quantile(draws, 0.975, axis=0)
            assert manifest["checkpoint_sha256"] == sha256(Path(manifest["checkpoint"]))
            assert np.mean(std > 1e-8) > 0.99
            data[(seed, arm)] = {"index": index, "truth": truth,
                                 "draws": draws, "eval": eval_pred,
                                 "mean": mean, "std": std, "lo": lo, "hi": hi,
                                 "manifest": manifest}
            for target, name in enumerate(TARGETS):
                for horizon in ("pooled", 1, 2, 3):
                    y = truth[:, :, target]
                    p = np.asarray(draws[:, :, :, target])
                    per_draw = np.array([rmse(y, p[d], horizon) for d in range(N_DRAWS)])
                    eval_error = rmse(y, eval_pred[:, :, target], horizon)
                    mean_error = rmse(y, mean[:, :, target], horizon)
                    if horizon == "pooled":
                        coverage = np.mean((y >= lo[:, :, target]) & (y <= hi[:, :, target]))
                        width = np.mean(hi[:, :, target] - lo[:, :, target])
                    else:
                        h = horizon - 1
                        coverage = np.mean((y[:, h] >= lo[:, h, target]) &
                                           (y[:, h] <= hi[:, h, target]))
                        width = np.mean(hi[:, h, target] - lo[:, h, target])
                    row = {"seed": seed, "arm": arm, "target": name,
                           "horizon": horizon, "eval_rmse": eval_error,
                           "mc_mean_prediction_rmse": mean_error,
                           "draw_rmse_mean": float(np.mean(per_draw)),
                           "draw_rmse_sd": float(np.std(per_draw, ddof=1)),
                           "draw_rmse_median": float(np.median(per_draw)),
                           "draw_rmse_q025": float(np.quantile(per_draw, 0.025)),
                           "draw_rmse_q975": float(np.quantile(per_draw, 0.975)),
                           "interval_coverage": float(coverage),
                           "interval_mean_width": float(width)}
                    summary_rows.append(row)
                    draw_rows.extend({"seed": seed, "arm": arm, "target": name,
                                      "horizon": horizon, "draw": draw,
                                      "rmse": value}
                                     for draw, value in enumerate(per_draw))
            for sample in range(1500):
                for h in range(3):
                    for target, name in enumerate(TARGETS):
                        sample_rows.append({"seed": seed, "arm": arm,
                                            "window_id": index["window_id"][sample],
                                            "object_id": int(index["object_id"][sample]),
                                            "cell": int(index["cell"][sample]),
                                            "forecast_origin": int(index["forecast_origin"][sample]),
                                            "horizon": h + 1, "target": name,
                                            "truth": float(truth[sample, h, target]),
                                            "eval_prediction": float(eval_pred[sample, h, target]),
                                            "mc_mean": float(mean[sample, h, target]),
                                            "mc_sd": float(std[sample, h, target]),
                                            "mc_q025": float(lo[sample, h, target]),
                                            "mc_q975": float(hi[sample, h, target])})
            print("ANALYZED", seed, arm, flush=True)
    summary = pd.DataFrame(summary_rows)
    draws_df = pd.DataFrame(draw_rows)
    samples = pd.DataFrame(sample_rows)
    improvement = []
    for seed in CONFIRM_SEEDS:
        for target in TARGETS:
            for horizon in ("pooled", 1, 2, 3):
                a = summary[(summary.seed == seed) & (summary.arm == "A0") &
                            (summary.target == target) & (summary.horizon == horizon)].iloc[0]
                b = summary[(summary.seed == seed) & (summary.arm == "A1") &
                            (summary.target == target) & (summary.horizon == horizon)].iloc[0]
                improvement.append({"seed": seed, "target": target, "horizon": horizon,
                                    "eval_improvement_pct": 100 * (a.eval_rmse - b.eval_rmse) / a.eval_rmse,
                                    "mc_mean_improvement_pct": 100 * (a.mc_mean_prediction_rmse -
                                                                       b.mc_mean_prediction_rmse) /
                                                               a.mc_mean_prediction_rmse,
                                    "a0_draw_rmse_sd": a.draw_rmse_sd,
                                    "a1_draw_rmse_sd": b.draw_rmse_sd,
                                    "a0_interval_width": a.interval_mean_width,
                                    "a1_interval_width": b.interval_mean_width,
                                    "a0_coverage": a.interval_coverage,
                                    "a1_coverage": b.interval_coverage})
    improvement = pd.DataFrame(improvement)
    for seed in CONFIRM_SEEDS:
        a, b = data[(seed, "A0")], data[(seed, "A1")]
        for key in ("window_id", "object_id", "forecast_origin", "cell", "truth"):
            assert np.array_equal(a["index"][key], b["index"][key])
        for j, target in enumerate(TARGETS):
            old_a = original[f"{seed}/A0"]["rmse"][j]
            old_b = original[f"{seed}/A1"]["rmse"][j]
            saved = improvement[(improvement.seed == seed) & (improvement.target == target) &
                                (improvement.horizon == "pooled")].iloc[0]
            historical = 100 * (old_a - old_b) / old_a
            assert abs(saved.eval_improvement_pct - historical) < 0.12
    summary.to_csv(OUT / "summary_metrics.csv", index=False)
    draws_df.to_csv(OUT / "draw_rmse.csv", index=False)
    samples.to_csv(OUT / "sample_predictions.csv.gz", index=False, compression="gzip")
    improvement.to_csv(OUT / "improvements.csv", index=False)
    return summary, draws_df, samples, improvement, data


def figures(draws, improvement, samples):
    # Full 100-draw RMSE distributions, grouped by train seed; all targets pooled over horizons.
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    for ax, target in zip(axes, TARGETS):
        for i, seed in enumerate(CONFIRM_SEEDS):
            for offset, arm, color in ((-0.17, "A0", "#4477aa"), (0.17, "A1", "#228833")):
                values = draws[(draws.target == target) & (draws.horizon == "pooled") &
                               (draws.seed == seed) & (draws.arm == arm)].rmse.to_numpy()
                ax.boxplot(values, positions=[i + offset], widths=0.25, patch_artist=True,
                           showfliers=False, boxprops={"facecolor": color, "alpha": 0.6},
                           medianprops={"color": "black"})
        ax.set_xticks(range(5), [str(s) for s in CONFIRM_SEEDS])
        ax.set_xlabel("Training / data seed")
        ax.set_ylabel(f"{target} RMSE (physical units)")
        ax.set_title(f"100 MC-dropout draw RMSE values · {target}, all three horizons")
        ax.grid(axis="y", alpha=0.2)
    axes[0].plot([], [], color="#4477aa", lw=7, label="A0 baseline")
    axes[0].plot([], [], color="#228833", lw=7, label="A1 matched 2D prior")
    axes[0].legend()
    fig.savefig(OUT / "mc_rmse_distributions.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    for ax, target in zip(axes, TARGETS):
        rows = improvement[(improvement.target == target) &
                           (improvement.horizon == "pooled")].sort_values("seed")
        x = np.arange(len(CONFIRM_SEEDS))
        ax.bar(x - 0.18, rows.eval_improvement_pct, 0.34, label="Ordinary eval",
               color="#4477aa")
        ax.bar(x + 0.18, rows.mc_mean_improvement_pct, 0.34,
               label="100-draw mean prediction", color="#228833")
        ax.set_xticks(x, [str(s) for s in CONFIRM_SEEDS])
        ax.set_xlabel("Training / data seed")
        ax.set_ylabel("A1 RMSE improvement vs A0 (%)")
        ax.set_title(f"{target}: ordinary eval versus MC-mean improvement")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend()
    fig.savefig(OUT / "improvement_by_seed.png", dpi=170)
    plt.close(fig)

    seed = CONFIRM_SEEDS[0]
    selected = samples[(samples.seed == seed) & (samples.horizon == 3)]
    object_id = int(selected.object_id.min())  # fixed rule, not chosen by outcome
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    for ax, target in zip(axes, TARGETS):
        rows = selected[(selected.object_id == object_id) &
                        (selected.target == target)]
        baseline = rows[rows.arm == "A0"].sort_values("forecast_origin")
        matched = rows[rows.arm == "A1"].sort_values("forecast_origin")
        assert np.array_equal(baseline.forecast_origin, matched.forecast_origin)
        x = baseline.forecast_origin.to_numpy() + 3
        ax.plot(x, baseline.truth, "k.-", label="Observed truth", linewidth=1.3)
        ax.plot(x, baseline.mc_mean, color="#4477aa", label="A0 MC mean")
        ax.fill_between(x, baseline.mc_q025, baseline.mc_q975,
                        color="#4477aa", alpha=0.16, label="A0 dropout 2.5–97.5%")
        ax.plot(x, matched.mc_mean, color="#228833", label="A1 MC mean")
        ax.fill_between(x, matched.mc_q025, matched.mc_q975,
                        color="#228833", alpha=0.16, label="A1 dropout 2.5–97.5%")
        ax.set_title(f"{target} · fixed object {object_id}, seed {seed}, H+3")
        ax.set_xlabel("Forecasted time index = origin + 3")
        ax.set_ylabel(f"{target} (physical units)")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=3, fontsize=8)
    fig.savefig(OUT / "representative_object.png", dpi=170)
    plt.close(fig)
    return object_id


def report(summary, improvement, object_id, data):
    rows = []
    for seed in CONFIRM_SEEDS:
        a = summary[(summary.seed == seed) & (summary.arm == "A0") &
                    (summary.target == "Crebar") & (summary.horizon == "pooled")].iloc[0]
        b = summary[(summary.seed == seed) & (summary.arm == "A1") &
                    (summary.target == "Crebar") & (summary.horizon == "pooled")].iloc[0]
        imp = improvement[(improvement.seed == seed) & (improvement.target == "Crebar") &
                          (improvement.horizon == "pooled")].iloc[0]
        rows.append(f"| {seed} | {a.eval_rmse:.5f} | {b.eval_rmse:.5f} | "
                    f"{imp.eval_improvement_pct:+.2f}% | {a.mc_mean_prediction_rmse:.5f} | "
                    f"{b.mc_mean_prediction_rmse:.5f} | {imp.mc_mean_improvement_pct:+.2f}% | "
                    f"{a.interval_mean_width:.5f} / {b.interval_mean_width:.5f} |")
    target_rows = []
    for target in TARGETS:
        subset = improvement[(improvement.target == target) &
                             (improvement.horizon == "pooled")]
        target_rows.append(f"| {target} | {subset.eval_improvement_pct.mean():+.2f}% | "
                           f"{subset.mc_mean_improvement_pct.mean():+.2f}% | "
                           f"{int((subset.eval_improvement_pct > 0).sum())}/5 | "
                           f"{int((subset.mc_mean_improvement_pct > 0).sum())}/5 |")
    horizon_rows = []
    for target in TARGETS:
        for h in (1, 2, 3):
            sub = improvement[(improvement.target == target) &
                              (improvement.horizon == h)]
            horizon_rows.append(f"| {target} | H+{h} | "
                                f"{sub.eval_improvement_pct.mean():+.2f}% | "
                                f"{sub.mc_mean_improvement_pct.mean():+.2f}% | "
                                f"{int((sub.mc_mean_improvement_pct > 0).sum())}/5 |")
    crebar = improvement[(improvement.target == "Crebar") &
                         (improvement.horizon == "pooled")]
    mean_eval = crebar.eval_improvement_pct.mean()
    mean_mc = crebar.mc_mean_improvement_pct.mean()
    sd_seed = crebar.mc_mean_improvement_pct.std(ddof=1)
    coverage = summary[(summary.target == "Crebar") &
                       (summary.horizon == "pooled")].groupby("arm").interval_coverage.mean()
    width = summary[(summary.target == "Crebar") &
                    (summary.horizon == "pooled")].groupby("arm").interval_mean_width.mean()
    within = summary[(summary.target == "Crebar") &
                     (summary.horizon == "pooled")].groupby("arm").draw_rmse_sd.mean()
    narrower_seeds = int((crebar.a1_interval_width < crebar.a0_interval_width).sum())
    lower_draw_sd_seeds = int((crebar.a1_draw_rmse_sd < crebar.a0_draw_rmse_sd).sum())
    seconds = sum(data[(s, arm)]["manifest"]["prediction_seconds"]
                  for s in CONFIRM_SEEDS for arm in ARMS)
    max_eval_relative_pct = 100 * max(
        max(data[(s, arm)]["manifest"]["eval_relative_rmse_difference"])
        for s in CONFIRM_SEEDS for arm in ARMS)
    report = f"""# MC dropout 补充分析：2D 参考帮助 3D 预测

## 范围与核对

仅分析冻结确认实验的五个种子 `613, 827, 1031, 1217, 1459`、两支模型 A0（B 对象自己的 3D 历史 + 原配置）和 A1（另加同物理单元 A 对象 2D 中位参考）。五对 checkpoint 全部存在且成功加载；没有重训。输入为 5 个历史步的 `[Csurf,Crebar,Damage]`，静态配置 `[EnvironmentClass,CoverThickness,MaterialClass]` 与预测起点 `origin_time`。A1 再加入起点处其他四个 A 对象观测 `[Deff,Jcl]` 的同单元中位值；不使用未来 2D 值。输出为未来 H+1、H+2、H+3 的 `[Csurf,Crebar,Damage]`。主指标为三步合并的 Crebar 原始物理单位 RMSE，改善率 `100 × (RMSE_A0 − RMSE_A1) / RMSE_A0`。

普通 eval 预测与原记录逐模型核对，三目标 RMSE 的最大相对差为 {max_eval_relative_pct:.3f}%（1217/A0 的 Damage，绝对差约 0.000011）；这些微小数值差异保留并如实报告。原报告的 **+11.8%** 来自配置阶段种子 101/227/419 的 Crebar 三步合并 RMSE 改善率均值；**+4.0%** 来自五个独立确认种子同一指标的均值。前者不纳入本次 MC 汇总。

## 方法与随机性检查

checkpoint 的 TFT `dropout=0.10`。模型内有效的 `nn.Dropout` 位于变量选择、静态上下文、LSTM 后门控、注意力、注意力后门控和位置前馈等模块；A0 有 18 个、A1 有 20 个，概率均为 0.10。单层 LSTM 内部 dropout 为 0。所用 TFT 路径未发现函数式 `F.dropout` 调用。Lightning 的 `predict` 会在开始时调用 `model.eval()`，因此本分析直接调用原模型 `forward`：整体先设 eval，仅将既有 dropout 模块设为 train；其他层（包括任何 BatchNorm）维持 eval。无梯度推理，权重哈希前后一致。预检中 613/A0 和 613/A1 各 10 次的测试预测在全部输出位置呈非零波动。每次 draw 使用不同的确定性种子，前 10 次保留计入 100 次。所有预测按 `window_id/object_id/forecast_origin/horizon/target` 对齐。测试集每模型 1500 个窗口，来自 10 个完整保留单元。

每个模型保存普通 eval 预测、100 次完整测试集预测、单样本预测均值/标准差/经验 2.5%–97.5% 分位、每次 draw 的 RMSE，以及 checkpoint 哈希、随机种子规则和耗时。该区间只表示固定权重下 dropout 产生的预测离散；**未经校准，不是覆盖全部观测噪声的 95% 预测区间**。

## 主要结果：Crebar（三个预测步合并）

| 种子 | eval A0 RMSE | eval A1 RMSE | eval 改善 | MC 均值 A0 RMSE | MC 均值 A1 RMSE | MC 改善 | 平均区间宽度 A0 / A1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

五种子 Crebar 改善率均值：普通 eval **{mean_eval:+.2f}%**；100 次 MC 预测平均后 **{mean_mc:+.2f}%**。MC 平均改善率的种子间标准差为 **{sd_seed:.2f} 个百分点**，这与同一模型内 100 次 dropout 的变化分开统计。Crebar 单次 draw RMSE 的模型内标准差跨种子均值：A0 **{within['A0']:.5f}**，A1 **{within['A1']:.5f}**；A1 在 {lower_draw_sd_seeds}/5 个种子里较低。Crebar dropout 经验区间平均覆盖率：A0 **{coverage['A0']:.1%}**、A1 **{coverage['A1']:.1%}**；平均宽度 A0 **{width['A0']:.5f}**、A1 **{width['A1']:.5f}**；A1 在 {narrower_seeds}/5 个种子里较窄。这些波动指标不支持“每个种子都降低不确定性”的说法。100 次预测的总推理耗时（不含加载与数据准备）约 **{seconds:.1f} 秒**。

## 目标和步长

| 目标 | 五种子平均 eval 改善 | 五种子平均 MC 改善 | eval 正改善种子 | MC 正改善种子 |
|---|---:|---:|---:|---:|
{chr(10).join(target_rows)}

| 目标 | 步长 | 五种子平均 eval 改善 | 五种子平均 MC 改善 | MC 正改善种子 |
|---|---|---:|---:|---:|
{chr(10).join(horizon_rows)}

各模型、目标和步长的 eval RMSE、MC 均值预测 RMSE、100 次 draw RMSE 的均值/标准差/中位数/2.5%/97.5% 分位、区间覆盖率及平均宽度，见 `summary_metrics.csv`。`draw_rmse.csv` 保存逐轮指标；`sample_predictions.csv.gz` 保存逐样本、逐步长、逐目标的真值和 MC 分布摘要。原始 100 次预测分别保存在每个种子/模型目录中的 `mc_predictions.npy`，对应索引在 `aligned_test.npz`。100 次 draw 是同一权重模型的随机推理，**不是 100 个独立训练实验**；未做独立样本显著性检验。

![A/B MC RMSE distributions](mc_rmse_distributions.png)

![Improvement by training seed](improvement_by_seed.png)

代表对象按事先固定规则选择：种子 613 测试集里 `object_id` 最小的 B 对象（ID {object_id}），展示它所有预测起点的 H+3 曲线，没有按误差或区间外观挑选。

![Fixed-rule representative object forecasts](representative_object.png)

## 中文简要结论

普通 eval 的五种子确认实验中，匹配的 2D 参考对主目标 Crebar 的平均 RMSE 改善为 {mean_eval:+.2f}%。MC 平均预测后，改善为 {mean_mc:+.2f}%；具体目标、步长和种子差异以上表及完整 CSV 为准。区间宽度和覆盖率描述固定模型的 dropout 离散，不能单独解释为完整预测不确定性。全部结论只适用于当前合成模拟器与冻结模型。

## Manuscript-ready Methods (English)

We performed a post hoc Monte Carlo (MC) dropout analysis on the ten frozen Temporal Fusion Transformer checkpoints from the five held-out confirmatory seeds (613, 827, 1031, 1217, and 1459), with one baseline and one matched-prior model per seed. The baseline used each B object's five-step observed Csurf, Crebar, and Damage history, the frozen static configuration, and the forecast origin; the matched-prior model additionally used the same-cell median of four A objects' observed Deff and Jcl values at the origin. Both models jointly predicted three future steps for Csurf, Crebar, and Damage. We retained the original cell-disjoint test sets and normalization. After loading each checkpoint, we set the model to evaluation mode and re-enabled only its existing dropout modules (p=0.10), leaving all other modules in evaluation mode. We obtained 100 no-gradient, full-test predictions using distinct deterministic random seeds, without changing weights or inputs. Predictions were matched by window, object, forecast origin, horizon, and target and analyzed in physical units. We compared ordinary evaluation RMSE with RMSE of the 100-draw mean prediction, summarized the RMSE distribution across draws, and computed empirical 2.5%–97.5% dropout prediction intervals, coverage, and width. We treated training-seed variation separately from conditional dropout variation and performed no independent-sample significance test on draws.

## Manuscript-ready Results (English)

All ten checkpoints loaded, and ordinary evaluation reproduced the archived three-target RMSE values within {max_eval_relative_pct:.3f}% relative error. For the prespecified pooled-horizon Crebar endpoint, the matched 2D prior reduced RMSE by a mean of {mean_eval:.2f}% across five seeds under ordinary evaluation and {mean_mc:.2f}% using the mean of 100 MC-dropout predictions. The between-seed standard deviation of the MC-mean improvement was {sd_seed:.2f} percentage points. Mean within-model standard deviations of draw-level Crebar RMSE were {within['A0']:.5f} for baseline and {within['A1']:.5f} for matched-prior models. The empirical dropout intervals covered {coverage['A0']:.1%} and {coverage['A1']:.1%} of observed Crebar values, respectively, with mean widths of {width['A0']:.5f} and {width['A1']:.5f}. These intervals capture stochastic variation induced by dropout for fixed trained models and were neither calibrated nor designed to include all observation noise. Target-, horizon-, and seed-specific estimates are provided in the accompanying tables and CSV files.

## 复现命令

```powershell
python -B src/run_mc_dropout.py --pilot
python -B src/run_mc_dropout.py --full
python -B src/analyze_mc_dropout.py
```

结果目录中的等价入口为 `python -B outputs/mc_dropout_forward/reproduce.py pilot|full|analyze`。从项目根目录 `D:\\P2_0927_01` 运行。脚本按每个模型的 `progress.json` 续跑，不覆盖 `outputs/configuration_confirmation` 中的历史记录。随机种子规则和每个 checkpoint 的 SHA-256、模型权重 SHA-256、dropout 模块清单、运行时间位于各模型的 `manifest.json`；中央配置记录见 `run_config.json`。
"""
    (OUT / "MC_DROPOUT_REPORT.md").write_text(report, encoding="utf-8")


def write_config(data):
    snapshot = json.loads((ROOT / "outputs" / "configuration_confirmation" /
                           "frozen_snapshot.json").read_text(encoding="utf-8"))
    configuration = {
        "direction": "matched A-object 2D prior for B-object 3D forecasting",
        "confirmatory_seeds": list(CONFIRM_SEEDS),
        "arms": list(ARMS), "mc_draws_per_model": N_DRAWS,
        "history": 5, "horizon": 3, "targets": list(TARGETS),
        "primary_metric": "Crebar pooled H+1:H+3 RMSE in physical units",
        "dropout_probability": 0.1,
        "draw_seed_formula": "20260929 + train_seed*1000 + arm_offset + draw_index",
        "arm_offsets": {"A0": 0, "A1": 500000},
        "frozen_configuration_snapshot_sha256": snapshot["sha256"],
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                          (ROOT / "src" / "run_mc_dropout.py",
                           ROOT / "src" / "analyze_mc_dropout.py",
                           ROOT / "src" / "run_experiment.py",
                           ROOT / "src" / "run_tft.py",
                           ROOT / "src" / "run_configuration_confirmation.py")},
        "checkpoints": {f"{seed}/{arm}": {
            "path": data[(seed, arm)]["manifest"]["checkpoint"],
            "sha256": data[(seed, arm)]["manifest"]["checkpoint_sha256"],
            "prediction_seconds": data[(seed, arm)]["manifest"]["prediction_seconds"]}
            for seed in CONFIRM_SEEDS for arm in ARMS},
    }
    (OUT / "run_config.json").write_text(json.dumps(configuration, indent=2,
                                                     ensure_ascii=False), encoding="utf-8")


def main():
    summary, draws, samples, improvement, data = calculate()
    object_id = figures(draws, improvement, samples)
    report(summary, improvement, object_id, data)
    write_config(data)
    print("ANALYSIS_COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    main()

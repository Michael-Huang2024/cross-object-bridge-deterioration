# MC dropout 补充分析：2D 参考帮助 3D 预测

## 范围与核对

仅分析冻结确认实验的五个种子 `613, 827, 1031, 1217, 1459`、两支模型 A0（B 对象自己的 3D 历史 + 原配置）和 A1（另加同物理单元 A 对象 2D 中位参考）。五对 checkpoint 全部存在且成功加载；没有重训。输入为 5 个历史步的 `[Csurf,Crebar,Damage]`，静态配置 `[EnvironmentClass,CoverThickness,MaterialClass]` 与预测起点 `origin_time`。A1 再加入起点处其他四个 A 对象观测 `[Deff,Jcl]` 的同单元中位值；不使用未来 2D 值。输出为未来 H+1、H+2、H+3 的 `[Csurf,Crebar,Damage]`。主指标为三步合并的 Crebar 原始物理单位 RMSE，改善率 `100 × (RMSE_A0 − RMSE_A1) / RMSE_A0`。

普通 eval 预测与原记录逐模型核对，三目标 RMSE 的最大相对差为 0.129%（1217/A0 的 Damage，绝对差约 0.000011）；这些微小数值差异保留并如实报告。原报告的 **+11.8%** 来自配置阶段种子 101/227/419 的 Crebar 三步合并 RMSE 改善率均值；**+4.0%** 来自五个独立确认种子同一指标的均值。前者不纳入本次 MC 汇总。

## 方法与随机性检查

checkpoint 的 TFT `dropout=0.10`。模型内有效的 `nn.Dropout` 位于变量选择、静态上下文、LSTM 后门控、注意力、注意力后门控和位置前馈等模块；A0 有 18 个、A1 有 20 个，概率均为 0.10。单层 LSTM 内部 dropout 为 0。所用 TFT 路径未发现函数式 `F.dropout` 调用。Lightning 的 `predict` 会在开始时调用 `model.eval()`，因此本分析直接调用原模型 `forward`：整体先设 eval，仅将既有 dropout 模块设为 train；其他层（包括任何 BatchNorm）维持 eval。无梯度推理，权重哈希前后一致。预检中 613/A0 和 613/A1 各 10 次的测试预测在全部输出位置呈非零波动。每次 draw 使用不同的确定性种子，前 10 次保留计入 100 次。所有预测按 `window_id/object_id/forecast_origin/horizon/target` 对齐。测试集每模型 1500 个窗口，来自 10 个完整保留单元。

每个模型保存普通 eval 预测、100 次完整测试集预测、单样本预测均值/标准差/经验 2.5%–97.5% 分位、每次 draw 的 RMSE，以及 checkpoint 哈希、随机种子规则和耗时。该区间只表示固定权重下 dropout 产生的预测离散；**未经校准，不是覆盖全部观测噪声的 95% 预测区间**。

## 主要结果：Crebar（三个预测步合并）

| 种子 | eval A0 RMSE | eval A1 RMSE | eval 改善 | MC 均值 A0 RMSE | MC 均值 A1 RMSE | MC 改善 | 平均区间宽度 A0 / A1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 613 | 0.01816 | 0.01734 | +4.51% | 0.01811 | 0.01735 | +4.22% | 0.03940 / 0.03606 |
| 827 | 0.02065 | 0.01897 | +8.11% | 0.02064 | 0.01908 | +7.60% | 0.04707 / 0.04032 |
| 1031 | 0.01882 | 0.01823 | +3.12% | 0.01860 | 0.01811 | +2.65% | 0.03647 / 0.04099 |
| 1217 | 0.01783 | 0.01727 | +3.13% | 0.01762 | 0.01701 | +3.43% | 0.03954 / 0.02994 |
| 1459 | 0.01947 | 0.01922 | +1.28% | 0.01901 | 0.01891 | +0.51% | 0.04354 / 0.03714 |

五种子 Crebar 改善率均值：普通 eval **+4.03%**；100 次 MC 预测平均后 **+3.68%**。MC 平均改善率的种子间标准差为 **2.59 个百分点**，这与同一模型内 100 次 dropout 的变化分开统计。Crebar 单次 draw RMSE 的模型内标准差跨种子均值：A0 **0.00018**，A1 **0.00016**；A1 在 3/5 个种子里较低。Crebar dropout 经验区间平均覆盖率：A0 **71.5%**、A1 **68.2%**；平均宽度 A0 **0.04120**、A1 **0.03689**；A1 在 4/5 个种子里较窄。这些波动指标不支持“每个种子都降低不确定性”的说法。100 次预测的总推理耗时（不含加载与数据准备）约 **127.2 秒**。

## 目标和步长

| 目标 | 五种子平均 eval 改善 | 五种子平均 MC 改善 | eval 正改善种子 | MC 正改善种子 |
|---|---:|---:|---:|---:|
| Csurf | -1.49% | -0.17% | 1/5 | 1/5 |
| Crebar | +4.03% | +3.68% | 5/5 | 5/5 |
| Damage | +14.76% | +14.59% | 4/5 | 4/5 |

| 目标 | 步长 | 五种子平均 eval 改善 | 五种子平均 MC 改善 | MC 正改善种子 |
|---|---|---:|---:|---:|
| Csurf | H+1 | -2.54% | -2.44% | 1/5 |
| Csurf | H+2 | -0.08% | +1.35% | 3/5 |
| Csurf | H+3 | -2.06% | +0.20% | 3/5 |
| Crebar | H+1 | +1.71% | +1.34% | 4/5 |
| Crebar | H+2 | +3.12% | +2.83% | 4/5 |
| Crebar | H+3 | +6.29% | +5.94% | 5/5 |
| Damage | H+1 | +16.25% | +15.16% | 4/5 |
| Damage | H+2 | +15.70% | +15.78% | 4/5 |
| Damage | H+3 | +12.59% | +13.07% | 3/5 |

各模型、目标和步长的 eval RMSE、MC 均值预测 RMSE、100 次 draw RMSE 的均值/标准差/中位数/2.5%/97.5% 分位、区间覆盖率及平均宽度，见 `summary_metrics.csv`。`draw_rmse.csv` 保存逐轮指标；`sample_predictions.csv.gz` 保存逐样本、逐步长、逐目标的真值和 MC 分布摘要。原始 100 次预测分别保存在每个种子/模型目录中的 `mc_predictions.npy`，对应索引在 `aligned_test.npz`。100 次 draw 是同一权重模型的随机推理，**不是 100 个独立训练实验**；未做独立样本显著性检验。

![A/B MC RMSE distributions](mc_rmse_distributions.png)

![Improvement by training seed](improvement_by_seed.png)

代表对象按事先固定规则选择：种子 613 测试集里 `object_id` 最小的 B 对象（ID 34），展示它所有预测起点的 H+3 曲线，没有按误差或区间外观挑选。

![Fixed-rule representative object forecasts](representative_object.png)

## 中文简要结论

普通 eval 的五种子确认实验中，匹配的 2D 参考对主目标 Crebar 的平均 RMSE 改善为 +4.03%。MC 平均预测后，改善为 +3.68%；具体目标、步长和种子差异以上表及完整 CSV 为准。区间宽度和覆盖率描述固定模型的 dropout 离散，不能单独解释为完整预测不确定性。全部结论只适用于当前合成模拟器与冻结模型。

## Manuscript-ready Methods (English)

We performed a post hoc Monte Carlo (MC) dropout analysis on the ten frozen Temporal Fusion Transformer checkpoints from the five held-out confirmatory seeds (613, 827, 1031, 1217, and 1459), with one baseline and one matched-prior model per seed. The baseline used each B object's five-step observed Csurf, Crebar, and Damage history, the frozen static configuration, and the forecast origin; the matched-prior model additionally used the same-cell median of four A objects' observed Deff and Jcl values at the origin. Both models jointly predicted three future steps for Csurf, Crebar, and Damage. We retained the original cell-disjoint test sets and normalization. After loading each checkpoint, we set the model to evaluation mode and re-enabled only its existing dropout modules (p=0.10), leaving all other modules in evaluation mode. We obtained 100 no-gradient, full-test predictions using distinct deterministic random seeds, without changing weights or inputs. Predictions were matched by window, object, forecast origin, horizon, and target and analyzed in physical units. We compared ordinary evaluation RMSE with RMSE of the 100-draw mean prediction, summarized the RMSE distribution across draws, and computed empirical 2.5%–97.5% dropout prediction intervals, coverage, and width. We treated training-seed variation separately from conditional dropout variation and performed no independent-sample significance test on draws.

## Manuscript-ready Results (English)

All ten checkpoints loaded, and ordinary evaluation reproduced the archived three-target RMSE values within 0.129% relative error. For the prespecified pooled-horizon Crebar endpoint, the matched 2D prior reduced RMSE by a mean of 4.03% across five seeds under ordinary evaluation and 3.68% using the mean of 100 MC-dropout predictions. The between-seed standard deviation of the MC-mean improvement was 2.59 percentage points. Mean within-model standard deviations of draw-level Crebar RMSE were 0.00018 for baseline and 0.00016 for matched-prior models. The empirical dropout intervals covered 71.5% and 68.2% of observed Crebar values, respectively, with mean widths of 0.04120 and 0.03689. These intervals capture stochastic variation induced by dropout for fixed trained models and were neither calibrated nor designed to include all observation noise. Target-, horizon-, and seed-specific estimates are provided in the accompanying tables and CSV files.

## 复现命令

```powershell
python -B src/run_mc_dropout.py --pilot
python -B src/run_mc_dropout.py --full
python -B src/analyze_mc_dropout.py
```

结果目录中的等价入口为 `python -B outputs/mc_dropout_forward/reproduce.py pilot|full|analyze`。从项目根目录 `D:\P2_0927_01` 运行。脚本按每个模型的 `progress.json` 续跑，不覆盖 `outputs/configuration_confirmation` 中的历史记录。随机种子规则和每个 checkpoint 的 SHA-256、模型权重 SHA-256、dropout 模块清单、运行时间位于各模型的 `manifest.json`；中央配置记录见 `run_config.json`。

# 08 P2_1020 最小修订方案

原则：模型、数据、实验结果和既有数字一律不变；只新增一段事后解释性分析、一张主表、一张补充表和若干句讨论。以下英文句子中的数字均来自本目录 CSV。

## 1. 冲突检查

| 位置 | 现有文字 | 本次结果 | 处理 |
|---|---|---|---|
| §4.3 正文、Table 6 | Csurf 8.84%、Crebar 12.40%、Damage −3.14% | 逐 seed 复算一致（误差 9.7e-17） | 不改 |
| §4.4 末段、S9 | Visible −2.43/−7.52/−22.94% | 四个评价范围 12 行全部复现 | 不改；新增一句解释原因 |
| §4.4 subgroup | 目标不在测量子集时 Crebar 13.88% vs 3.31% | 方向与对象级分析一致 | 不改，可引用为支持 |
| §4.4 Damage 饱和段 | 中龄 98.06%–100% 近饱和 | 本次 S2 占测试记录 74–82%（按目标时刻 latent ≥0.99） | 不冲突（口径不同：现有为年龄段内目标，本次为全部测试记录）；新增时注明口径 |
| §3.1 式(12) | "damage accumulates above 0.30" | 阈值作用于 Crebar | 建议改为 "when C_rebar exceeds 0.30"，避免误读为 Damage 阈值 |

## 2. 新增内容（按位置）

### §3.5 Evaluation（末尾加一段，约 80 词）
> A post hoc, descriptive case analysis relates the D00 gains to data conditions without retraining. For each seed, test cell, and object we recorded the Self-only RMSE, the density of the target's own visible history within the 60-month window, whether the target belongs to the assigned measurement subset, the number of same-cell donors available for the target channel, and the latent Damage stage at the target time (not activated, active below 0.99, or near saturation). Associations were summarized within seeds, because cells and objects of one seed share a trained model.

### §4.4 之后新增 §4.4.1 "Case-level sources of variation"（约 250 词 + Table 7a）
- Table 7a = `02_five_case_three_target_performance.csv` 的 Complete 部分（5 case × 3 指标，Self/Matched/Wrong RMSE、绝对变化、改善率）。Visible 部分放补充材料。
- 建议段落：
> The five populations shared the same design but differed in their gains: all three targets improved in seeds 1459 and 1031, both concentrations improved while Damage deteriorated in seeds 613 and 827, and seed 1217 improved only C_rebar (2.37%). Within every seed, test cells with larger Self-only RMSE tended to show larger C_surf and C_rebar gains, on both the complete grid and visible observations. At the object level, gains concentrated where the target variable was not measured: for C_rebar, matched references improved the pooled error in 5 of five seeds for such objects, but in 1 of five when the target was measured. Because visible observations exist only for measured targets, this pattern is consistent with the reversal on visible observations reported in Supplementary Table S9. On the complete grid, same-cell references outperformed wrong-cell references for both concentrations in all five seeds, while the two conditions supplied similar amounts of donor information.

### §4.4 Damage 段（替换/补充 2 句）
> All objects exceeded the C_rebar activation threshold of 0.30 within 4–39 model months, before the earliest test target at month 61, so the threshold itself cannot account for the differences between seeds. Damage deterioration was instead concentrated in near-saturated targets that the Self-only model already predicted closely, for example in seed 613, where the RMSE on these targets rose from 0.0078 to 0.0180, whereas seeds 1031 and 1459, whose Self-only errors in this stage were larger, gained 40.4% and 18.6%.

### §5.1 Discussion（加 1 段，约 120 词）
> These case-level results suggest when a related-object reference is worth adding: when the target variable is unmeasured or poorly predicted from its own history, and when the donors share the target's environment. They also show when it is not: when the own forecast is already accurate, as for saturated Damage, the reference can introduce bias. Seed 1217 illustrates the limit, since it had the lowest Self-only C_surf error and the only negative C_surf gain. These conditions could form selection rules for an automated data-selection agent. Because only five populations were analysed post hoc, and each population was trained once, the patterns are hypotheses rather than established effects.

（导师 10/18 要求的 agent significance 放在这里，一两句即可。）

### §6 Conclusions
暂不修改；导师认可本次分析后再决定是否加一句适用条件。

## 3. 补充材料
- 新增 Table S9a：Visible 部分的 5 case × 3 指标（来自 02 CSV）。
- 新增 Table S9b：三个年龄段 × 三指标（来自 `s2_age_band_performance.csv`）。
- 新增 Table S9c：Damage 阶段表（来自 `s2_damage_stage_performance.csv`）。
- 新增 Figure S4b（可选）：Cell 级 Self RMSE vs 改善率散点，5 个 case 分色，不拟合总体回归线。

## 4. 不改
Abstract、Introduction、§3.6–3.7、§4.5–4.7、所有既有表格数字。

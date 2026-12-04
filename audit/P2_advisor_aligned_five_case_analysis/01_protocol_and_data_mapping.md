# 01 实验与文件身份核查（Protocol and Data Mapping）

生成时间：2026-10-28 17:36 EDT。本目录全部数值由 `scripts/` 中的脚本从 D00 已保存文件计算得到；未训练、未推理、未重新生成数据，原始结果与 Word 文件未改动。

## 1. 五个 case 的身份

五个 case 即 P2_1020 §3.4、§4.3–4.4 中 D00 的五个总体 seed：613、827、1031、1217、1459。每个 seed 是一套独立生成的 500 对象 / 50 Cell 模拟总体，并各自训练了一次 Self-only、Matched、Wrong-cell 三个模型。

| 用途 | 文件（相对 `D:\P2_0927_01\outputs\`） |
|---|---|
| 源数据（latent / noisy） | `extended_monthly_source\20261004_184616_ET\seed_<case>\monthly_source.npz` |
| 观测计划、可见 mask | `incomplete_dataset_build\20261004_192231_ET\seed_<case>\visible\object_plans.csv`、`frozen_masks.npz`、`common_visible.npz` |
| 训练监督标签 | `...\seed_<case>\supervision\train.npz`（`supervised_indices`、`target_observed_mask`） |
| Donor 来源记录 | `...\seed_<case>\donor_provenance\test_matched_basket.npz`、`test_wrong_basket.npz` |
| 测试预测（三方法） | `tft_formal_gpu\20261004_200259_ET\evaluation\seed_<case>_<method>_predictions.npz` |
| 论文已有汇总 | `stage6_d00_results\20261005_081948_ET\main_metrics.csv`；Supplementary v74 Table S9 |

## 2. 配对与索引核查

|   Case |   测试查询 |   测试对象 |   测试Cell | 均为test分区   | 均为B对象   | 三方法配对一致   | 真值=源noisy[origin+h]   | 可见mask=frozen final_observed   |
|-------:|-------:|-------:|---------:|:-----------|:--------|:----------|:----------------------|:-------------------------------|
|    613 |  10680 |     60 |       10 | True       | True    | True      | True                  | True                           |
|    827 |  10680 |     60 |       10 | True       | True    | True      | True                  | True                           |
|   1031 |  10680 |     60 |       10 | True       | True    | True      | True                  | True                           |
|   1217 |  10680 |     60 |       10 | True       | True    | True      | True                  | True                           |
|   1459 |  10680 |     60 |       10 | True       | True    | True      | True                  | True                           |

- 每个 case 的测试集为 10 个 Cell、60 个 B 对象、10,680 个预测起点，三方法使用完全相同的对象、起点、真值。
- 预测 `[N, h=1..3, target]` 对应的目标月份索引为 `forecast_origin + h`（0 起），年龄为 `origin + h + 1` 月；该约定经"保存真值 = 源 noisy 数组在该位置的值"逐元素验证。

## 3. Complete-grid 复现

逐 seed、逐方法、逐指标重算的合并三步 RMSE 与 stage6 `main_metrics.csv` 的最大绝对差为 9.7e-17（浮点误差级）。

## 4. Supplementary Table S9 复现（Visible 分析的前提）

先复现 S9 的四个评价范围，再开展任何 Visible 分层。复现规则：`full_noisy` = 全部位置；`age_scheduled` = 目标月份在指定年龄段且为计划观测月；`age_scheduled_measured` = 再要求目标变量属于该对象的测量子集；`actual_visible` = `frozen_masks.final_observed[对象, origin+h, 目标通道]`。RMSE 为每个 seed 内合并三步残差开方，跨 seed 取均值；改善率先逐 seed 计算再平均（SD 为 ddof=1）。

| 评价范围                   | 指标     |   复算Self |   S9 Self |   复算Matched |   S9 Matched | 复算改善±SD        | S9改善±SD        | 改善seed数   | 记录数(min–max)   | 唯一标签        | 对象    | 一致   |
|:-----------------------|:-------|---------:|----------:|------------:|-------------:|:---------------|:---------------|:----------|:---------------|:------------|:------|:-----|
| full_noisy             | Csurf  |  0.1658  |   0.1658  |     0.14924 |      0.14924 | 8.84 ± 8.72    | 8.84 ± 8.72    | 4/4       | 32040–32040    | 10800–10800 | 60–60 | ✓    |
| full_noisy             | Crebar |  0.10487 |   0.10487 |     0.09043 |      0.09043 | 12.40 ± 9.89   | 12.40 ± 9.89   | 5/5       | 32040–32040    | 10800–10800 | 60–60 | ✓    |
| full_noisy             | Damage |  0.04826 |   0.04826 |     0.04931 |      0.04931 | -3.14 ± 14.50  | -3.14 ± 14.50  | 2/2       | 32040–32040    | 10800–10800 | 60–60 | ✓    |
| age_scheduled          | Csurf  |  0.14007 |   0.14007 |     0.12592 |      0.12592 | 9.29 ± 6.28    | 9.29 ± 6.28    | 5/5       | 13345–13358    | 4500–4500   | 60–60 | ✓    |
| age_scheduled          | Crebar |  0.0822  |   0.0822  |     0.0765  |      0.0765  | 6.95 ± 7.05    | 6.95 ± 7.05    | 4/4       | 13345–13358    | 4500–4500   | 60–60 | ✓    |
| age_scheduled          | Damage |  0.04046 |   0.04046 |     0.04032 |      0.04032 | -2.11 ± 14.21  | -2.11 ± 14.21  | 2/2       | 13345–13358    | 4500–4500   | 60–60 | ✓    |
| age_scheduled_measured | Csurf  |  0.05302 |   0.05302 |     0.05309 |      0.05309 | -0.17 ± 8.80   | -0.17 ± 8.80   | 2/2       | 5163–7339      | 1740–2475   | 27–34 | ✓    |
| age_scheduled_measured | Crebar |  0.0349  |   0.0349  |     0.03677 |      0.03677 | -5.37 ± 6.22   | -5.37 ± 6.22   | 1/1       | 6587–8370      | 2220–2820   | 27–34 | ✓    |
| age_scheduled_measured | Damage |  0.01483 |   0.01483 |     0.01719 |      0.01719 | -18.93 ± 37.10 | -18.93 ± 37.10 | 3/3       | 5477–7702      | 1845–2595   | 22–33 | ✓    |
| actual_visible         | Csurf  |  0.04612 |   0.04612 |     0.04729 |      0.04729 | -2.43 ± 12.40  | -2.43 ± 12.40  | 2/2       | 3338–4721      | 1128–1591   | 26–34 | ✓    |
| actual_visible         | Crebar |  0.03126 |   0.03126 |     0.03365 |      0.03365 | -7.52 ± 6.79   | -7.52 ± 6.79   | 1/1       | 3727–5070      | 1256–1711   | 27–34 | ✓    |
| actual_visible         | Damage |  0.01319 |   0.01319 |     0.01601 |      0.01601 | -22.94 ± 30.88 | -22.94 ± 30.88 | 2/2       | 3206–4312      | 1081–1456   | 22–32 | ✓    |

**结论：12 行全部与 S9 一致（按 S9 的小数位比较），mask、预测索引、评价范围和 RMSE 计算口径确认无误。** 因此本次 Visible 分层可以继续。

额外核查：Visible 范围内的每条记录都来自"目标变量在测量子集内"的对象（5/5 seed 为真）。这意味着 Visible 结果天然只覆盖"目标自身有测量"的对象。

## 5. 四类信息的严格区分

| 类别 | D00 中的含义 | 本次分析如何使用 |
|---|---|---|
| ① 原始可见数据 | 每个对象在其 240 个月记录段内、按计划间隔、经随机/连续删除后剩下的 2 或 3 个变量 | 计算自身观测密度、缺失率 |
| ② 实际训练监督 | 只用 train 分区 B 对象在未来 1–3 月的可见目标标签；三方法完全相同（同一 `supervision\train.npz`） | 统计各 case、各年龄段的有效监督标签数 |
| ③ 额外 Donor 参考 | Matched：同 Cell 另外 9 个对象在预测起点前 60 个月内的最近可见值，压缩为每通道 4 个数（中位数、可用比例、陈旧度、缺失指示），共 20 维；Wrong-cell：同样格式，来自同分区另一个固定 Cell | 统计每个预测时刻的有效 donor 数、覆盖率、陈旧度 |
| ④ 完整模拟真值 | latent 状态与 complete noisy grid | 只用于评价与回顾性分层（如 Damage 阶段），模型从未见过 |

**因此 Matched 相对 Self-only 的增量 = ③ Donor Summary，不是新增的完整 5D 监督标签。** 两者的训练标签（②）完全相同。

## 6. 导师说法与 D00 的对应

| 导师说法 | D00 中最接近的对象 | 差别 |
|---|---|---|
| "原始 3D→3D baseline" | D00 中不存在纯 3D 模型。最接近的是 32 步 baseline 实验的 A0（只用 B 对象 3 个目标的历史）| D00 Self-only 已使用目标对象自身全部可见通道（每个对象 2 或 3 个，变量随机）|
| "加入额外 5D 数据" | Matched：同 Cell donor 摘要 | 不增加监督标签，只增加预测时的参考输入 |
| "相关数据 / 同 Group" | Matched（同 Cell） vs Wrong-cell（异 Cell） | D00 的 Matched donor 全部同 Cell，Cell 内无法再比较"同组 vs 不同组" |

## 7. 排除的文件

`Paper2_v74_FigTable_Review_20261020\derived_data\object_level_gain.csv` 与 `object_run_level.csv` 的列为 `noise_pct, object_id(2000018…), group_id, age_type, mse_g5, mse_nr`，属于 §3.7 独立评价（G5 vs noRef，270 对象），**不属于 D00 五个 case**，本次未使用。本次对象级结果全部由 D00 预测文件重新计算。

## 8. 不变性

源文件只以只读副本读取；本次未写入 `outputs\` 或任何 Word 文件。输入文件 SHA-256 见 `supporting/input_manifest_sha256.csv`。

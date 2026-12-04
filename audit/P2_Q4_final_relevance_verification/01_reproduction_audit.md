# 01 复现与质量控制审计

环境：D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe；Python 3.11.9；torch 2.11.0+cu128（CUDA 12.8）；pytorch_forecasting 1.8.0；numpy 2.4.6；pandas 3.0.3；NVIDIA GeForce RTX 4060。与上一轮冻结模型反事实实验相同（训练时的 C:\Python314 环境已缺失依赖，见 audit/P2_damage_frozen_counterfactual/00_environment_and_reproduction.md）。adapter.py 为 D5 原文件逐字节副本；确定性设置、batch 128、shuffle False 与 evaluate.py 相同。

## QC1 A、D 逐点复现

A（Matched best.pt + matched 参考）与上一轮及正式 matched 预测比较；D（Matched best.pt + wrong 参考）与上一轮比较。门槛：RMSE 差 < 1e-6 且逐点差 < 1e-4。结果：**全部通过**；最大逐点差 = 0，最大 RMSE 差 = 0。Matched best.pt 的 sha256 与 fixed_checkpoint_manifest 一致。

| seed | condition | compared_with | target | RMSE_rerun | abs_RMSE_diff | max_abs_pointwise_diff | passed |
|---|---|---|---|---|---|---|---|
| 613 | A | previous_counterfactual_run | Csurf | 0.14703 | 0 | 0 | True |
| 613 | A | previous_counterfactual_run | Crebar | 0.069144 | 0 | 0 | True |
| 613 | A | previous_counterfactual_run | Damage | 0.049112 | 0 | 0 | True |
| 613 | A | formal_predictions | Csurf | 0.14703 | 0 | 0 | True |
| 613 | A | formal_predictions | Crebar | 0.069144 | 0 | 0 | True |
| 613 | A | formal_predictions | Damage | 0.049112 | 0 | 0 | True |
| 613 | D | previous_counterfactual_run | Csurf | 0.16516 | 0 | 0 | True |
| 613 | D | previous_counterfactual_run | Crebar | 0.074037 | 0 | 0 | True |
| 613 | D | previous_counterfactual_run | Damage | 0.047891 | 0 | 0 | True |
| 827 | A | previous_counterfactual_run | Csurf | 0.15276 | 0 | 0 | True |
| 827 | A | previous_counterfactual_run | Crebar | 0.10092 | 0 | 0 | True |
| 827 | A | previous_counterfactual_run | Damage | 0.028718 | 0 | 0 | True |
| 827 | A | formal_predictions | Csurf | 0.15276 | 0 | 0 | True |
| 827 | A | formal_predictions | Crebar | 0.10092 | 0 | 0 | True |
| 827 | A | formal_predictions | Damage | 0.028718 | 0 | 0 | True |
| 827 | D | previous_counterfactual_run | Csurf | 0.17108 | 0 | 0 | True |
| 827 | D | previous_counterfactual_run | Crebar | 0.11879 | 0 | 0 | True |
| 827 | D | previous_counterfactual_run | Damage | 0.028484 | 0 | 0 | True |
| 1031 | A | previous_counterfactual_run | Csurf | 0.16511 | 0 | 0 | True |
| 1031 | A | previous_counterfactual_run | Crebar | 0.072828 | 0 | 0 | True |
| 1031 | A | previous_counterfactual_run | Damage | 0.044219 | 0 | 0 | True |
| 1031 | A | formal_predictions | Csurf | 0.16511 | 0 | 0 | True |
| 1031 | A | formal_predictions | Crebar | 0.072828 | 0 | 0 | True |
| 1031 | A | formal_predictions | Damage | 0.044219 | 0 | 0 | True |
| 1031 | D | previous_counterfactual_run | Csurf | 0.16807 | 0 | 0 | True |
| 1031 | D | previous_counterfactual_run | Crebar | 0.080741 | 0 | 0 | True |
| 1031 | D | previous_counterfactual_run | Damage | 0.044676 | 0 | 0 | True |
| 1217 | A | previous_counterfactual_run | Csurf | 0.12875 | 0 | 0 | True |
| 1217 | A | previous_counterfactual_run | Crebar | 0.10701 | 0 | 0 | True |
| 1217 | A | previous_counterfactual_run | Damage | 0.083377 | 0 | 0 | True |
| 1217 | A | formal_predictions | Csurf | 0.12875 | 0 | 0 | True |
| 1217 | A | formal_predictions | Crebar | 0.10701 | 0 | 0 | True |
| 1217 | A | formal_predictions | Damage | 0.083377 | 0 | 0 | True |
| 1217 | D | previous_counterfactual_run | Csurf | 0.13096 | 0 | 0 | True |
| 1217 | D | previous_counterfactual_run | Crebar | 0.12712 | 0 | 0 | True |
| 1217 | D | previous_counterfactual_run | Damage | 0.083058 | 0 | 0 | True |
| 1459 | A | previous_counterfactual_run | Csurf | 0.15255 | 0 | 0 | True |
| 1459 | A | previous_counterfactual_run | Crebar | 0.10228 | 0 | 0 | True |
| 1459 | A | previous_counterfactual_run | Damage | 0.041109 | 0 | 0 | True |
| 1459 | A | formal_predictions | Csurf | 0.15255 | 0 | 0 | True |
| 1459 | A | formal_predictions | Crebar | 0.10228 | 0 | 0 | True |
| 1459 | A | formal_predictions | Damage | 0.041109 | 0 | 0 | True |
| 1459 | D | previous_counterfactual_run | Csurf | 0.1587 | 0 | 0 | True |
| 1459 | D | previous_counterfactual_run | Crebar | 0.10767 | 0 | 0 | True |
| 1459 | D | previous_counterfactual_run | Damage | 0.045258 | 0 | 0 | True |

## QC2 X-real 真实 donor 来源审计

构造脚本对每个被选 donor 断言：Cell ≠ 目标 Cell；分区 = test；该对象该通道在所取月份确有可见观测（observed_mask=True）；取值月份 ≤ 预测起点且陈旧度 ≤ 59；同一通道内 donor 对象不重复；数值有限。所有断言通过（脚本未报错）。donor 对象号与月份逐查询、逐通道保存在 donor_indices/seed_<s>_X.npz（donor_object_ids、donor_step_indices；-1 为空位），随机打破平局规则 default_rng(seed×100000+raw_query_row)。

## QC3 20 维特征一致性

- X-real exact 查询：count/9、中位陈旧度/60、无 donor 标记 15 维与 A **逐位相同**（断言通过）；只有 5 个中位数槽不同。
- X-real tolerance 查询：count 与无 donor 标记与 A 逐位相同；陈旧度槽差 ≤ 3/60。
- X-slot：15 个覆盖槽与 A 逐位相同（断言通过）；中位数来源见 donor_indices 中 x_slot_source（D_wrong_basket_median / X_real_median / incomplete）。
- Y2 high/low：15 个覆盖槽与 X-real 逐位相同（断言通过）。

## QC4 新输入的训练分布支持度

最近邻距离以 A 测试参考到训练参考的 P99 为界；中位数槽以训练值 [P0.5, P99.5] 为界。所有新参考的越界比例均 < 5%，未触发标注阈值。

| seed | reference | queries | nn_dist_gt_A_P99_pct | Deff_median_outside_train_P0.5_P99.5_pct | Jcl_median_outside_train_P0.5_P99.5_pct | Csurf_median_outside_train_P0.5_P99.5_pct | Crebar_median_outside_train_P0.5_P99.5_pct | Damage_median_outside_train_P0.5_P99.5_pct |
|---|---|---|---|---|---|---|---|---|
| 613 | A | 10680 | 1.0019 | 0.31498 | 0.53084 | 1.7761 | 3.431 | 0.89566 |
| 613 | D | 10680 | 1.7603 | 0.98505 | 0.65194 | 0.36259 | 1.3738 | 0.86118 |
| 613 | X_real | 6992 | 2.1167 | 0.10542 | 0.4207 | 1.0618 | 2.5586 | 0.7027 |
| 613 | X_slot | 9341 | 1.017 | 1.1061 | 0.37425 | 0.56288 | 1.3612 | 0.3981 |
| 827 | A | 10680 | 1.0019 | 0.75036 | 0 | 0 | 0.26529 | 0.87977 |
| 827 | D | 10680 | 1.882 | 1.4089 | 0 | 3.4911 | 0.24628 | 0.56405 |
| 827 | X_real | 7321 | 2.1855 | 0.38342 | 0.1858 | 0.77893 | 0 | 0.26871 |
| 827 | X_slot | 9293 | 0.64565 | 1.3436 | 0.071023 | 0.070156 | 0 | 0.3904 |
| 1031 | A | 10680 | 1.0019 | 0.273 | 0.95067 | 1.0379 | 0 | 0.66616 |
| 1031 | D | 10680 | 1.0861 | 0.41769 | 1.0632 | 1.1974 | 0 | 0.36819 |
| 1031 | X_real | 7399 | 0.50007 | 0.27589 | 0.74868 | 1.1596 | 0 | 0.68068 |
| 1031 | X_slot | 9825 | 1.0789 | 0.25657 | 0.41287 | 0.97763 | 0 | 0.20941 |
| 1217 | A | 10680 | 1.0019 | 0.2485 | 0.23807 | 0 | 0.061501 | 0.54454 |
| 1217 | D | 10680 | 2.4813 | 0.3466 | 0.48984 | 0 | 0.069032 | 0.82772 |
| 1217 | X_real | 7203 | 2.0131 | 0.067877 | 0.36779 | 0 | 0.056487 | 0.64808 |
| 1217 | X_slot | 9119 | 4.4303 | 0.34965 | 0.50853 | 0 | 0.073551 | 0.37902 |
| 1459 | A | 10680 | 1.0019 | 0.40812 | 0.33514 | 0.80559 | 0 | 0.70141 |
| 1459 | D | 10680 | 1.1236 | 0.11335 | 0.25878 | 0.069308 | 0 | 0.69751 |
| 1459 | X_real | 7372 | 1.8991 | 0.95602 | 0.31068 | 0.14569 | 0 | 0.82554 |
| 1459 | X_slot | 9850 | 2.2843 | 0.50063 | 0.33865 | 0.1167 | 0 | 1.1895 |

## QC5 测试对象与预测起点一致

所有条件的预测文件 object_id、forecast_origin、window_id 与测试缓存逐项相等（分析脚本断言）；真值取自正式 predictions.npz 的 truth。

## QC6 不使用未来真值或测试误差选择 donor

X-real 选择只用 A 的 donor 数和陈旧度、候选对象可见观测时间；Y2 只用 S_hist（起点前可见值）或 S_cfg（静态配置）。latent 只在 Y3 事后诊断中使用。所有规则在推理前写入 00_preregistered_rules.md。

## QC7 Bootstrap 聚类结构

每个 seed 内按 10 个测试 Cell 整体有放回抽样，2000 次，default_rng(20261028)；总体量 = 五个 seed 的 ΔMSE 等权平均。

## QC8 匹配失败记录

| seed | exact_pct | tolerance_pct | unmatched_pct | informative_pct | trivially_matched_all_channels_no_donor | x_slot_incomplete_pct |
|---|---|---|---|---|---|---|
| 613 | 27.547 | 37.921 | 34.532 | 96.049 | 422 | 12.537 |
| 827 | 25.946 | 42.603 | 31.451 | 96.386 | 386 | 12.987 |
| 1031 | 30.215 | 39.064 | 30.721 | 93.071 | 740 | 8.0056 |
| 1217 | 23.464 | 43.979 | 32.556 | 99.822 | 19 | 14.616 |
| 1459 | 26.835 | 42.191 | 30.974 | 96.199 | 406 | 7.7715 |

unmatched 查询保留 A 输入、标记为 unmatched，不进入 X-real 结果；原因逐通道记录（unmatched_staleness；候选不足为 0），见 02_donor_matching_quality.csv。

## Y2 充足性

| seed | similarity | xreal_matched_informative_queries | valid_Y2_queries | valid_pct_of_all_queries | valid_pct_of_eligible | cells_covered | sufficient | mean_sim_high | mean_sim_low |
|---|---|---|---|---|---|---|---|---|---|
| 613 | hist | 6570 | 4301 | 40.272 | 65.464 | 10 | True | -0.52427 | -0.95216 |
| 613 | cfg | 6570 | 6180 | 57.865 | 94.064 | 10 | True | -1.4621 | -2.3449 |
| 827 | hist | 6935 | 3961 | 37.088 | 57.116 | 10 | True | -0.51491 | -0.96993 |
| 827 | cfg | 6935 | 6330 | 59.27 | 91.276 | 10 | True | -1.3677 | -2.1869 |
| 1031 | hist | 6659 | 4230 | 39.607 | 63.523 | 10 | True | -0.53896 | -1.0234 |
| 1031 | cfg | 6659 | 6202 | 58.071 | 93.137 | 10 | True | -1.4278 | -2.2244 |
| 1217 | hist | 7184 | 4537 | 42.481 | 63.154 | 10 | True | -0.58517 | -1.0138 |
| 1217 | cfg | 7184 | 6790 | 63.577 | 94.516 | 10 | True | -1.3327 | -2.0328 |
| 1459 | hist | 6966 | 4508 | 42.21 | 64.714 | 10 | True | -0.6827 | -1.2028 |
| 1459 | cfg | 6966 | 6634 | 62.116 | 95.234 | 10 | True | -1.3732 | -2.1934 |

所有 seed 两种相似度都满足预设门槛（≥500 个有效查询且覆盖 ≥3 个 Cell），Y2 推理全部执行。

## QC9 主实验与辅助实验区分

X-real 为主实验；X-slot 为 Controlled feature-slot intervention, not necessarily a naturally realizable donor configuration；Y3 为事后诊断。各自单独成文件/成行。
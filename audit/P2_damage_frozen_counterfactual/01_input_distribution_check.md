# 01 输入分布检查（条件 B/C 的编码与训练分布；条件 D 的覆盖控制）

## 1. "无 donor"编码核查

依据原 data_access.py 的构造：count=0 时 ref[j]=0、ref[j+5]=0、ref[j+10]=1、ref[j+15]=1；count>0 时 ref[j+5]=count/9、ref[j+10]=中位陈旧度/60、ref[j+15]=0。逐条核对 D5\cache\seed_<s>\{train,validation,test}.npz 中 matched_basket / wrong_basket 参考与 D4 donor_provenance 的 count、median_staleness_months（按 cache 的 raw_query_rows 对齐 window_id）。self_only 参考在三个分区均为常量 [0]*10+[1]*10。

结果：5 seed × 3 分区 × 2 方法 × 5 通道 = 150 项检查，四项全部为 True：True。因此条件 B（全部无 donor）和条件 C（Damage 四个槽改为 0,0,1,1）使用的正是训练时的真实无 donor 编码。

## 2. 训练查询中无 donor 的比例（matched_basket）

cache_rows = 实际进入训练的查询（有监督标签的行，cache\train.npz 的 raw_query_rows）；all_provenance_queries = train_matched_basket.npz 的全部 32040 条查询。

| seed | scope | queries | all5_no_donor_frac | damage_no_donor_frac | damage_only_no_donor_frac | damage_count_mean |
|---|---|---|---|---|---|---|
| 613 | cache_rows | 13790 | 0.0319797 | 0.188542 | 0.156563 | 1.6293 |
| 613 | all_provenance_queries | 32040 | 0.0316479 | 0.18917 | 0.157522 | 1.62238 |
| 827 | cache_rows | 13538 | 0.0202393 | 0.19545 | 0.175211 | 1.49527 |
| 827 | all_provenance_queries | 32040 | 0.0269975 | 0.187141 | 0.160144 | 1.58155 |
| 1031 | cache_rows | 13522 | 0.00806094 | 0.109525 | 0.101464 | 1.5037 |
| 1031 | all_provenance_queries | 32040 | 0.00930087 | 0.143695 | 0.134395 | 1.47038 |
| 1217 | cache_rows | 13684 | 0.0470623 | 0.204545 | 0.157483 | 1.88753 |
| 1217 | all_provenance_queries | 32040 | 0.0446005 | 0.188764 | 0.144164 | 1.91326 |
| 1459 | cache_rows | 12919 | 0.0123849 | 0.173001 | 0.160616 | 1.29925 |
| 1459 | all_provenance_queries | 32040 | 0.00886392 | 0.197441 | 0.188577 | 1.2524 |

判定（按预先规则，用实际训练行 cache_rows）：

- seed 613：5 通道全部无 donor = 3.20%，Damage 无 donor = 18.85% → B 在训练分布内（≥1%），但仍属少数情形
- seed 827：5 通道全部无 donor = 2.02%，Damage 无 donor = 19.54% → B 在训练分布内（≥1%），但仍属少数情形
- seed 1031：5 通道全部无 donor = 0.81%，Damage 无 donor = 10.95% → **B 可能超出训练分布（<1%），该 seed 主要结论以 C 为准**
- seed 1217：5 通道全部无 donor = 4.71%，Damage 无 donor = 20.45% → B 在训练分布内（≥1%），但仍属少数情形
- seed 1459：5 通道全部无 donor = 1.24%，Damage 无 donor = 17.30% → B 在训练分布内（≥1%），但仍属少数情形

注意：即使 ≥1%，"全部无 donor"在训练中也只占 0.8%–4.7%，B 对 Matched 模型来说是少见输入；Damage 单通道无 donor（C 的情形）占 11%–20%，C 更接近训练分布。

测试集 matched_basket 中全部无 donor 的比例（参考）：613 3.95%，827 3.61%，1031 6.93%，1217 0.18%，1459 3.80%。

## 3. 条件 D 的覆盖对比（测试集，Damage 通道）

覆盖匹配子集定义：matched 与 wrong 的 Damage donor 数相同，且（两者均为 0 个 donor，或中位陈旧度相差 ≤ 6 个月）。逐查询标记保存在 supporting/s1_coverage_matched_subset_seed_<s>.npz。

| seed | queries | matched_damage_count_mean | wrong_damage_count_mean | matched_damage_no_donor_frac | wrong_damage_no_donor_frac | matched_damage_staleness_median | wrong_damage_staleness_median | same_count_frac | coverage_matched_queries | coverage_matched_frac | coverage_matched_both_zero |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 613 | 10680 | 1.5471 | 1.42828 | 0.195037 | 0.184551 | 3.5 | 3 | 0.177809 | 975 | 0.0912921 | 287 |
| 827 | 10680 | 1.37163 | 1.39345 | 0.233708 | 0.252996 | 5 | 5 | 0.308708 | 1732 | 0.162172 | 604 |
| 1031 | 10680 | 1.2206 | 1.3589 | 0.255056 | 0.237079 | 4 | 4 | 0.286891 | 2365 | 0.221442 | 1070 |
| 1217 | 10680 | 1.1926 | 1.42959 | 0.277809 | 0.208146 | 4 | 4.5 | 0.232022 | 1379 | 0.12912 | 635 |
| 1459 | 10680 | 1.33352 | 1.46189 | 0.225749 | 0.194569 | 4 | 3.5 | 0.335487 | 2296 | 0.214981 | 770 |

说明：matched 与 wrong 的 Damage donor 数相同的查询只占 18%–34%，加上陈旧度条件后覆盖匹配子集为 9%–22% 的查询，样本量较小；子集上的 A 与 D 比较见 02_decomposition_by_seed.csv 中 scope = *_coverage_matched 的行。
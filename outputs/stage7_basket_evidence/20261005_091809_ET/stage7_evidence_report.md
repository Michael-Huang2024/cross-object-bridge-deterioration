# Stage7：数据篮子构成展示与配对统计补充

## 1. 实际误差先于改善百分比

本轮只读取Stage4B冻结可见数据库/计划/掩码/参考来源及Stage5B固定ordinary-evaluation预测，复用Stage6核对口径。无训练、推理、调参或checkpoint重选。五正式seed613、827、1031、1217、1459用于误差统计；101仅为开发构成和示例，绝不并入五seed主结果。单位simulation units，年龄为新增模型月约定。

三方法每seed相同10个测试cell、60个B对象、10,680个窗口；每目标三步合并32,040个残差。真值为独立评价包的完整含噪test noisy目标，不是稀疏输入/监督标签，也不是latent。原真实零值保留。

以下先展示五seed实际RMSE/MAE均值及样本SD。不同目标的绝对误差不平均成总分。

| target | metric | control_mean_error | control_sample_SD | matched_mean_error | matched_sample_SD | wrong_mean_error | wrong_sample_SD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | 0.165800 | 0.027775 | 0.149241 | 0.013229 | 0.169534 | 0.027187 |
| Csurf | MAE | 0.122781 | 0.018914 | 0.111595 | 0.007741 | 0.126202 | 0.018323 |
| Crebar | RMSE | 0.104869 | 0.027116 | 0.090435 | 0.017945 | 0.100291 | 0.015986 |
| Crebar | MAE | 0.074371 | 0.022252 | 0.066168 | 0.015303 | 0.070191 | 0.013418 |
| Damage | RMSE | 0.048264 | 0.019148 | 0.049307 | 0.020480 | 0.050629 | 0.017296 |
| Damage | MAE | 0.028117 | 0.014098 | 0.029224 | 0.012418 | 0.029755 | 0.009726 |

逐seed实际control/matched误差和绝对差如下；paired_errors_by_seed.csv保存完整精度（三种方法的实际误差可由两个比较读取）。RMSE直接合并全部三步残差，不平均三个horizon RMSE。

| target | metric | seed | contrast | control_error | matched_error | absolute_error_reduction | improvement_percent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | 613 | matched_vs_self | 0.157984 | 0.147028 | 0.010956 | 6.935173 |
| Csurf | MAE | 613 | matched_vs_self | 0.119409 | 0.113849 | 0.005560 | 4.656256 |
| Csurf | RMSE | 613 | matched_vs_wrong | 0.164809 | 0.147028 | 0.017782 | 10.789170 |
| Csurf | MAE | 613 | matched_vs_wrong | 0.125399 | 0.113849 | 0.011551 | 9.211174 |
| Crebar | RMSE | 613 | matched_vs_self | 0.079517 | 0.069144 | 0.010372 | 13.044386 |
| Crebar | MAE | 613 | matched_vs_self | 0.057442 | 0.050657 | 0.006785 | 11.812565 |
| Crebar | RMSE | 613 | matched_vs_wrong | 0.080355 | 0.069144 | 0.011211 | 13.952012 |
| Crebar | MAE | 613 | matched_vs_wrong | 0.057791 | 0.050657 | 0.007134 | 12.344686 |
| Damage | RMSE | 613 | matched_vs_self | 0.041050 | 0.049112 | -0.008062 | -19.640777 |
| Damage | MAE | 613 | matched_vs_self | 0.015596 | 0.025577 | -0.009981 | -63.993969 |
| Damage | RMSE | 613 | matched_vs_wrong | 0.046649 | 0.049112 | -0.002463 | -5.280142 |
| Damage | MAE | 613 | matched_vs_wrong | 0.020401 | 0.025577 | -0.005176 | -25.368890 |
| Csurf | RMSE | 827 | matched_vs_self | 0.177039 | 0.152764 | 0.024275 | 13.711551 |
| Csurf | MAE | 827 | matched_vs_self | 0.126680 | 0.111451 | 0.015229 | 12.021903 |
| Csurf | RMSE | 827 | matched_vs_wrong | 0.160736 | 0.152764 | 0.007972 | 4.959659 |
| Csurf | MAE | 827 | matched_vs_wrong | 0.116503 | 0.111451 | 0.005052 | 4.336211 |
| Crebar | RMSE | 827 | matched_vs_self | 0.116172 | 0.100917 | 0.015255 | 13.131198 |
| Crebar | MAE | 827 | matched_vs_self | 0.083429 | 0.072738 | 0.010691 | 12.814561 |
| Crebar | RMSE | 827 | matched_vs_wrong | 0.106612 | 0.100917 | 0.005695 | 5.341902 |
| Crebar | MAE | 827 | matched_vs_wrong | 0.076978 | 0.072738 | 0.004241 | 5.509093 |
| Damage | RMSE | 827 | matched_vs_self | 0.025437 | 0.028718 | -0.003281 | -12.899438 |
| Damage | MAE | 827 | matched_vs_self | 0.012160 | 0.016617 | -0.004457 | -36.657290 |
| Damage | RMSE | 827 | matched_vs_wrong | 0.032793 | 0.028718 | 0.004075 | 12.426431 |
| Damage | MAE | 827 | matched_vs_wrong | 0.020566 | 0.016617 | 0.003948 | 19.198990 |
| Csurf | RMSE | 1031 | matched_vs_self | 0.194717 | 0.165114 | 0.029604 | 15.203329 |
| Csurf | MAE | 1031 | matched_vs_self | 0.140765 | 0.118737 | 0.022028 | 15.649000 |
| Csurf | RMSE | 1031 | matched_vs_wrong | 0.210648 | 0.165114 | 0.045534 | 21.616319 |
| Csurf | MAE | 1031 | matched_vs_wrong | 0.153083 | 0.118737 | 0.034346 | 22.436349 |
| Crebar | RMSE | 1031 | matched_vs_self | 0.077086 | 0.072828 | 0.004258 | 5.523852 |
| Crebar | MAE | 1031 | matched_vs_self | 0.047359 | 0.049820 | -0.002461 | -5.195473 |
| Crebar | RMSE | 1031 | matched_vs_wrong | 0.087606 | 0.072828 | 0.014778 | 16.868277 |
| Crebar | MAE | 1031 | matched_vs_wrong | 0.053899 | 0.049820 | 0.004079 | 7.568611 |
| Damage | RMSE | 1031 | matched_vs_self | 0.048494 | 0.044219 | 0.004276 | 8.816800 |
| Damage | MAE | 1031 | matched_vs_self | 0.033722 | 0.025385 | 0.008337 | 24.723590 |
| Damage | RMSE | 1031 | matched_vs_wrong | 0.051077 | 0.044219 | 0.006858 | 13.427116 |
| Damage | MAE | 1031 | matched_vs_wrong | 0.033127 | 0.025385 | 0.007743 | 23.372102 |
| Csurf | RMSE | 1217 | matched_vs_self | 0.121887 | 0.128750 | -0.006863 | -5.630695 |
| Csurf | MAE | 1217 | matched_vs_self | 0.092200 | 0.098579 | -0.006379 | -6.918913 |
| Csurf | RMSE | 1217 | matched_vs_wrong | 0.135916 | 0.128750 | 0.007166 | 5.272276 |
| Csurf | MAE | 1217 | matched_vs_wrong | 0.104021 | 0.098579 | 0.005442 | 5.232037 |
| Crebar | RMSE | 1217 | matched_vs_self | 0.109600 | 0.107006 | 0.002594 | 2.367038 |
| Crebar | MAE | 1217 | matched_vs_self | 0.080106 | 0.084555 | -0.004449 | -5.554011 |
| Crebar | RMSE | 1217 | matched_vs_wrong | 0.107194 | 0.107006 | 0.000188 | 0.175467 |
| Crebar | MAE | 1217 | matched_vs_wrong | 0.078400 | 0.084555 | -0.006155 | -7.850754 |
| Damage | RMSE | 1217 | matched_vs_self | 0.078154 | 0.083377 | -0.005223 | -6.682781 |
| Damage | MAE | 1217 | matched_vs_self | 0.046285 | 0.049947 | -0.003662 | -7.911918 |
| Damage | RMSE | 1217 | matched_vs_wrong | 0.079120 | 0.083377 | -0.004257 | -5.379938 |
| Damage | MAE | 1217 | matched_vs_wrong | 0.043665 | 0.049947 | -0.006282 | -14.386047 |
| Csurf | RMSE | 1459 | matched_vs_self | 0.177373 | 0.152548 | 0.024825 | 13.995856 |
| Csurf | MAE | 1459 | matched_vs_self | 0.134853 | 0.115359 | 0.019494 | 14.455965 |
| Csurf | RMSE | 1459 | matched_vs_wrong | 0.175559 | 0.152548 | 0.023011 | 13.107032 |
| Csurf | MAE | 1459 | matched_vs_wrong | 0.132005 | 0.115359 | 0.016646 | 12.610454 |
| Crebar | RMSE | 1459 | matched_vs_self | 0.141970 | 0.102279 | 0.039690 | 27.956946 |
| Crebar | MAE | 1459 | matched_vs_self | 0.103517 | 0.073071 | 0.030445 | 29.411001 |
| Crebar | RMSE | 1459 | matched_vs_wrong | 0.119689 | 0.102279 | 0.017410 | 14.546158 |
| Crebar | MAE | 1459 | matched_vs_wrong | 0.083887 | 0.073071 | 0.010815 | 12.892634 |
| Damage | RMSE | 1459 | matched_vs_self | 0.048186 | 0.041109 | 0.007077 | 14.686749 |
| Damage | MAE | 1459 | matched_vs_self | 0.032820 | 0.028593 | 0.004227 | 12.878865 |
| Damage | RMSE | 1459 | matched_vs_wrong | 0.043507 | 0.041109 | 0.002398 | 5.512096 |
| Damage | MAE | 1459 | matched_vs_wrong | 0.031015 | 0.028593 | 0.002423 | 7.811373 |

## 2. 配对改善、种子稳定性

绝对差=control_error−matched_error；相对改善=100×绝对差/control_error；正值表示matched更好。每seed先算，再报告五seed均值、样本SD(ddof=1)、中位数、min/max、正向seed数。分母0标NA，不加epsilon。

| target | metric | contrast | mean_absolute_error_reduction | absolute_sample_SD | mean_seed_relative_improvement | relative_sample_SD | relative_median | relative_min | relative_max | positive_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | matched_vs_self | 0.016559 | 0.014816 | 8.843043 | 8.715448 | 13.711551 | -5.630695 | 15.203329 | 4 |
| Csurf | MAE | matched_vs_self | 0.011187 | 0.011652 | 7.972842 | 9.355657 | 12.021903 | -6.918913 | 15.649000 | 4 |
| Csurf | RMSE | matched_vs_wrong | 0.020293 | 0.015612 | 11.148891 | 6.825906 | 10.789170 | 4.959659 | 21.616319 | 5 |
| Csurf | MAE | matched_vs_wrong | 0.014608 | 0.012025 | 10.765245 | 7.314087 | 9.211174 | 4.336211 | 22.436349 | 5 |
| Crebar | RMSE | matched_vs_self | 0.014434 | 0.014990 | 12.404684 | 9.885723 | 13.044386 | 2.367038 | 27.956946 | 5 |
| Crebar | MAE | matched_vs_self | 0.008202 | 0.013935 | 8.657729 | 14.592937 | 11.812565 | -5.554011 | 29.411001 | 3 |
| Crebar | RMSE | matched_vs_wrong | 0.009856 | 0.006963 | 10.176763 | 7.097927 | 13.952012 | 0.175467 | 16.868277 | 5 |
| Crebar | MAE | matched_vs_wrong | 0.004023 | 0.006314 | 6.092854 | 8.400376 | 7.568611 | -7.850754 | 12.892634 | 4 |
| Damage | RMSE | matched_vs_self | -0.001043 | 0.006442 | -3.143889 | 14.498548 | -6.682781 | -19.640777 | 14.686749 | 2 |
| Damage | MAE | matched_vs_self | -0.001107 | 0.007317 | -14.192144 | 36.302960 | -7.911918 | -63.993969 | 24.723590 | 2 |
| Damage | RMSE | matched_vs_wrong | 0.001322 | 0.004605 | 4.141113 | 9.167421 | 5.512096 | -5.379938 | 13.427116 | 3 |
| Damage | MAE | matched_vs_wrong | 0.000531 | 0.006047 | 2.125505 | 21.235724 | 7.811373 | -25.368890 | 23.372102 | 3 |

两种百分数不可混用：mean_seed_relative_improvement是逐seed改善率均值，relative_change_of_mean_errors是平均误差相对变化。它们使用不同加权口径，下面同时显示，正文沿用前者。

| target | metric | contrast | mean_seed_relative_improvement | relative_change_of_mean_errors |
| --- | --- | --- | --- | --- |
| Csurf | RMSE | matched_vs_self | 8.843043 | 9.987518 |
| Csurf | MAE | matched_vs_self | 7.972842 | 9.110951 |
| Csurf | RMSE | matched_vs_wrong | 11.148891 | 11.969815 |
| Csurf | MAE | matched_vs_wrong | 10.765245 | 11.574691 |
| Crebar | RMSE | matched_vs_self | 12.404684 | 13.763856 |
| Crebar | MAE | matched_vs_self | 8.657729 | 11.029111 |
| Crebar | RMSE | matched_vs_wrong | 10.176763 | 9.827814 |
| Crebar | MAE | matched_vs_wrong | 6.092854 | 5.731357 |
| Damage | RMSE | matched_vs_self | -3.143889 | -2.160570 |
| Damage | MAE | matched_vs_self | -14.192144 | -3.937944 |
| Damage | RMSE | matched_vs_wrong | 4.141113 | 2.611748 |
| Damage | MAE | matched_vs_wrong | 2.125505 | 1.785515 |

## 3. Leave-one-seed-out描述性敏感性

每次排除一个seed计算其余四seed平均绝对差与平均相对改善；不重新训练、不属于交叉验证、不据此剔除seed。完整五次值保存在leave_one_seed_out.csv。

| target | metric | contrast | loso_absolute_min | loso_absolute_max | loso_relative_min | loso_relative_max | loso_absolute_direction_stable | loso_relative_direction_stable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | matched_vs_self | 0.013298 | 0.022415 | 7.252971 | 12.461477 | True | True |
| Csurf | MAE | matched_vs_self | 0.008476 | 0.015578 | 6.053803 | 11.695781 | True | True |
| Csurf | RMSE | matched_vs_wrong | 0.013982 | 0.023575 | 8.532034 | 12.696199 | True | True |
| Csurf | MAE | matched_vs_wrong | 0.009673 | 0.016996 | 7.847469 | 12.372503 | True | True |
| Crebar | RMSE | matched_vs_self | 0.008120 | 0.017394 | 8.516618 | 14.914095 | True | True |
| Crebar | MAE | matched_vs_self | 0.002642 | 0.011365 | 3.469410 | 12.210663 | True | True |
| Crebar | RMSE | matched_vs_wrong | 0.007968 | 0.012274 | 8.503885 | 12.677087 | True | True |
| Crebar | MAE | matched_vs_wrong | 0.002325 | 0.006567 | 4.392909 | 9.578756 | True | True |
| Damage | RMSE | matched_vs_self | -0.003073 | 0.000712 | -7.601549 | 0.980333 | False | False |
| Damage | MAE | matched_vs_self | -0.003468 | 0.001111 | -23.921078 | -1.741688 | False | True |
| Damage | RMSE | matched_vs_wrong | -0.000062 | 0.002717 | 1.819612 | 6.521376 | False | True |
| Damage | MAE | matched_vs_wrong | -0.001272 | 0.002235 | -3.186144 | 8.999104 | False | False |

Csurf和Crebar的主比较RMSE在每一次leave-one-seed-out中均保持平均正向；Damage主比较的绝对差及相对改善范围跨0，总体方向会随排除的seed改变。Crebar MAE方向一致性弱于RMSE，必须分别陈述；完整MAE敏感性和matched/wrong方向见上述表，不能把RMSE稳定性推广到全部误差指标。

## 4. 共同数据库构成：500对象不是500监督对象

六套数据库各自500对象/50cell，独立身份(dataset_seed,original_object_id)，月度网格500×720=360,000对象月、1,800,000五通道标量槽。每对象固定一个240月记录范围。每seed300/100/100对象和30/10/10cell划分；4A+6B每cell，合计200A和300B。年龄/计划/子集不同者共同存在，不拆成同质数据库。

| seed | dataset_role | objects | cells | age_band_1_240_objects | age_band_241_480_objects | age_band_481_720_objects | interval_1_objects | interval_6_objects | interval_12_objects | measured_2_variables_objects | measured_3_variables_objects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | development | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |
| 613 | formal | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |
| 827 | formal | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |
| 1031 | formal | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |
| 1217 | formal | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |
| 1459 | formal | 500 | 50 | 168 | 166 | 166 | 168 | 166 | 166 | 250 | 250 |

dataset_composition.csv同时按全体/分区及A/B用途列出完整统计。variable_subset_counts.csv逐seed/分区/A-B角色列出实际具体变量组合（含所有实际两变量组合），不是仅标2/3个变量。

A只贡献参考候选，不贡献目标监督；B贡献训练/验证可见未来XYZ标签，也可为别的对象提供参考。matched池为同cell其他九对象，排除自身，不将参考对象/参考标量算成监督样本。不是全部500对象都提供监督。

| seed | partition | all_objects | A_reference_only_objects | B_supervision_candidate_objects | B_objects_with_any_visible_future_label | actual_supervised_windows | independent_test_queries | visible_label_slots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 613 | train | 300 | 120 | 180 | 175 | 13790 | 0 | 40793 |
| 613 | validation | 100 | 40 | 60 | 59 | 4646 | 0 | 13636 |
| 613 | test | 100 | 40 | 60 | 56 | 0 | 10680 | 12980 |
| 827 | train | 300 | 120 | 180 | 171 | 13538 | 0 | 39250 |
| 827 | validation | 100 | 40 | 60 | 60 | 4760 | 0 | 14142 |
| 827 | test | 100 | 40 | 60 | 56 | 0 | 10680 | 12216 |
| 1031 | train | 300 | 120 | 180 | 174 | 13522 | 0 | 42383 |
| 1031 | validation | 100 | 40 | 60 | 54 | 3924 | 0 | 11302 |
| 1031 | test | 100 | 40 | 60 | 59 | 0 | 10680 | 12974 |
| 1217 | train | 300 | 120 | 180 | 173 | 13684 | 0 | 42247 |
| 1217 | validation | 100 | 40 | 60 | 57 | 4641 | 0 | 15039 |
| 1217 | test | 100 | 40 | 60 | 57 | 0 | 10680 | 11606 |
| 1459 | train | 300 | 120 | 180 | 166 | 12919 | 0 | 38066 |
| 1459 | validation | 100 | 40 | 60 | 56 | 4409 | 0 | 11863 |
| 1459 | test | 100 | 40 | 60 | 56 | 0 | 10680 | 12479 |

测试所有固定B查询保留，包括无自身历史/目标从未测量/无参考查询。test中的visible_label_slots仅描述D00可见标签稀疏性，不用于完整离线评价筛选。训练/验证有效监督窗口与对象数列明；窗口重叠，不视作独立物理重复。

## 5. 实际缺失率、访问及原因

完整网格分母=对象数×720×变量数；记录范围分母=对象数×240×变量数。两种分母都包括未测变量和未安排观测月份。ALL_FIVE_CHANNELS分母含5通道。零不代表缺失，判断仅由冻结mask；每套存在并保留真实可见零值。

| seed | domain | denominator_scalar_slots | visible_values | missing_values | missing_fraction |
| --- | --- | --- | --- | --- | --- |
| 101 | full_1_720_grid | 1800000 | 85104 | 1714896 | 0.952720 |
| 101 | assigned_240_month_record_range | 600000 | 85104 | 514896 | 0.858160 |
| 613 | full_1_720_grid | 1800000 | 86342 | 1713658 | 0.952032 |
| 613 | assigned_240_month_record_range | 600000 | 86342 | 513658 | 0.856097 |
| 827 | full_1_720_grid | 1800000 | 84555 | 1715445 | 0.953025 |
| 827 | assigned_240_month_record_range | 600000 | 84555 | 515445 | 0.859075 |
| 1031 | full_1_720_grid | 1800000 | 84527 | 1715473 | 0.953041 |
| 1031 | assigned_240_month_record_range | 600000 | 84527 | 515473 | 0.859122 |
| 1217 | full_1_720_grid | 1800000 | 84568 | 1715432 | 0.953018 |
| 1217 | assigned_240_month_record_range | 600000 | 84568 | 515432 | 0.859053 |
| 1459 | full_1_720_grid | 1800000 | 82716 | 1717284 | 0.954047 |
| 1459 | assigned_240_month_record_range | 600000 | 82716 | 517284 | 0.862140 |

missingness_summary.csv另逐五变量、分区、A/B角色给出可见/缺失数和比例。

| seed | planned_visit_object_months | actual_visit_object_months | object_months_all_channels_missing | within_record_all_channels_missing | visible_true_zeros |
| --- | --- | --- | --- | --- | --- |
| 101 | 50280 | 33454 | 326546 | 86546 | 154 |
| 613 | 50280 | 34162 | 325838 | 85838 | 122 |
| 827 | 50280 | 33323 | 326677 | 86677 | 188 |
| 1031 | 50280 | 33986 | 326014 | 86014 | 144 |
| 1217 | 50280 | 33634 | 326366 | 86366 | 170 |
| 1459 | 50280 | 33237 | 326763 | 86763 | 160 |

实际访问次数采用可核查代理：至少一通道实际可见的对象月；与object_months_with_any_visible_channel数值相同。这不是独立外部访问日志，无法确认真实工程访问。另给出计划访问次数和日历月有任意对象可见数。完整网格与240月范围的全空月份分别报告。

missingness_reason_counts.csv独立统计年龄范围外、计划间隔、未测变量、单点删除、区段删除的原因掩码。这些可重叠，不能直接相加成为总缺失率。ordered_mask_reductions.csv固定顺序：年龄范围→观测计划→可测变量→单点删除→区段删除；逐步新增减少量互斥且合计等于总缺失，它不同于独立原因掩码计数。精确AND重构final_observed已检查。

完整源数据库用于来源追溯；训练接口仅加载masked可见值/缺失标记/批准配置/年龄/计划，隐藏完整noisy仅供独立测试评价，latent不作为测量输入。本轮没有加载完整源数据库。

## 6. 配对cell bootstrap及解释范围

已核查五正式seed训练/验证/测试matched donor元数据与实现：全部同cell、同分区、排除自身、来源实际可见且在origin之前60月窗口内，跨cell不存在本比较的参考连接。reference_connection_checks.csv保留15项分区检查及源码路径interfaces.py:40–57。wrong在固定同分区错误cell建立跨cell参考，本轮不套用此cell区间。

固定模型及五seed；每seed从其10测试cell有放回抽10cell，保留整cell全部对象/origin/三个horizon，重复cell按次数贡献SSE/count。两方法及三目标同样抽样，从SSE/count重算RMSE，逐seed计算效应再五seed等权平均。10,000次；显式PCG64，SeedSequence([2026100507,dataset_seed])；不同seed同名cell不作为对应物理重复。精确随机抽样及阶段状态均保存。

“固定五个已训练模型及seed条件下，基于测试cell重采样的近似95%区间。”采用2.5%/97.5%线性分位数，不将跨seed SD标成CI。

| target | effect | observed_effect | bootstrap_mean | bootstrap_median | lower_2_5 | upper_97_5 | contains_zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Csurf | absolute_error_reduction | 0.016559 | 0.016193 | 0.016185 | 0.010749 | 0.021525 | False |
| Crebar | absolute_error_reduction | 0.014434 | 0.014170 | 0.014100 | 0.009442 | 0.019086 | False |
| Damage | absolute_error_reduction | -0.001043 | -0.001049 | -0.000994 | -0.003362 | 0.001032 | True |
| Csurf | relative_improvement_percent | 8.843043 | 8.504721 | 8.548722 | 5.877051 | 10.839454 | False |
| Crebar | relative_improvement_percent | 12.404684 | 11.981271 | 11.984304 | 7.260043 | 16.865588 | False |
| Damage | relative_improvement_percent | -3.143889 | -3.951598 | -3.316609 | -12.746163 | 1.263134 | True |

各seed条件区间也在conditional_cell_bootstrap.csv。区间不包含重新训练/重新生成总体的全部不确定性；每seed仅10cell，精度有限；不是多重比较校正的同时区间，不等同于跨seed总体推断，不支持真实桥梁普遍有效性。本轮不检验p值、不加显著性星号、不根据是否跨0更换统计方法。

## 7. 图件

![Actual missingness](figs/figure1_actual_missingness.png)

示例在配置中预先固定规则：seed101、三个年龄段×三个间隔、每格优先具有两类有效删除的最低ID。示例ID与变量组合见mask_example_selection.csv，完全不读取预测效果选择。浅色是真实缺失，不插值。九示例并不代表全体；全体分布由统计表说明。

![Paired RMSE](figs/figure2_seed_paired_rmse.png)

![Absolute effects and conditional intervals](figs/figure3_absolute_effect_conditional_interval.png)

三图均PNG+矢量PDF；英文图注见figure_captions_en.md，绘图数据见figure_data及mask_example_data.npz。负值、零线和全部seed保留。

## 8. 解释、导师要求对应与Stage6补充

直接证据：D00每套500对象在共同月度轴上同时具有三类年龄范围、1/6/12月计划、单点/连续缺失及具体2/3变量子集；来源清单/实际mask/构成表可核查。年龄在已验证TFT接口和Stage5B中作为age_months/720输入；本轮不证明年龄本身的独立增益。相同查询与真值比较self/matched/wrong，保留原baseline和原32点与既有结果。

比Stage6更完整：首先给出实际误差，再并列绝对差及逐seed相对改善；区分平均改善与平均误差之比；完整数据库和缺失原因可见；leave-one-seed-out显示方向对种子的敏感性；固定模型下test-cell组成的条件bootstrap给出明确不确定性范围。

主要结论：Crebar pooled RMSE的matched收益有五seed同方向支持，且主比较的leave-one-seed-out方向稳定；MAE种子方向不如RMSE一致。Csurf平均收益保留负seed；Damage相对self平均退化且方向对seed组成敏感，条件区间跨0。不能写所有目标改善或普遍显著。

既有Damage长期饱和诊断与Stage6年龄分析是描述性线索，不证明退化由饱和导致。Stage6年龄/频率/变量可用性仅作为已有测试后探索性发现引用，不重新分组或搜索分界。matched/wrong实际可用参考量和陈旧度不同，不能将其差异全部当成物理匹配因果作用。

仍有限制：单一D00联合异质协议、五个再生成总体与训练重复、有限测试cell、重叠窗口、正式前缀重建而非完整历史数组逐值验证、新增月度约定未物理校准、Damage饱和、年度季节混叠；无真实桥梁验证。E01–E05/R00/persistence未实施，本轮无新增训练或场景，不将D00写成所有缺失模式。

未发现本轮新增计算所需一致性或matched cell连接的有效性问题；源文件前后SHA复核。完整项目并未重复审计，哈希清单覆盖本轮读取文件，不声称完整基线备份。

## 9. 文件与复现

README.md列出单一入口run_stage7.py与新目录复现规则。input_manifest.csv记录来源及SHA；output_manifest_sha256.csv和delivery_status.json记录交付状态。bootstrap_cell_draws.npz+cell_sufficient_statistics.csv可重算区间，bootstrap_mean_effect_draws.csv.gz保留五seed分布。轻量ZIP仅包含本轮报告、汇总表、图、掩码小示例、统计抽样与脚本；无模型、完整源数组、大型预测长表或备份。

# Stage6 D00正式结果整理与解释

## 结论与数值来源

Stage5B中的8.843%、12.405%、−3.144%均是三步合并 **RMSE** 的五seed平均相对改善，绝非MAE改善。冻结evaluation_protocol.json的improvement字段及evaluate.py的RMSE取值路径一致；原字段为paired_improvements.csv.improvement_percent、aggregate_summary.csv.mean_improvement_percent。Stage6另行报告MAE，未替换原口径。

正式seed613、827、1031、1217、1459；15份固定best checkpoint对应ordinary-evaluation预测。每seed60个测试B对象、10个测试cell、10680个窗口、每目标32040个三步残差。每对象178个预测起点。模型输入为60月五通道可见历史及mask/recency/never、配置、年龄与计划；matched/wrong另有origin已知五通道basket上下文。

真值是独立评价包中完整的含噪test noisy XYZ，预测已逆变换至simulation units。评价mask是所有有限真值位置，三方法相同且全True；它不是输入观测mask或训练可见标签mask。即使对象从未测某目标，该目标仍可离线评价。没有把缺失占位零当成真值，保留原有真实零值。

## 指标定义和核对

RMSE=sqrt(sum((prediction−truth)^2)/N)；MAE=sum(abs(prediction−truth))/N。H+1/2/3分别计算；三步合并使用全部窗口×3残差，不平均三个RMSE。Improvement=100×(control_error−matched_error)/control_error，RMSE和MAE独立计算。每seed先算改善，再跨seed均值、样本SD(ddof=1)、正向seed数。分母为零为未定义，不加epsilon；没有将不同目标的原始量纲误差平均为总分。

180项RMSE/MAE行（各行含两指标）以及原RMSE汇总核对通过；最大绝对指标差9.71e-17。预测NPZ中保存的truth与独立test noisy评价包真值逐值相同，三方法seed/cell/object/window/origin/horizon/target完全对齐。基准查询键无重复；不同origin预测同一未来月份是合法重叠记录，全部保留。CSV核对rtol=atol=1e-12，仅处理文本序列化精度。没有重新推理、训练或选checkpoint。

| seed | method | queries | objects | cells | residuals_per_target | keys_exact | evaluation_mask_all_true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 613 | self_only | 10680 | 60 | 10 | 32040 | True | True |
| 613 | matched_basket | 10680 | 60 | 10 | 32040 | True | True |
| 613 | wrong_basket | 10680 | 60 | 10 | 32040 | True | True |
| 827 | self_only | 10680 | 60 | 10 | 32040 | True | True |
| 827 | matched_basket | 10680 | 60 | 10 | 32040 | True | True |
| 827 | wrong_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1031 | self_only | 10680 | 60 | 10 | 32040 | True | True |
| 1031 | matched_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1031 | wrong_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1217 | self_only | 10680 | 60 | 10 | 32040 | True | True |
| 1217 | matched_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1217 | wrong_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1459 | self_only | 10680 | 60 | 10 | 32040 | True | True |
| 1459 | matched_basket | 10680 | 60 | 10 | 32040 | True | True |
| 1459 | wrong_basket | 10680 | 60 | 10 | 32040 | True | True |

## 总体结果：三步合并改善（RMSE、MAE分开）

| target | metric | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | matched_vs_self | 8.843043 | 8.715448 | 4 | 5 |
| Csurf | MAE | matched_vs_self | 7.972842 | 9.355657 | 4 | 5 |
| Csurf | RMSE | matched_vs_wrong | 11.148891 | 6.825906 | 5 | 5 |
| Csurf | MAE | matched_vs_wrong | 10.765245 | 7.314087 | 5 | 5 |
| Crebar | RMSE | matched_vs_self | 12.404684 | 9.885723 | 5 | 5 |
| Crebar | MAE | matched_vs_self | 8.657729 | 14.592937 | 3 | 5 |
| Crebar | RMSE | matched_vs_wrong | 10.176763 | 7.097927 | 5 | 5 |
| Crebar | MAE | matched_vs_wrong | 6.092854 | 8.400376 | 4 | 5 |
| Damage | RMSE | matched_vs_self | -3.143889 | 14.498548 | 2 | 5 |
| Damage | MAE | matched_vs_self | -14.192144 | 36.302960 | 2 | 5 |
| Damage | RMSE | matched_vs_wrong | 4.141113 | 9.167421 | 3 | 5 |
| Damage | MAE | matched_vs_wrong | 2.125505 | 21.235724 | 3 | 5 |

## 三方法原始单位误差：跨seed汇总

| target | metric | method | mean_error | sample_SD | effective_seeds |
| --- | --- | --- | --- | --- | --- |
| Csurf | RMSE | self_only | 0.165800 | 0.027775 | 5 |
| Csurf | MAE | self_only | 0.122781 | 0.018914 | 5 |
| Crebar | RMSE | self_only | 0.104869 | 0.027116 | 5 |
| Crebar | MAE | self_only | 0.074371 | 0.022252 | 5 |
| Damage | RMSE | self_only | 0.048264 | 0.019148 | 5 |
| Damage | MAE | self_only | 0.028117 | 0.014098 | 5 |
| Csurf | RMSE | matched_basket | 0.149241 | 0.013229 | 5 |
| Csurf | MAE | matched_basket | 0.111595 | 0.007741 | 5 |
| Crebar | RMSE | matched_basket | 0.090435 | 0.017945 | 5 |
| Crebar | MAE | matched_basket | 0.066168 | 0.015303 | 5 |
| Damage | RMSE | matched_basket | 0.049307 | 0.020480 | 5 |
| Damage | MAE | matched_basket | 0.029224 | 0.012418 | 5 |
| Csurf | RMSE | wrong_basket | 0.169534 | 0.027187 | 5 |
| Csurf | MAE | wrong_basket | 0.126202 | 0.018323 | 5 |
| Crebar | RMSE | wrong_basket | 0.100291 | 0.015986 | 5 |
| Crebar | MAE | wrong_basket | 0.070191 | 0.013418 | 5 |
| Damage | RMSE | wrong_basket | 0.050629 | 0.017296 | 5 |
| Damage | MAE | wrong_basket | 0.029755 | 0.009726 | 5 |

## 各seed、目标与预测步长完整主表

### Csurf / H+1

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.159068 | 0.144544 | 0.163677 | 9.131067 | 11.689748 |
| 827.000000 | 0.179297 | 0.152537 | 0.160414 | 14.924862 | 4.910234 |
| 1031.000000 | 0.194538 | 0.167285 | 0.206824 | 14.009242 | 19.117414 |
| 1217.000000 | 0.121669 | 0.126585 | 0.134455 | -4.040784 | 5.853437 |
| 1459.000000 | 0.181243 | 0.152544 | 0.177379 | 15.834917 | 14.001347 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.120249 | 0.111849 | 0.124642 | 6.985477 | 10.264272 |
| 827.000000 | 0.127675 | 0.110933 | 0.115885 | 13.112602 | 4.272994 |
| 1031.000000 | 0.141207 | 0.120428 | 0.150850 | 14.715518 | 20.167450 |
| 1217.000000 | 0.092053 | 0.096989 | 0.102889 | -5.362061 | 5.734258 |
| 1459.000000 | 0.137444 | 0.115265 | 0.133746 | 16.136569 | 13.817645 |

### Csurf / H+2

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.157890 | 0.147158 | 0.164220 | 6.796908 | 10.389779 |
| 827.000000 | 0.177707 | 0.152352 | 0.160528 | 14.267599 | 5.093066 |
| 1031.000000 | 0.194323 | 0.163969 | 0.209688 | 15.620119 | 21.803174 |
| 1217.000000 | 0.122521 | 0.128909 | 0.135497 | -5.213684 | 4.862408 |
| 1459.000000 | 0.176545 | 0.152556 | 0.175199 | 13.588399 | 12.924509 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.119225 | 0.113858 | 0.124952 | 4.501082 | 8.878351 |
| 827.000000 | 0.127021 | 0.111158 | 0.116412 | 12.488858 | 4.513448 |
| 1031.000000 | 0.140380 | 0.117929 | 0.152316 | 15.992827 | 22.575794 |
| 1217.000000 | 0.092508 | 0.098398 | 0.103513 | -6.366899 | 4.941158 |
| 1459.000000 | 0.134326 | 0.115265 | 0.131644 | 14.189847 | 12.441661 |

### Csurf / H+3

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.156988 | 0.149343 | 0.166517 | 4.870175 | 10.314026 |
| 827.000000 | 0.174072 | 0.153401 | 0.161265 | 11.875251 | 4.876514 |
| 1031.000000 | 0.195290 | 0.164066 | 0.215344 | 15.988552 | 23.811939 |
| 1217.000000 | 0.121469 | 0.130723 | 0.137774 | -7.618554 | 5.117891 |
| 1459.000000 | 0.174259 | 0.152546 | 0.174082 | 12.460612 | 12.371483 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.118752 | 0.115839 | 0.126603 | 2.453472 | 8.502870 |
| 827.000000 | 0.125345 | 0.112262 | 0.117211 | 10.437729 | 4.222686 |
| 1031.000000 | 0.140707 | 0.117853 | 0.156082 | 16.242772 | 24.493121 |
| 1217.000000 | 0.092038 | 0.100350 | 0.105662 | -9.030854 | 5.027960 |
| 1459.000000 | 0.132789 | 0.115545 | 0.130625 | 12.985637 | 11.544529 |

### Csurf / 三步合并

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.157984 | 0.147028 | 0.164809 | 6.935173 | 10.789170 |
| 827.000000 | 0.177039 | 0.152764 | 0.160736 | 13.711551 | 4.959659 |
| 1031.000000 | 0.194717 | 0.165114 | 0.210648 | 15.203329 | 21.616319 |
| 1217.000000 | 0.121887 | 0.128750 | 0.135916 | -5.630695 | 5.272276 |
| 1459.000000 | 0.177373 | 0.152548 | 0.175559 | 13.995856 | 13.107032 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.119409 | 0.113849 | 0.125399 | 4.656256 | 9.211174 |
| 827.000000 | 0.126680 | 0.111451 | 0.116503 | 12.021903 | 4.336211 |
| 1031.000000 | 0.140765 | 0.118737 | 0.153083 | 15.649000 | 22.436349 |
| 1217.000000 | 0.092200 | 0.098579 | 0.104021 | -6.918913 | 5.232037 |
| 1459.000000 | 0.134853 | 0.115359 | 0.132005 | 14.455965 | 12.610454 |

### Crebar / H+1

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.079258 | 0.068844 | 0.080205 | 13.139517 | 14.165021 |
| 827.000000 | 0.116364 | 0.100799 | 0.106591 | 13.375765 | 5.433284 |
| 1031.000000 | 0.077201 | 0.072390 | 0.088030 | 6.230865 | 17.766106 |
| 1217.000000 | 0.110219 | 0.106816 | 0.107383 | 3.087918 | 0.528297 |
| 1459.000000 | 0.140852 | 0.101456 | 0.119269 | 27.969820 | 14.935090 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.057127 | 0.050586 | 0.057771 | 11.449254 | 12.436279 |
| 827.000000 | 0.083592 | 0.072520 | 0.076933 | 13.245859 | 5.736435 |
| 1031.000000 | 0.047281 | 0.049345 | 0.053963 | -4.366171 | 8.557093 |
| 1217.000000 | 0.080852 | 0.084039 | 0.078332 | -3.941492 | -7.285376 |
| 1459.000000 | 0.102260 | 0.072146 | 0.083174 | 29.448398 | 13.258551 |

### Crebar / H+2

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.079612 | 0.069082 | 0.080324 | 13.227441 | 13.996295 |
| 827.000000 | 0.116543 | 0.101164 | 0.106616 | 13.195787 | 5.112995 |
| 1031.000000 | 0.076956 | 0.072935 | 0.087490 | 5.225212 | 16.636340 |
| 1217.000000 | 0.109682 | 0.107010 | 0.107119 | 2.436229 | 0.102141 |
| 1459.000000 | 0.141440 | 0.102693 | 0.119698 | 27.394460 | 14.206281 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.057442 | 0.050480 | 0.057602 | 12.119917 | 12.364069 |
| 827.000000 | 0.083710 | 0.072814 | 0.076875 | 13.016705 | 5.282524 |
| 1031.000000 | 0.047232 | 0.049945 | 0.053862 | -5.744192 | 7.272199 |
| 1217.000000 | 0.080174 | 0.084649 | 0.078333 | -5.581436 | -8.062803 |
| 1459.000000 | 0.102853 | 0.073467 | 0.083900 | 28.571201 | 12.435799 |

### Crebar / H+3

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.079679 | 0.069506 | 0.080537 | 12.768194 | 13.697359 |
| 827.000000 | 0.115606 | 0.100787 | 0.106630 | 12.818711 | 5.479855 |
| 1031.000000 | 0.077102 | 0.073157 | 0.087296 | 5.116538 | 16.196222 |
| 1217.000000 | 0.108894 | 0.107191 | 0.107078 | 1.564362 | -0.104945 |
| 1459.000000 | 0.143603 | 0.102684 | 0.120101 | 28.494366 | 14.501750 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.057758 | 0.050904 | 0.058000 | 11.866236 | 12.234204 |
| 827.000000 | 0.082984 | 0.072879 | 0.077128 | 12.176185 | 5.508150 |
| 1031.000000 | 0.047564 | 0.050168 | 0.053872 | -5.474945 | 6.874818 |
| 1217.000000 | 0.079292 | 0.084978 | 0.078536 | -7.170523 | -8.203165 |
| 1459.000000 | 0.105436 | 0.073601 | 0.084585 | 30.193952 | 12.985958 |

### Crebar / 三步合并

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.079517 | 0.069144 | 0.080355 | 13.044386 | 13.952012 |
| 827.000000 | 0.116172 | 0.100917 | 0.106612 | 13.131198 | 5.341902 |
| 1031.000000 | 0.077086 | 0.072828 | 0.087606 | 5.523852 | 16.868277 |
| 1217.000000 | 0.109600 | 0.107006 | 0.107194 | 2.367038 | 0.175467 |
| 1459.000000 | 0.141970 | 0.102279 | 0.119689 | 27.956946 | 14.546158 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.057442 | 0.050657 | 0.057791 | 11.812565 | 12.344686 |
| 827.000000 | 0.083429 | 0.072738 | 0.076978 | 12.814561 | 5.509093 |
| 1031.000000 | 0.047359 | 0.049820 | 0.053899 | -5.195473 | 7.568611 |
| 1217.000000 | 0.080106 | 0.084555 | 0.078400 | -5.554011 | -7.850754 |
| 1459.000000 | 0.103517 | 0.073071 | 0.083887 | 29.411001 | 12.892634 |

### Damage / H+1

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.042011 | 0.050558 | 0.048023 | -20.345062 | -5.277595 |
| 827.000000 | 0.026873 | 0.030453 | 0.033456 | -13.322516 | 8.975704 |
| 1031.000000 | 0.049284 | 0.044941 | 0.052100 | 8.812289 | 13.740662 |
| 1217.000000 | 0.078266 | 0.084815 | 0.080072 | -8.367926 | -5.923382 |
| 1459.000000 | 0.049653 | 0.042276 | 0.044419 | 14.858834 | 4.825205 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.016027 | 0.026329 | 0.020983 | -64.276079 | -25.477737 |
| 827.000000 | 0.012869 | 0.017812 | 0.020866 | -38.415689 | 14.636862 |
| 1031.000000 | 0.034117 | 0.025571 | 0.033494 | 25.050092 | 23.653896 |
| 1217.000000 | 0.046299 | 0.050779 | 0.043963 | -9.676492 | -15.503245 |
| 1459.000000 | 0.033971 | 0.029052 | 0.031646 | 14.479170 | 8.196518 |

### Damage / H+2

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.041071 | 0.048997 | 0.046495 | -19.296836 | -5.380166 |
| 827.000000 | 0.025287 | 0.028621 | 0.032836 | -13.186596 | 12.834856 |
| 1031.000000 | 0.048509 | 0.044198 | 0.051181 | 8.886956 | 13.643756 |
| 1217.000000 | 0.078371 | 0.083311 | 0.079126 | -6.303688 | -5.290121 |
| 1459.000000 | 0.048037 | 0.040943 | 0.043428 | 14.767937 | 5.721131 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.015557 | 0.025446 | 0.020291 | -63.566941 | -25.405070 |
| 827.000000 | 0.012014 | 0.016555 | 0.020579 | -37.796400 | 19.553079 |
| 1031.000000 | 0.033766 | 0.025356 | 0.033264 | 24.906589 | 23.773307 |
| 1217.000000 | 0.046362 | 0.049880 | 0.043639 | -7.587808 | -14.301599 |
| 1459.000000 | 0.032593 | 0.028401 | 0.030881 | 12.861261 | 8.028868 |

### Damage / H+3

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.040044 | 0.047742 | 0.045391 | -19.223894 | -5.177945 |
| 827.000000 | 0.024073 | 0.026974 | 0.032072 | -12.050788 | 15.896892 |
| 1031.000000 | 0.047677 | 0.043506 | 0.049927 | 8.749049 | 12.860787 |
| 1217.000000 | 0.077823 | 0.081979 | 0.078151 | -5.340254 | -4.898901 |
| 1459.000000 | 0.046826 | 0.040079 | 0.042657 | 14.408497 | 6.044689 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.015204 | 0.024955 | 0.019930 | -64.133527 | -25.217454 |
| 827.000000 | 0.011597 | 0.015485 | 0.020252 | -33.525938 | 23.539708 |
| 1031.000000 | 0.033283 | 0.025227 | 0.032624 | 24.203240 | 22.673724 |
| 1217.000000 | 0.046194 | 0.049182 | 0.043394 | -6.468636 | -13.339118 |
| 1459.000000 | 0.031895 | 0.028325 | 0.030520 | 11.192381 | 7.191952 |

### Damage / 三步合并

RMSE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.041050 | 0.049112 | 0.046649 | -19.640777 | -5.280142 |
| 827.000000 | 0.025437 | 0.028718 | 0.032793 | -12.899438 | 12.426431 |
| 1031.000000 | 0.048494 | 0.044219 | 0.051077 | 8.816800 | 13.427116 |
| 1217.000000 | 0.078154 | 0.083377 | 0.079120 | -6.682781 | -5.379938 |
| 1459.000000 | 0.048186 | 0.041109 | 0.043507 | 14.686749 | 5.512096 |

MAE，simulation units；百分数正值表示matched更好。

| seed | self_only | matched | wrong | matched_vs_self_percent | matched_vs_wrong_percent |
| --- | --- | --- | --- | --- | --- |
| 613.000000 | 0.015596 | 0.025577 | 0.020401 | -63.993969 | -25.368890 |
| 827.000000 | 0.012160 | 0.016617 | 0.020566 | -36.657290 | 19.198990 |
| 1031.000000 | 0.033722 | 0.025385 | 0.033127 | 24.723590 | 23.372102 |
| 1217.000000 | 0.046285 | 0.049947 | 0.043665 | -7.911918 | -14.386047 |
| 1459.000000 | 0.032820 | 0.028593 | 0.031015 | 12.878865 | 7.811373 |

## 探索性分组与支持数量

全部分组明确属于 **测试结果查看后的探索性分析**。一次只看一个维度，不跨因素细分，不搜索阈值。年龄按既定对象record_start/record_end分类；观测间隔按计划1/6/12月分类；变量数按固定测量2/3通道分类；target_in_measured_subset按目标是否在固定可测子集中分类。后者不代表目标每月都有实际观测。三方法各子组共用评价记录和全部真值。

| seed | dimension | group | cells | objects | windows | origin_age_min | origin_age_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 613 | assigned_age_band | 1-240 | 9 | 20 | 3560 | 60 | 237 |
| 613 | assigned_age_band | 241-480 | 9 | 20 | 3560 | 300 | 477 |
| 613 | assigned_age_band | 481-720 | 8 | 20 | 3560 | 540 | 717 |
| 613 | observation_interval | 1 | 9 | 20 | 3560 | 60 | 717 |
| 613 | observation_interval | 6 | 10 | 20 | 3560 | 60 | 717 |
| 613 | observation_interval | 12 | 9 | 20 | 3560 | 60 | 717 |
| 613 | measured_variable_count | 2 | 10 | 30 | 5340 | 60 | 717 |
| 613 | measured_variable_count | 3 | 10 | 30 | 5340 | 60 | 717 |
| 827 | assigned_age_band | 1-240 | 10 | 20 | 3560 | 60 | 237 |
| 827 | assigned_age_band | 241-480 | 10 | 20 | 3560 | 300 | 477 |
| 827 | assigned_age_band | 481-720 | 10 | 20 | 3560 | 540 | 717 |
| 827 | observation_interval | 1 | 9 | 20 | 3560 | 60 | 717 |
| 827 | observation_interval | 6 | 9 | 20 | 3560 | 60 | 717 |
| 827 | observation_interval | 12 | 9 | 20 | 3560 | 60 | 717 |
| 827 | measured_variable_count | 2 | 10 | 30 | 5340 | 60 | 717 |
| 827 | measured_variable_count | 3 | 10 | 30 | 5340 | 60 | 717 |
| 1031 | assigned_age_band | 1-240 | 10 | 20 | 3560 | 60 | 237 |
| 1031 | assigned_age_band | 241-480 | 10 | 20 | 3560 | 300 | 477 |
| 1031 | assigned_age_band | 481-720 | 10 | 20 | 3560 | 540 | 717 |
| 1031 | observation_interval | 1 | 9 | 20 | 3560 | 60 | 717 |
| 1031 | observation_interval | 6 | 9 | 20 | 3560 | 60 | 717 |
| 1031 | observation_interval | 12 | 9 | 20 | 3560 | 60 | 717 |
| 1031 | measured_variable_count | 2 | 10 | 30 | 5340 | 60 | 717 |
| 1031 | measured_variable_count | 3 | 10 | 30 | 5340 | 60 | 717 |
| 1217 | assigned_age_band | 1-240 | 9 | 20 | 3560 | 60 | 237 |
| 1217 | assigned_age_band | 241-480 | 9 | 20 | 3560 | 300 | 477 |
| 1217 | assigned_age_band | 481-720 | 8 | 20 | 3560 | 540 | 717 |
| 1217 | observation_interval | 1 | 10 | 20 | 3560 | 60 | 717 |
| 1217 | observation_interval | 6 | 9 | 20 | 3560 | 60 | 717 |
| 1217 | observation_interval | 12 | 10 | 20 | 3560 | 60 | 717 |
| 1217 | measured_variable_count | 2 | 10 | 30 | 5340 | 60 | 717 |
| 1217 | measured_variable_count | 3 | 10 | 30 | 5340 | 60 | 717 |
| 1459 | assigned_age_band | 1-240 | 10 | 20 | 3560 | 60 | 237 |
| 1459 | assigned_age_band | 241-480 | 10 | 20 | 3560 | 300 | 477 |
| 1459 | assigned_age_band | 481-720 | 9 | 20 | 3560 | 540 | 717 |
| 1459 | observation_interval | 1 | 9 | 20 | 3560 | 60 | 717 |
| 1459 | observation_interval | 6 | 8 | 20 | 3560 | 60 | 717 |
| 1459 | observation_interval | 12 | 9 | 20 | 3560 | 60 | 717 |
| 1459 | measured_variable_count | 2 | 9 | 30 | 5340 | 60 | 717 |
| 1459 | measured_variable_count | 3 | 10 | 30 | 5340 | 60 | 717 |

每组各seed/cell数、对象数、窗口数、有效残差及实际origin年龄上下限全部保留在subgroup_metrics.csv及subgroup_paired_improvements.csv（目标是否可测的支持随目标变化，不能用其他目标的数量代替）。有效seed不足时标NA，不补造数值。跨seed汇总对seed等权，不将重叠窗口当独立重复。

### assigned_age_band

| group | target | metric | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1-240 | Csurf | RMSE | matched_vs_self | 11.054191 | 9.020499 | 4 | 5 |
| 1-240 | Csurf | MAE | matched_vs_self | 9.354674 | 9.891810 | 4 | 5 |
| 1-240 | Csurf | RMSE | matched_vs_wrong | 14.496797 | 10.876775 | 4 | 5 |
| 1-240 | Csurf | MAE | matched_vs_wrong | 13.098435 | 12.914500 | 4 | 5 |
| 241-480 | Csurf | RMSE | matched_vs_self | 9.619085 | 11.187958 | 4 | 5 |
| 241-480 | Csurf | MAE | matched_vs_self | 8.009928 | 11.007846 | 4 | 5 |
| 241-480 | Csurf | RMSE | matched_vs_wrong | 12.606580 | 7.392148 | 5 | 5 |
| 241-480 | Csurf | MAE | matched_vs_wrong | 11.161163 | 7.904526 | 4 | 5 |
| 481-720 | Csurf | RMSE | matched_vs_self | 6.657474 | 8.393241 | 4 | 5 |
| 481-720 | Csurf | MAE | matched_vs_self | 6.812269 | 9.619487 | 3 | 5 |
| 481-720 | Csurf | RMSE | matched_vs_wrong | 7.065106 | 6.151202 | 5 | 5 |
| 481-720 | Csurf | MAE | matched_vs_wrong | 8.090009 | 7.941917 | 5 | 5 |
| 1-240 | Crebar | RMSE | matched_vs_self | 10.858624 | 9.882938 | 5 | 5 |
| 1-240 | Crebar | MAE | matched_vs_self | 7.782857 | 13.354074 | 3 | 5 |
| 1-240 | Crebar | RMSE | matched_vs_wrong | 7.399020 | 9.187350 | 5 | 5 |
| 1-240 | Crebar | MAE | matched_vs_wrong | 2.599899 | 10.081714 | 3 | 5 |
| 241-480 | Crebar | RMSE | matched_vs_self | 14.232305 | 10.516693 | 5 | 5 |
| 241-480 | Crebar | MAE | matched_vs_self | 13.837651 | 12.822511 | 4 | 5 |
| 241-480 | Crebar | RMSE | matched_vs_wrong | 13.150931 | 8.133011 | 5 | 5 |
| 241-480 | Crebar | MAE | matched_vs_wrong | 10.339517 | 9.225500 | 4 | 5 |
| 481-720 | Crebar | RMSE | matched_vs_self | 6.215814 | 20.499559 | 3 | 5 |
| 481-720 | Crebar | MAE | matched_vs_self | -0.890392 | 27.535151 | 3 | 5 |
| 481-720 | Crebar | RMSE | matched_vs_wrong | 3.253561 | 16.836131 | 3 | 5 |
| 481-720 | Crebar | MAE | matched_vs_wrong | -0.221083 | 20.169549 | 3 | 5 |
| 1-240 | Damage | RMSE | matched_vs_self | -3.485160 | 10.840107 | 1 | 5 |
| 1-240 | Damage | MAE | matched_vs_self | -6.419061 | 19.287003 | 2 | 5 |
| 1-240 | Damage | RMSE | matched_vs_wrong | 2.083131 | 5.441568 | 3 | 5 |
| 1-240 | Damage | MAE | matched_vs_wrong | 0.912517 | 10.530819 | 3 | 5 |
| 241-480 | Damage | RMSE | matched_vs_self | -33.497078 | 78.124526 | 2 | 5 |
| 241-480 | Damage | MAE | matched_vs_self | -38.782501 | 78.779887 | 2 | 5 |
| 241-480 | Damage | RMSE | matched_vs_wrong | -7.485959 | 40.923968 | 3 | 5 |
| 241-480 | Damage | MAE | matched_vs_wrong | -8.454082 | 43.063451 | 3 | 5 |
| 481-720 | Damage | RMSE | matched_vs_self | -29.528513 | 70.592800 | 2 | 5 |
| 481-720 | Damage | MAE | matched_vs_self | -34.617432 | 70.598585 | 2 | 5 |
| 481-720 | Damage | RMSE | matched_vs_wrong | 5.741979 | 37.621131 | 3 | 5 |
| 481-720 | Damage | MAE | matched_vs_wrong | 2.610002 | 38.129351 | 3 | 5 |

### observation_interval

| group | target | metric | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Csurf | RMSE | matched_vs_self | 9.344318 | 6.366628 | 5 | 5 |
| 1 | Csurf | MAE | matched_vs_self | 8.376720 | 6.937078 | 5 | 5 |
| 1 | Csurf | RMSE | matched_vs_wrong | 9.428731 | 4.976856 | 5 | 5 |
| 1 | Csurf | MAE | matched_vs_wrong | 8.603350 | 4.786751 | 5 | 5 |
| 6 | Csurf | RMSE | matched_vs_self | 7.841750 | 10.696396 | 4 | 5 |
| 6 | Csurf | MAE | matched_vs_self | 6.886471 | 12.135767 | 4 | 5 |
| 6 | Csurf | RMSE | matched_vs_wrong | 10.757553 | 10.963621 | 5 | 5 |
| 6 | Csurf | MAE | matched_vs_wrong | 10.264611 | 11.448766 | 5 | 5 |
| 12 | Csurf | RMSE | matched_vs_self | 8.581469 | 10.711451 | 4 | 5 |
| 12 | Csurf | MAE | matched_vs_self | 7.827217 | 12.151572 | 3 | 5 |
| 12 | Csurf | RMSE | matched_vs_wrong | 11.946704 | 6.725523 | 5 | 5 |
| 12 | Csurf | MAE | matched_vs_wrong | 11.760583 | 8.213331 | 5 | 5 |
| 1 | Crebar | RMSE | matched_vs_self | 4.955109 | 10.241757 | 3 | 5 |
| 1 | Crebar | MAE | matched_vs_self | -1.890270 | 13.868113 | 2 | 5 |
| 1 | Crebar | RMSE | matched_vs_wrong | 4.489764 | 6.609758 | 4 | 5 |
| 1 | Crebar | MAE | matched_vs_wrong | 0.743454 | 6.695633 | 2 | 5 |
| 6 | Crebar | RMSE | matched_vs_self | 9.041328 | 16.123140 | 3 | 5 |
| 6 | Crebar | MAE | matched_vs_self | 5.635860 | 19.774012 | 2 | 5 |
| 6 | Crebar | RMSE | matched_vs_wrong | 8.968267 | 11.809121 | 4 | 5 |
| 6 | Crebar | MAE | matched_vs_wrong | 4.345226 | 12.184593 | 4 | 5 |
| 12 | Crebar | RMSE | matched_vs_self | 18.165510 | 8.694245 | 5 | 5 |
| 12 | Crebar | MAE | matched_vs_self | 15.889867 | 13.772446 | 4 | 5 |
| 12 | Crebar | RMSE | matched_vs_wrong | 12.979687 | 9.674599 | 5 | 5 |
| 12 | Crebar | MAE | matched_vs_wrong | 9.705570 | 10.348891 | 4 | 5 |
| 1 | Damage | RMSE | matched_vs_self | -3.267255 | 19.634187 | 2 | 5 |
| 1 | Damage | MAE | matched_vs_self | -12.138313 | 16.690341 | 1 | 5 |
| 1 | Damage | RMSE | matched_vs_wrong | -4.796668 | 36.240186 | 4 | 5 |
| 1 | Damage | MAE | matched_vs_wrong | -10.901204 | 36.969903 | 3 | 5 |
| 6 | Damage | RMSE | matched_vs_self | -9.074849 | 26.650349 | 2 | 5 |
| 6 | Damage | MAE | matched_vs_self | -22.185082 | 59.109126 | 2 | 5 |
| 6 | Damage | RMSE | matched_vs_wrong | -5.207812 | 21.311937 | 3 | 5 |
| 6 | Damage | MAE | matched_vs_wrong | -1.221738 | 34.428296 | 3 | 5 |
| 12 | Damage | RMSE | matched_vs_self | -2.014630 | 19.412814 | 2 | 5 |
| 12 | Damage | MAE | matched_vs_self | -15.193740 | 43.443232 | 2 | 5 |
| 12 | Damage | RMSE | matched_vs_wrong | 7.317123 | 14.616056 | 3 | 5 |
| 12 | Damage | MAE | matched_vs_wrong | 5.268313 | 27.443398 | 3 | 5 |

### measured_variable_count

| group | target | metric | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | Csurf | RMSE | matched_vs_self | 9.943193 | 9.125978 | 4 | 5 |
| 2 | Csurf | MAE | matched_vs_self | 9.118250 | 9.429209 | 4 | 5 |
| 2 | Csurf | RMSE | matched_vs_wrong | 11.358599 | 7.677461 | 5 | 5 |
| 2 | Csurf | MAE | matched_vs_wrong | 10.982603 | 7.579984 | 5 | 5 |
| 3 | Csurf | RMSE | matched_vs_self | 7.609173 | 9.038993 | 4 | 5 |
| 3 | Csurf | MAE | matched_vs_self | 6.707785 | 10.375865 | 3 | 5 |
| 3 | Csurf | RMSE | matched_vs_wrong | 11.073278 | 6.268361 | 5 | 5 |
| 3 | Csurf | MAE | matched_vs_wrong | 10.658688 | 8.079122 | 5 | 5 |
| 2 | Crebar | RMSE | matched_vs_self | 14.405406 | 7.784638 | 5 | 5 |
| 2 | Crebar | MAE | matched_vs_self | 8.582757 | 12.846627 | 3 | 5 |
| 2 | Crebar | RMSE | matched_vs_wrong | 12.385887 | 8.616817 | 5 | 5 |
| 2 | Crebar | MAE | matched_vs_wrong | 7.152021 | 8.018381 | 4 | 5 |
| 3 | Crebar | RMSE | matched_vs_self | 9.865470 | 14.807093 | 4 | 5 |
| 3 | Crebar | MAE | matched_vs_self | 8.881819 | 17.275582 | 3 | 5 |
| 3 | Crebar | RMSE | matched_vs_wrong | 7.160871 | 7.035479 | 4 | 5 |
| 3 | Crebar | MAE | matched_vs_wrong | 4.849938 | 9.935504 | 4 | 5 |
| 2 | Damage | RMSE | matched_vs_self | -0.916778 | 13.945916 | 2 | 5 |
| 2 | Damage | MAE | matched_vs_self | -8.974837 | 29.540504 | 2 | 5 |
| 2 | Damage | RMSE | matched_vs_wrong | 2.057275 | 9.804729 | 2 | 5 |
| 2 | Damage | MAE | matched_vs_wrong | 1.339888 | 17.890052 | 3 | 5 |
| 3 | Damage | RMSE | matched_vs_self | -6.785399 | 15.559934 | 2 | 5 |
| 3 | Damage | MAE | matched_vs_self | -22.270115 | 47.855215 | 2 | 5 |
| 3 | Damage | RMSE | matched_vs_wrong | 4.132085 | 15.560039 | 2 | 5 |
| 3 | Damage | MAE | matched_vs_wrong | 1.727455 | 27.038972 | 3 | 5 |

### target_in_measured_subset

| group | target | metric | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yes | Csurf | RMSE | matched_vs_self | 0.563632 | 11.964147 | 2 | 5 |
| yes | Csurf | MAE | matched_vs_self | -0.820014 | 13.583949 | 2 | 5 |
| yes | Csurf | RMSE | matched_vs_wrong | 6.475507 | 7.161270 | 5 | 5 |
| yes | Csurf | MAE | matched_vs_wrong | 5.490252 | 9.543876 | 4 | 5 |
| no | Csurf | RMSE | matched_vs_self | 10.827752 | 7.985728 | 4 | 5 |
| no | Csurf | MAE | matched_vs_self | 11.451873 | 8.318558 | 4 | 5 |
| no | Csurf | RMSE | matched_vs_wrong | 12.342073 | 6.936195 | 5 | 5 |
| no | Csurf | MAE | matched_vs_wrong | 12.995280 | 6.430788 | 5 | 5 |
| yes | Crebar | RMSE | matched_vs_self | 3.311787 | 20.791898 | 1 | 5 |
| yes | Crebar | MAE | matched_vs_self | -5.794184 | 25.756887 | 1 | 5 |
| yes | Crebar | RMSE | matched_vs_wrong | 1.640098 | 13.503107 | 4 | 5 |
| yes | Crebar | MAE | matched_vs_wrong | -6.926681 | 15.189886 | 2 | 5 |
| no | Crebar | RMSE | matched_vs_self | 13.877996 | 7.262187 | 5 | 5 |
| no | Crebar | MAE | matched_vs_self | 12.768203 | 10.421722 | 4 | 5 |
| no | Crebar | RMSE | matched_vs_wrong | 12.155431 | 5.996137 | 5 | 5 |
| no | Crebar | MAE | matched_vs_wrong | 11.467997 | 5.180062 | 5 | 5 |
| yes | Damage | RMSE | matched_vs_self | -23.144071 | 48.256987 | 2 | 5 |
| yes | Damage | MAE | matched_vs_self | -28.797677 | 58.678949 | 2 | 5 |
| yes | Damage | RMSE | matched_vs_wrong | -3.806163 | 40.234841 | 2 | 5 |
| yes | Damage | MAE | matched_vs_wrong | -0.010779 | 35.505118 | 3 | 5 |
| no | Damage | RMSE | matched_vs_self | 0.390882 | 12.373567 | 2 | 5 |
| no | Damage | MAE | matched_vs_self | -6.394193 | 25.643776 | 2 | 5 |
| no | Damage | RMSE | matched_vs_wrong | 2.627313 | 8.777627 | 3 | 5 |
| no | Damage | MAE | matched_vs_wrong | 0.547186 | 15.341845 | 2 | 5 |

## Damage负结果与饱和：现象和解释分开

数据直接显示：总体Damage matched相对self RMSE平均−3.143889%，仅2/5正向；MAE及各seed绝对误差见主表。年龄分组的实际结果如下，完整保留高龄和退化组：

| group | contrast | mean_improvement | sample_SD | positive_seeds | effective_seeds |
| --- | --- | --- | --- | --- | --- |
| 1-240 | matched_vs_self | -3.485160 | 10.840107 | 1 | 5 |
| 1-240 | matched_vs_wrong | 2.083131 | 5.441568 | 3 | 5 |
| 241-480 | matched_vs_self | -33.497078 | 78.124526 | 2 | 5 |
| 241-480 | matched_vs_wrong | -7.485959 | 40.923968 | 3 | 5 |
| 481-720 | matched_vs_self | -29.528513 | 70.592800 | 2 | 5 |
| 481-720 | matched_vs_wrong | 5.741979 | 37.621131 | 3 | 5 |

既有Stage3诊断直接显示：五正式总体各500对象在720月前均达到latent Damage≥0.99；首次达到年龄最大值分别为613:396、827:423、1031:456、1217:553、1459:488模型月。诊断阈值是数值饱和标准，非工程失效标准。它覆盖完整500对象，不能直接当成当前测试B子组的饱和比例；详见existing_damage_saturation_summary.csv及三个分段边界比例。

与现象一致但未验证的解释：高龄latent Damage接近饱和时，增量动力信号可能变弱，而noisy评价仍包含观测噪声。这样的变化可能限制参考信息收益，但本轮没有控制饱和、噪声或其他因素的独立实验，不能断言Damage变差由饱和导致，也不能用分组相关性证明因果。对象年龄组同时具有不同状态组成及其他缺失因素。

## matched / wrong解释边界

同分区错cell参考是既定对照；其潜在donor池同为9对象，但实际可用通道数量、空参考比例及陈旧程度不同。donor_availability_summary.csv按seed、方法及五通道列出实际数量与可用时陈旧度。下表是逐seed/通道均值的描述性摘要，不是严格信息量匹配：

| method | mean_visible_donor_count | zero_reference_fraction | mean_staleness_when_available |
| --- | --- | --- | --- |
| matched_basket | 1.401708 | 0.230914 | 7.978730 |
| wrong_basket | 1.396888 | 0.225131 | 8.230706 |

matched与wrong误差差异不能全部归因于物理匹配的因果效应。本轮没有使用attention或变量重要性作因果论证。

## 三张图

![figure1_overall_improvement](figs/figure1_overall_improvement.png)

![figure2_horizon_rmse](figs/figure2_horizon_rmse.png)

![figure3_assigned_age_improvement](figs/figure3_assigned_age_improvement.png)

英文图注见figure_captions_en.md；PNG与矢量PDF同时交付。Fig2误差线是五seed样本SD，不是置信区间；Fig1/3显示全部seed点及均值，不挑最好seed。绘图数据在figure_data/。

## 导师要求逐条对应

1. 保留原500对象及原实验：D00每seed保留500对象，Stage6只读冻结数据与预测，原32点与原baseline作为历史保留；只用原B对象监督和评价，其余A/B可见记录作为donor。

2. 共同异质数据库：D00同时包含不同年龄、1/6/12月观测计划、单点与连续区段缺失、2/3变量子集；现有对象计划、mask和15次正式结果构成直接证据。

3. 年龄作为输入：Stage5A图连接检查及Stage5B特征映射保留encoder/decoder age_months/720。本轮结果没有独立证明年龄本身带来增益。

4. 检验data-basket预测价值：相同查询、真值、自身输入和损失口径下比较self/matched/wrong；主要支持Crebar的描述性收益，Csurf及Damage分别完整报告。

5. E01–E05和R00：仅保留Stage4A冻结设计，本轮未构建、训练或评价。D00是一个固定联合异质场景，不能写成覆盖所有缺失模式；未实施的PERSISTENCE_UNTRAINED设计臂没有作为已完成对照。

## 论文可用结论与限制

可以写：在固定D00合成联合异质协议及这五个总体下，matched对Crebar三步合并RMSE相对self/wrong均5/5改善；Csurf相对self有4/5改善；Damage相对self平均退化，收益依赖目标。H+3的Crebar matched相对wrong并非5/5改善，不能把合并一致性泛化到每步和每组。

不能写：所有3D变量改善、统计显著、物理匹配因果作用、年龄输入单独有效、真实桥梁验证、对所有缺失机制普遍鲁棒。五seed间SD描述总体/划分/训练变化；没有p值或CI。模型月未物理校准、重建数据来源、Damage饱和及年度采样季节混叠均保留。扩展basket含同cell其他对象可见五变量，与原四A AB参考和原窗口不同；本轮百分数不能和原始实验作同条件直接比较。

## 差异、缺失与复现

没有发现影响现有结果有效性的指标差异或缺失预测；原报告保持不变。本轮无必要新增训练。analysis_status.json、metric_reconciliation.csv、aggregate_reconciliation.csv、input_manifest.csv与protected_inputs_final.csv提供机器可读核查。复现入口run_stage6.py，输出必须为新目录，详见README.md。

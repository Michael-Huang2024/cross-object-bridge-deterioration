# 06 五个 seed × 三个指标统一汇总（Task Z）

全部为绝对 RMSE（simulation units），同一表内为同一查询集合的配对比较。ΔMSE = MSE(counterfactual) − MSE(A)，正值 = 原始 Matched（同 Cell）更好。

## Complete

### 表 Z1：全部测试查询（S、B、A、D）

| target | seed | positions | RMSE_S | RMSE_B | RMSE_A | RMSE_D | dMSE_D_minus_A |
|---|---|---|---|---|---|---|---|
| Csurf | 613 | 32040 | 0.15798 | 0.16392 | 0.14703 | 0.16516 | 0.0056594 |
| Csurf | 827 | 32040 | 0.17704 | 0.17415 | 0.15276 | 0.17108 | 0.0059321 |
| Csurf | 1031 | 32040 | 0.19472 | 0.17807 | 0.16511 | 0.16807 | 0.00098641 |
| Csurf | 1217 | 32040 | 0.12189 | 0.12883 | 0.12875 | 0.13096 | 0.00057275 |
| Csurf | 1459 | 32040 | 0.17737 | 0.18483 | 0.15255 | 0.1587 | 0.0019143 |
| Crebar | 613 | 32040 | 0.079517 | 0.075482 | 0.069144 | 0.074037 | 0.00070059 |
| Crebar | 827 | 32040 | 0.11617 | 0.13241 | 0.10092 | 0.11879 | 0.0039279 |
| Crebar | 1031 | 32040 | 0.077086 | 0.076963 | 0.072828 | 0.080741 | 0.0012151 |
| Crebar | 1217 | 32040 | 0.1096 | 0.10995 | 0.10701 | 0.12712 | 0.0047088 |
| Crebar | 1459 | 32040 | 0.14197 | 0.11012 | 0.10228 | 0.10767 | 0.0011313 |
| Damage | 613 | 32040 | 0.04105 | 0.058839 | 0.049112 | 0.047891 | -0.00011849 |
| Damage | 827 | 32040 | 0.025437 | 0.029131 | 0.028718 | 0.028484 | -1.3373e-05 |
| Damage | 1031 | 32040 | 0.048494 | 0.04735 | 0.044219 | 0.044676 | 4.0669e-05 |
| Damage | 1217 | 32040 | 0.078154 | 0.085631 | 0.083377 | 0.083058 | -5.305e-05 |
| Damage | 1459 | 32040 | 0.048186 | 0.047118 | 0.041109 | 0.045258 | 0.00035832 |

### 表 Z2：共同查询集合 Z_common（X-real 匹配 ∩ X-slot 完整 ∩ Y2-hist 有效）上的全部条件

| target | seed | queries_pct | RMSE_S | RMSE_A | RMSE_D | RMSE_Xreal | RMSE_Xslot | RMSE_Y2hist_high | RMSE_Y2hist_low | RMSE_Y2cfg_high | RMSE_Y2cfg_low |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Csurf | 613 | 40.272 | 0.15307 | 0.14972 | 0.16333 | 0.16251 | 0.16565 | 0.16079 | 0.16648 | 0.16465 | 0.16315 |
| Csurf | 827 | 37.088 | 0.17664 | 0.15196 | 0.16085 | 0.15759 | 0.156 | 0.15754 | 0.15828 | 0.15722 | 0.15824 |
| Csurf | 1031 | 39.607 | 0.17967 | 0.15448 | 0.15821 | 0.16802 | 0.1605 | 0.1692 | 0.17186 | 0.16671 | 0.16796 |
| Csurf | 1217 | 42.481 | 0.10785 | 0.11439 | 0.11725 | 0.11592 | 0.1162 | 0.1155 | 0.11673 | 0.11627 | 0.11619 |
| Csurf | 1459 | 42.21 | 0.18343 | 0.15763 | 0.1577 | 0.17945 | 0.16268 | 0.17684 | 0.18574 | 0.18055 | 0.18133 |
| Crebar | 613 | 40.272 | 0.071992 | 0.064932 | 0.069429 | 0.072181 | 0.071772 | 0.07041 | 0.075087 | 0.073088 | 0.072027 |
| Crebar | 827 | 37.088 | 0.1001 | 0.091298 | 0.09485 | 0.10422 | 0.10346 | 0.098982 | 0.11059 | 0.10238 | 0.10636 |
| Crebar | 1031 | 39.607 | 0.077286 | 0.074315 | 0.083288 | 0.085869 | 0.081918 | 0.085962 | 0.086827 | 0.085324 | 0.085784 |
| Crebar | 1217 | 42.481 | 0.095948 | 0.096588 | 0.11551 | 0.11177 | 0.11281 | 0.10931 | 0.11575 | 0.11315 | 0.1116 |
| Crebar | 1459 | 42.21 | 0.12453 | 0.084913 | 0.088606 | 0.094265 | 0.090682 | 0.092305 | 0.097021 | 0.09363 | 0.094392 |
| Damage | 613 | 40.272 | 0.031894 | 0.039124 | 0.03885 | 0.03965 | 0.040042 | 0.040095 | 0.039462 | 0.039958 | 0.039536 |
| Damage | 827 | 37.088 | 0.023098 | 0.027627 | 0.02641 | 0.027034 | 0.026587 | 0.027235 | 0.026757 | 0.026822 | 0.027355 |
| Damage | 1031 | 39.607 | 0.051048 | 0.045614 | 0.044495 | 0.044924 | 0.044897 | 0.045078 | 0.044663 | 0.045026 | 0.044878 |
| Damage | 1217 | 42.481 | 0.091545 | 0.099495 | 0.098903 | 0.097934 | 0.10074 | 0.098919 | 0.097657 | 0.098171 | 0.098167 |
| Damage | 1459 | 42.21 | 0.042706 | 0.036269 | 0.038947 | 0.038538 | 0.038221 | 0.038098 | 0.039115 | 0.038331 | 0.038551 |

### 表 Z3：各对照的总体结果（五 seed ΔMSE 平均、Cell bootstrap 95% 区间、正向 seed 数、预注册等级）

| comparison | query_set | target | dMSE | boot_lo | boot_hi | positive_seeds | R_ratio | retention_class | evidence_class |
|---|---|---|---|---|---|---|---|---|---|
| D_vs_A | ALL | Csurf | 0.003013 | 0.0010442 | 0.005194 | 5 |  |  | Strong directional support |
| D_vs_A | ALL | Crebar | 0.0023368 | 0.00081702 | 0.0042474 | 5 |  |  | Strong directional support |
| D_vs_A | ALL | Damage | 4.2816e-05 | -0.00019561 | 0.00029374 | 2 |  |  | No consistent advantage |
| D_vs_A | XM | Csurf | 0.0028617 | 0.00073228 | 0.0050931 | 5 |  |  | Strong directional support |
| D_vs_A | XM | Crebar | 0.0022502 | 0.00070467 | 0.0042118 | 5 |  |  | Strong directional support |
| D_vs_A | XM | Damage | -2.8791e-05 | -0.00032493 | 0.00031904 | 1 |  |  | No consistent advantage |
| Xreal_vs_A | XM | Csurf | 0.0047625 | 0.0030338 | 0.00678 | 5 | 1.6642 | Retained | Strong directional support |
| Xreal_vs_A | XM | Crebar | 0.0026674 | 0.0017276 | 0.0037814 | 5 | 1.1854 | Retained | Strong directional support |
| Xreal_vs_A | XM | Damage | 1.3727e-05 | -0.00019446 | 0.00025678 | 2 |  | no original advantage on this subset | No consistent advantage |
| Xreal_vs_A | XE | Csurf | 0.0045017 | 0.0024471 | 0.0067412 | 5 | 2.4538 | Retained | Strong directional support |
| Xreal_vs_A | XE | Crebar | 0.0021134 | 0.0014086 | 0.0030046 | 5 | 1.2834 | Retained | Strong directional support |
| Xreal_vs_A | XE | Damage | -5.5018e-05 | -0.00020374 | 6.1125e-05 | 3 |  | no original advantage on this subset | No consistent advantage |
| Xslot_vs_A | XS | Csurf | 0.0031061 | 0.0012776 | 0.0052395 | 5 | 1.04 | Retained | Strong directional support |
| Xslot_vs_A | XS | Crebar | 0.0026704 | 0.0011705 | 0.004492 | 5 | 1.0277 | Retained | Strong directional support |
| Xslot_vs_A | XS | Damage | 0.0001429 | -7.0907e-05 | 0.00038506 | 4 | 6.0986 | Retained | Mixed evidence |
| Y2hist_low_vs_high | Y2hist | Csurf | 0.001303 | 0.00069761 | 0.0020348 | 5 |  |  | Strong directional support |
| Y2hist_low_vs_high | Y2hist | Crebar | 0.0011209 | 0.0006868 | 0.0016393 | 5 |  |  | Strong directional support |
| Y2hist_low_vs_high | Y2hist | Damage | -5.6607e-05 | -0.00022785 | 9.1203e-05 | 1 |  |  | No consistent advantage |
| Y2cfg_low_vs_high | Y2cfg | Csurf | -0.00011432 | -0.00070836 | 0.00042642 | 1 |  |  | No consistent advantage |
| Y2cfg_low_vs_high | Y2cfg | Crebar | -0.00010288 | -0.00040776 | 0.000181 | 1 |  |  | No consistent advantage |
| Y2cfg_low_vs_high | Y2cfg | Damage | -1.0159e-05 | -4.2295e-05 | 2.2972e-05 | 1 |  |  | No consistent advantage |

## Visible

### 表 Z1：全部测试查询（S、B、A、D）

| target | seed | positions | RMSE_S | RMSE_B | RMSE_A | RMSE_D | dMSE_D_minus_A |
|---|---|---|---|---|---|---|---|
| Csurf | 613 | 4081 | 0.043127 | 0.052146 | 0.044501 | 0.055167 | 0.001063 |
| Csurf | 827 | 3682 | 0.051688 | 0.067303 | 0.062406 | 0.065181 | 0.00035414 |
| Csurf | 1031 | 4721 | 0.042774 | 0.046037 | 0.039781 | 0.040809 | 8.281e-05 |
| Csurf | 1217 | 4673 | 0.040542 | 0.042214 | 0.043015 | 0.048656 | 0.00051708 |
| Csurf | 1459 | 3338 | 0.052454 | 0.052386 | 0.046751 | 0.053898 | 0.00071934 |
| Crebar | 613 | 4888 | 0.031837 | 0.037936 | 0.033588 | 0.040696 | 0.00052803 |
| Crebar | 827 | 4222 | 0.032511 | 0.051074 | 0.036669 | 0.077094 | 0.004599 |
| Crebar | 1031 | 4443 | 0.032017 | 0.042665 | 0.036878 | 0.040136 | 0.00025091 |
| Crebar | 1217 | 3727 | 0.030452 | 0.033998 | 0.029816 | 0.062509 | 0.0030184 |
| Crebar | 1459 | 5070 | 0.02946 | 0.03302 | 0.031292 | 0.03631 | 0.00033924 |
| Damage | 613 | 4011 | 0.010887 | 0.019851 | 0.01689 | 0.012852 | -0.00012009 |
| Damage | 827 | 4312 | 0.0072601 | 0.0094284 | 0.0083358 | 0.0080745 | -4.288e-06 |
| Damage | 1031 | 3810 | 0.017632 | 0.022408 | 0.017468 | 0.021145 | 0.00014196 |
| Damage | 1217 | 3206 | 0.014571 | 0.017286 | 0.01313 | 0.027335 | 0.00057482 |
| Damage | 1459 | 4071 | 0.015576 | 0.032725 | 0.02423 | 0.026875 | 0.00013522 |

### 表 Z2：共同查询集合 Z_common（X-real 匹配 ∩ X-slot 完整 ∩ Y2-hist 有效）上的全部条件

| target | seed | queries_pct | RMSE_S | RMSE_A | RMSE_D | RMSE_Xreal | RMSE_Xslot | RMSE_Y2hist_high | RMSE_Y2hist_low | RMSE_Y2cfg_high | RMSE_Y2cfg_low |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Csurf | 613 | 40.272 | 0.036717 | 0.040349 | 0.044859 | 0.042943 | 0.043854 | 0.043009 | 0.044238 | 0.043695 | 0.043034 |
| Csurf | 827 | 37.088 | 0.047524 | 0.053174 | 0.052782 | 0.053878 | 0.051935 | 0.05361 | 0.054979 | 0.053438 | 0.054941 |
| Csurf | 1031 | 39.607 | 0.033688 | 0.033824 | 0.033604 | 0.039381 | 0.039346 | 0.038076 | 0.040549 | 0.039428 | 0.039109 |
| Csurf | 1217 | 42.481 | 0.037883 | 0.039734 | 0.04584 | 0.042862 | 0.042263 | 0.041543 | 0.045259 | 0.042458 | 0.043493 |
| Csurf | 1459 | 42.21 | 0.051938 | 0.0463 | 0.049967 | 0.054203 | 0.047591 | 0.050295 | 0.054433 | 0.053067 | 0.054775 |
| Crebar | 613 | 40.272 | 0.027553 | 0.028418 | 0.034173 | 0.033721 | 0.034537 | 0.033361 | 0.033685 | 0.033141 | 0.034672 |
| Crebar | 827 | 37.088 | 0.025575 | 0.033989 | 0.062977 | 0.058475 | 0.065361 | 0.051323 | 0.061459 | 0.056325 | 0.059153 |
| Crebar | 1031 | 39.607 | 0.029708 | 0.037863 | 0.040647 | 0.03926 | 0.039053 | 0.03947 | 0.03866 | 0.039778 | 0.038043 |
| Crebar | 1217 | 42.481 | 0.022248 | 0.025053 | 0.05847 | 0.0402 | 0.046496 | 0.036136 | 0.046765 | 0.041641 | 0.040213 |
| Crebar | 1459 | 42.21 | 0.024767 | 0.031259 | 0.031751 | 0.04593 | 0.033182 | 0.040267 | 0.05223 | 0.04546 | 0.041798 |
| Damage | 613 | 40.272 | 0.0073779 | 0.0061515 | 0.009839 | 0.008158 | 0.0090539 | 0.0080799 | 0.0086853 | 0.0080786 | 0.0086813 |
| Damage | 827 | 37.088 | 0.0070004 | 0.0082878 | 0.0076534 | 0.0095693 | 0.0098981 | 0.009253 | 0.0096247 | 0.0096093 | 0.0095309 |
| Damage | 1031 | 39.607 | 0.021086 | 0.015683 | 0.016235 | 0.019134 | 0.014382 | 0.0182 | 0.018989 | 0.018214 | 0.018075 |
| Damage | 1217 | 42.481 | 0.016957 | 0.015815 | 0.032374 | 0.029511 | 0.030123 | 0.02608 | 0.0325 | 0.029128 | 0.028716 |
| Damage | 1459 | 42.21 | 0.0095052 | 0.016422 | 0.020163 | 0.020388 | 0.020511 | 0.02014 | 0.020737 | 0.019984 | 0.020435 |

### 表 Z3：各对照的总体结果（五 seed ΔMSE 平均、Cell bootstrap 95% 区间、正向 seed 数、预注册等级）

| comparison | query_set | target | dMSE | boot_lo | boot_hi | positive_seeds | R_ratio | retention_class | evidence_class |
|---|---|---|---|---|---|---|---|---|---|
| D_vs_A | ALL | Csurf | 0.00054728 | 0.00020769 | 0.0011347 | 5 |  |  | Strong directional support |
| D_vs_A | ALL | Crebar | 0.0017471 | 0.00055245 | 0.0030806 | 5 |  |  | Strong directional support |
| D_vs_A | ALL | Damage | 0.00014552 | -3.5937e-05 | 0.00033605 | 3 |  |  | Mixed evidence |
| D_vs_A | XM | Csurf | 0.00072579 | 0.00024232 | 0.0014772 | 5 |  |  | Strong directional support |
| D_vs_A | XM | Crebar | 0.0016579 | 0.00054453 | 0.0030691 | 5 |  |  | Strong directional support |
| D_vs_A | XM | Damage | 0.00015348 | -0.00010311 | 0.00040887 | 2 |  |  | No consistent advantage |
| Xreal_vs_A | XM | Csurf | 0.0006088 | 0.00029104 | 0.0010909 | 5 | 0.83881 | Retained | Strong directional support |
| Xreal_vs_A | XM | Crebar | 0.0012812 | 0.00063296 | 0.0021401 | 5 | 0.7728 | Retained | Strong directional support |
| Xreal_vs_A | XM | Damage | 0.00014699 | 2.9253e-05 | 0.00035561 | 5 | 0.95775 | Retained | Strong directional support |
| Xreal_vs_A | XE | Csurf | 0.00068198 | 0.00022965 | 0.0014866 | 4 | 0.80501 | Retained | Strong directional support |
| Xreal_vs_A | XE | Crebar | 0.0012123 | 0.00051137 | 0.0022483 | 5 | 0.72617 | Retained | Strong directional support |
| Xreal_vs_A | XE | Damage | 0.00015418 | 5.6402e-05 | 0.00038677 | 5 | 3.0714 | Retained | Strong directional support |
| Xslot_vs_A | XS | Csurf | 0.00047035 | 0.00023881 | 0.00087731 | 5 | 0.73147 | Retained | Strong directional support |
| Xslot_vs_A | XS | Crebar | 0.0014686 | 0.0004744 | 0.002695 | 5 | 0.75355 | Retained | Strong directional support |
| Xslot_vs_A | XS | Damage | 0.00016952 | 1.9656e-05 | 0.00036683 | 5 | 1.0156 | Retained | Strong directional support |
| Y2hist_low_vs_high | Y2hist | Csurf | 0.00024125 | 8.5235e-05 | 0.00042021 | 5 |  |  | Strong directional support |
| Y2hist_low_vs_high | Y2hist | Crebar | 0.00061787 | 0.00025695 | 0.0011834 | 4 |  |  | Strong directional support |
| Y2hist_low_vs_high | Y2hist | Damage | 8.9402e-05 | 1.3766e-05 | 0.00026867 | 5 |  |  | Strong directional support |
| Y2cfg_low_vs_high | Y2cfg | Csurf | 0.00019408 | -3.256e-05 | 0.00039933 | 4 |  |  | Mixed evidence |
| Y2cfg_low_vs_high | Y2cfg | Crebar | -2.4121e-05 | -0.00027869 | 0.00021909 | 2 |  |  | No consistent advantage |
| Y2cfg_low_vs_high | Y2cfg | Damage | -1.8301e-05 | -9.3328e-05 | 4.7046e-05 | 1 |  |  | No consistent advantage |

## 按目标自身观测分层（Complete，描述性；mean_dMSE 为五个 seed 的简单平均）

| stratifier | stratum | query_set | counterfactual | target | positive_seeds | mean_dMSE | mean_RMSE_S | mean_RMSE_A | positions |
|---|---|---|---|---|---|---|---|---|---|
| target_observed_in_60m_window | False | ALL | D | Crebar | 5 | 0.0034337 | 0.14119 | 0.11958 | 77358 |
| target_observed_in_60m_window | False | ALL | D | Csurf | 5 | 0.0053459 | 0.20769 | 0.18353 | 81774 |
| target_observed_in_60m_window | False | ALL | D | Damage | 2 | -0.00011325 | 0.059662 | 0.059643 | 87123 |
| target_observed_in_60m_window | False | XM | D | Crebar | 5 | 0.0033536 | 0.14008 | 0.11851 | 52434 |
| target_observed_in_60m_window | False | XM | D | Csurf | 5 | 0.0051026 | 0.20813 | 0.18571 | 55743 |
| target_observed_in_60m_window | False | XM | D | Damage | 2 | -0.00026727 | 0.060974 | 0.062006 | 58938 |
| target_observed_in_60m_window | False | XM | Xreal | Crebar | 5 | 0.00472 | 0.14008 | 0.11851 | 52434 |
| target_observed_in_60m_window | False | XM | Xreal | Csurf | 5 | 0.0088257 | 0.20813 | 0.18571 | 55743 |
| target_observed_in_60m_window | False | XM | Xreal | Damage | 2 | -0.00021428 | 0.060974 | 0.062006 | 58938 |
| target_observed_in_60m_window | False | XS | Xslot | Crebar | 5 | 0.0041659 | 0.14246 | 0.1201 | 69378 |
| target_observed_in_60m_window | False | XS | Xslot | Csurf | 5 | 0.0054582 | 0.20821 | 0.18448 | 74088 |
| target_observed_in_60m_window | False | XS | Xslot | Damage | 2 | -4.4625e-05 | 0.059414 | 0.05966 | 76380 |
| target_observed_in_60m_window | True | ALL | D | Crebar | 5 | 0.0013315 | 0.04878 | 0.048255 | 82842 |
| target_observed_in_60m_window | True | ALL | D | Csurf | 3 | 0.00031313 | 0.10203 | 0.10054 | 78426 |
| target_observed_in_60m_window | True | ALL | D | Damage | 3 | 0.00026724 | 0.028929 | 0.032167 | 73077 |
| target_observed_in_60m_window | True | XM | D | Crebar | 5 | 0.0012314 | 0.049152 | 0.048556 | 56427 |
| target_observed_in_60m_window | True | XM | D | Csurf | 3 | 0.00027881 | 0.10096 | 0.099668 | 53118 |
| target_observed_in_60m_window | True | XM | D | Damage | 2 | 0.00028529 | 0.029146 | 0.032747 | 49923 |
| target_observed_in_60m_window | True | XM | Xreal | Crebar | 5 | 0.00087135 | 0.049152 | 0.048556 | 56427 |
| target_observed_in_60m_window | True | XM | Xreal | Csurf | 5 | 0.00037289 | 0.10096 | 0.099668 | 53118 |
| target_observed_in_60m_window | True | XM | Xreal | Damage | 3 | 0.00030355 | 0.029146 | 0.032747 | 49923 |
| target_observed_in_60m_window | True | XS | Xslot | Crebar | 5 | 0.0012216 | 0.048525 | 0.048234 | 72906 |
| target_observed_in_60m_window | True | XS | Xslot | Csurf | 4 | 0.00029491 | 0.10278 | 0.10126 | 68196 |
| target_observed_in_60m_window | True | XS | Xslot | Damage | 4 | 0.00039122 | 0.02865 | 0.032206 | 65904 |
| target_variable_measured | False | ALL | D | Crebar | 5 | 0.0032272 | 0.14038 | 0.11969 | 74760 |
| target_variable_measured | False | ALL | D | Csurf | 5 | 0.0037943 | 0.20764 | 0.18327 | 79032 |
| target_variable_measured | False | ALL | D | Damage | 3 | -0.0001178 | 0.06002 | 0.059867 | 83838 |
| target_variable_measured | False | XM | D | Crebar | 5 | 0.0030905 | 0.13929 | 0.11839 | 50529 |
| target_variable_measured | False | XM | D | Csurf | 5 | 0.0032932 | 0.20814 | 0.18545 | 53679 |
| target_variable_measured | False | XM | D | Damage | 3 | -0.00026958 | 0.061457 | 0.062272 | 56451 |
| target_variable_measured | False | XM | Xreal | Crebar | 5 | 0.0042275 | 0.13929 | 0.11839 | 50529 |
| target_variable_measured | False | XM | Xreal | Csurf | 5 | 0.0079378 | 0.20814 | 0.18545 | 53679 |
| target_variable_measured | False | XM | Xreal | Damage | 2 | -0.0002228 | 0.061457 | 0.062272 | 56451 |
| target_variable_measured | False | XS | Xslot | Crebar | 5 | 0.0040266 | 0.1416 | 0.1201 | 67050 |
| target_variable_measured | False | XS | Xslot | Csurf | 4 | 0.004159 | 0.2081 | 0.18408 | 71586 |
| target_variable_measured | False | XS | Xslot | Damage | 3 | -5.3845e-05 | 0.059756 | 0.059828 | 73335 |
| target_variable_measured | True | ALL | D | Crebar | 5 | 0.0015974 | 0.056147 | 0.051477 | 85440 |
| target_variable_measured | True | ALL | D | Csurf | 4 | 0.0022702 | 0.10762 | 0.10496 | 81168 |
| target_variable_measured | True | ALL | D | Damage | 3 | 0.00027185 | 0.02997 | 0.033261 | 76362 |
| target_variable_measured | True | XM | D | Crebar | 5 | 0.0015508 | 0.056416 | 0.052356 | 58332 |
| target_variable_measured | True | XM | D | Csurf | 4 | 0.0024773 | 0.10732 | 0.10472 | 55182 |
| target_variable_measured | True | XM | D | Damage | 3 | 0.00027893 | 0.030138 | 0.033927 | 52410 |
| target_variable_measured | True | XM | Xreal | Crebar | 5 | 0.0013748 | 0.056416 | 0.052356 | 58332 |
| target_variable_measured | True | XM | Xreal | Csurf | 5 | 0.0016014 | 0.10732 | 0.10472 | 55182 |
| target_variable_measured | True | XM | Xreal | Damage | 3 | 0.00029728 | 0.030138 | 0.033927 | 52410 |
| target_variable_measured | True | XS | Xslot | Crebar | 5 | 0.0014438 | 0.056372 | 0.051778 | 75234 |
| target_variable_measured | True | XS | Xslot | Csurf | 5 | 0.0019921 | 0.10875 | 0.10609 | 70698 |
| target_variable_measured | True | XS | Xslot | Damage | 4 | 0.00039723 | 0.029827 | 0.033425 | 68949 |

年龄段与 Cell 分层见 supporting/q4_stratification.csv、supporting/q4_cell_level_descriptive.csv（仅描述，不做独立样本检验）。
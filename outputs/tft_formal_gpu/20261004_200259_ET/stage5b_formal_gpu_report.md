# Stage5B D00正式GPU训练报告

完成15/15；时间2026-10-04T23:15:52.728065-04:00；从首次队列启动至测试结束3.132小时。

## 范围与协议

五正式seed613、827、1031、1217、1459；每seed保留500对象、720模型月D00共同异质记录。只用原B对象监督，其他可见A/B记录可作donor。60月自身历史，未来1/2/3月XYZ；年龄/720实入TFT。三方法相同159085参数、同seed初始权重及epoch顺序；self参考常量，matched同cell其他9对象，wrong同分区固定错cell9对象。原32点、原模型与原结果未修改；本轮是扩展不完整记录实验，不等同旧四A AB参考。

复用Stage5A逐字adapter与Stage4B冻结scaler/损失；float32、batch128、Adam .001、clip .5；100轮上限、patience10、min_delta0。完整可见验证标签累计9组SSE/count计算等权masked RMSE；严格下降选best。没有完整验证真值选模。全部15项结束并冻结checkpoint清单后才打开独立测试包，未用测试结果重训或选择。

## 各次训练停止与最佳轮次

| seed | method | stopped_epoch | best_epoch | best_validation_metric | stop_reason |
| --- | --- | --- | --- | --- | --- |
| 613 | self_only | 38 | 28 | 0.15018339245968 | patience10 |
| 613 | matched_basket | 19 | 9 | 0.1538461431866898 | patience10 |
| 613 | wrong_basket | 26 | 16 | 0.182311977190081 | patience10 |
| 827 | self_only | 38 | 28 | 0.1596910496972083 | patience10 |
| 827 | matched_basket | 34 | 24 | 0.1847526167111589 | patience10 |
| 827 | wrong_basket | 39 | 29 | 0.2051238518988005 | patience10 |
| 1031 | self_only | 37 | 27 | 0.1897158540833341 | patience10 |
| 1031 | matched_basket | 34 | 24 | 0.1660123522645585 | patience10 |
| 1031 | wrong_basket | 28 | 18 | 0.2081075090409751 | patience10 |
| 1217 | self_only | 27 | 17 | 0.1836608718421389 | patience10 |
| 1217 | matched_basket | 22 | 12 | 0.1741066934520251 | patience10 |
| 1217 | wrong_basket | 27 | 17 | 0.1755868460034737 | patience10 |
| 1459 | self_only | 27 | 17 | 0.1752582422785393 | patience10 |
| 1459 | matched_basket | 45 | 35 | 0.1642413511387262 | patience10 |
| 1459 | wrong_basket | 40 | 30 | 0.1747414649610107 | patience10 |

## 训练与恢复

失败记录数0；恢复记录：无。每epoch原子last含model/Adam/scheduler、早停、Python/NumPy/CPU-CUDA RNG及下一epoch顺序规则；断点按完整epoch恢复，不选多次运行最优。CUDA已有确定性警告保留，不承诺跨次GPU运行位级一致。

## 测试主表：三步合并相对改善

| target | contrast | mean_improvement_percent | sample_SD | positive_seeds | n_seeds |
| --- | --- | --- | --- | --- | --- |
| Csurf | matched_basket_vs_self_only | 8.843042632777625 | 8.71544791952837 | 4 | 5 |
| Csurf | matched_basket_vs_wrong_basket | 11.148891062165688 | 6.825906048310055 | 5 | 5 |
| Csurf | wrong_basket_vs_self_only | -2.755986807069674 | 8.153890700729747 | 2 | 5 |
| Crebar | matched_basket_vs_self_only | 12.404683853077449 | 9.885722987221103 | 5 | 5 |
| Crebar | matched_basket_vs_wrong_basket | 10.176763195137065 | 7.097927117555201 | 5 | 5 |
| Crebar | wrong_basket_vs_self_only | 2.28335720314674 | 10.955473850656716 | 3 | 5 |
| Damage | matched_basket_vs_self_only | -3.1438893811109194 | 14.498547771171399 | 2 | 5 |
| Damage | matched_basket_vs_wrong_basket | 4.141112811542334 | 9.16742056933023 | 3 | 5 |
| Damage | wrong_basket_vs_self_only | -7.882351100775241 | 14.456074630643744 | 1 | 5 |

各seed/目标/H+1、H+2、H+3及合并的RMSE、MAE见evaluation/metrics_by_seed_target_horizon.csv；合并指标从所有残差计算，非horizon RMSE平均。平均改善先逐seed计算再均值，样本SD采用ddof1。负结果全部保留。NPZ和长表保留seed/cell/object/window/origin/horizon/target。单位为simulation units。

## 导师目标对应的描述性结论

Csurf，matched_basket_vs_self_only：五seed平均改善8.843%，SD8.715，正向4/5。

Csurf，matched_basket_vs_wrong_basket：五seed平均改善11.149%，SD6.826，正向5/5。

Csurf，wrong_basket_vs_self_only：五seed平均改善-2.756%，SD8.154，正向2/5。

Crebar，matched_basket_vs_self_only：五seed平均改善12.405%，SD9.886，正向5/5。

Crebar，matched_basket_vs_wrong_basket：五seed平均改善10.177%，SD7.098，正向5/5。

Crebar，wrong_basket_vs_self_only：五seed平均改善2.283%，SD10.955，正向3/5。

Damage，matched_basket_vs_self_only：五seed平均改善-3.144%，SD14.499，正向2/5。

Damage，matched_basket_vs_wrong_basket：五seed平均改善4.141%，SD9.167，正向3/5。

Damage，wrong_basket_vs_self_only：五seed平均改善-7.882%，SD14.456，正向1/5。

本轮检验共同存在年龄、频率、随机/连续缺失与变量子集差异时，额外可见关联记录是否提高预测。结果仅支持上述固定D00合成协议下的描述性比较；不预设matched优于self/wrong，不把三目标或所有年龄均获益作为结论。

## 限制

五种子对应再生成总体/划分/训练的变化；对象窗口与horizon相互重叠，不是独立物理重复。本轮不报告p值或置信区间。matched/wrong实际可用量及陈旧程度不同，不能将差异全部归于物理匹配因果作用。Damage饱和、年度混叠、月度约定未物理校准和重建前缀来源限制保留。完整测试noisy仅离线评价；有限三个目标和固定缺失分配不证明普遍真实桥梁有效性。

## 可追溯文件

formal_config.json及SHA；source_manifest_sha256.csv；fixed_checkpoint_manifest.csv及SHA；各seed/method的last/best、epoch JSON、history和training.log；progress历史；evaluation预测/指标；README复现及恢复命令。
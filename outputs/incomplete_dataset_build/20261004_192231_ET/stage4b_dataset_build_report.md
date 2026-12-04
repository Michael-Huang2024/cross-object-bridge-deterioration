# 阶段4B：D00共同异质不完整数据库与隔离数据接口



本次目录：`D:\P2_0927_01\outputs\incomplete_dataset_build\20261004_192231_ET`。冻结4A SHA：`673c27699608ffe32f3b6fe9e283749e397831a27a126995e20a10d0d3d9b899`。本轮build_config SHA：`573afd7d0f40dfc67b4eb73ca8d16655d66081fcbe5be1c6f53f701a529501ba`。



## 1. 完成范围



状态：**D00_BUILD_AND_INTERFACES_VERIFIED**。六套D00实际构建；每套500对象×720模型月×5通道，全部360,000对象月记录保留。只复用4A D00计划、掩码和映射，无新随机抽样，无E01–E05/R00构建。

检查共766项，失败0项；1178个保护文件哈希未变=True；本轮实现哈希未变=True。没有TFT实例、模型前向、优化器、训练或性能评价。



## 2. 可见数据库和来源



每seed/visible/common_visible.npz仅保存masked visible values、mask、三静态配置、身份/年龄/计划与错误cell映射；不可见值保持NaN。没有完整noisy/latent备用字段，也没有exposure、transport或对象倍数等潜在参数。frozen_masks.npz保留独立缺失原因，object_plans.csv原样复制4A计划；object_configuration_link.csv仅连接已批准配置。visible_monthly.csv.gz逐月列出可见数值、五变量mask/可测标记和各缺失原因，空月不删除。

原始source文件路径与SHA独立列在source_provenance.csv，不作为模型读取接口参数。仅构建器和独立评价导出器读取源noisy；latent未用于构建。101仅开发，五个正式seed分别保存且不合并物理对象身份。前缀隐藏noisy和正式完整总体的阶段2/3重建限制均保留。



## 3. 对象、监督和固定查询



全部500对象保留并可按自身可见记录进入参考池；只有原B对象参与训练、验证及测试目标查询。这是保持任务连续性的实现选择，不是导师要求全部500对象贡献监督。A只提供观测/参考，B也可为其他B提供参考。

| seed | partition | objects | A_objects | B_objects | cells | visible_scalars | query_windows | windows_with_any_visible_label | windows_without_visible_label | B_objects_with_any_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | train | 300 | 120 | 180 | 30 | 50926 | 32040 | 13348 | 18692 | 171 |
| 101 | validation | 100 | 40 | 60 | 10 | 16327 | 10680 | 4392 | 6288 | 57 |
| 101 | test | 100 | 40 | 60 | 10 | 17851 | 10680 | 4253 | 6427 | 57 |
| 613 | train | 300 | 120 | 180 | 30 | 51535 | 32040 | 13790 | 18250 | 175 |
| 613 | validation | 100 | 40 | 60 | 10 | 18556 | 10680 | 4646 | 6034 | 59 |
| 613 | test | 100 | 40 | 60 | 10 | 16251 | 10680 | 4307 | 6373 | 56 |
| 827 | train | 300 | 120 | 180 | 30 | 51015 | 32040 | 13538 | 18502 | 171 |
| 827 | validation | 100 | 40 | 60 | 10 | 16898 | 10680 | 4760 | 5920 | 60 |
| 827 | test | 100 | 40 | 60 | 10 | 16642 | 10680 | 4245 | 6435 | 56 |
| 1031 | train | 300 | 120 | 180 | 30 | 50995 | 32040 | 13522 | 18518 | 174 |
| 1031 | validation | 100 | 40 | 60 | 10 | 16889 | 10680 | 3924 | 6756 | 54 |
| 1031 | test | 100 | 40 | 60 | 10 | 16643 | 10680 | 4656 | 6024 | 59 |
| 1217 | train | 300 | 120 | 180 | 30 | 49810 | 32040 | 13684 | 18356 | 173 |
| 1217 | validation | 100 | 40 | 60 | 10 | 18386 | 10680 | 4641 | 6039 | 57 |
| 1217 | test | 100 | 40 | 60 | 10 | 16372 | 10680 | 4266 | 6414 | 57 |
| 1459 | train | 300 | 120 | 180 | 30 | 48451 | 32040 | 12919 | 19121 | 166 |
| 1459 | validation | 100 | 40 | 60 | 10 | 16722 | 10680 | 4409 | 6271 | 56 |
| 1459 | test | 100 | 40 | 60 | 10 | 17543 | 10680 | 4502 | 6178 | 56 |

每B对象178个origin，历史60月，未来1/2/3月；train32,040、validation10,680、test10,680查询。训练/验证的无标签窗口在原查询保留，并单列excluded_zero_label.csv，supervised_indices将其排除出损失；测试10,680查询完整保留，包括无历史/无参考/从未测目标对象。



## 4. 三类隔离读取接口



`interfaces.VisibleStore/InputReader/QueryDataset`只接受D00_VISIBLE_ONLY包；目标值和标签mask不是输入特征。`SupervisionReader`仅接受train/validation的D00_VISIBLE_LABELS包，从可见未来目标取得mask；缺标签有限0只是计算占位。`evaluation_only.EvaluationReader`显式接受offline_test_evaluation用途的独立D00_PRIVILEGED_TEST_EVALUATION包；普通读取器拒绝它，普通模块不导入评价模块。没有完整validation真值包。

测试真值存于根目录isolated_evaluation/seed_*/test_truth.npz，与每seed可见训练包目录分开。这是软件读取角色隔离，不是防止任意文件访问的安全沙箱；未来训练适配必须继续遵守。



## 5. 因果预处理、donor与年龄



历史不压缩：encoder(60,22)含五通道因果前向保持值、实际mask、recency/60、窗口内never标记、age_months/720及已知schedule。只从60月窗口内取值，初段缺失标准化0并标记never。decoder(3,2)仅未来已知年龄和计划，不含未来真实mask/数值。static(3)是EnvironmentClass/CoverThickness/MaterialClass；basket_context(20)为逐通道中位值、count/9、陈旧程度/60及missing。

年龄实际进入接口：encoder第20列（0-based），decoder第0列；位置/shape/18个实际查询年龄样例见feature_schema.json和age_feature_samples.json。这里只证明数据接口带年龄，未证明任何模型利用年龄提高效果。

matched来自同cell其他九对象；wrong严格复用同分区无固定点映射，排除相同B槽位。每通道取每donor窗口内截至origin最新实际观测，再取中位数。donor_provenance按分区/方法保存九来源ID、各通道源索引/月龄、有效数、mask和中位陈旧度。所有来源身份/时间/可见性经过检查，无自身或跨分区参考。

| seed | windows | matched_zero_fraction | wrong_zero_fraction | matched_count_mean | wrong_count_mean | matched_all_channels_empty_fraction | count_exact_match_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 10680 | 0.193352 | 0.196723 | 1.49607 | 1.32388 | 0.0511236 | 0.21161 |
| 613 | 10680 | 0.159457 | 0.243446 | 1.32266 | 1.27528 | 0.0395131 | 0.288764 |
| 827 | 10680 | 0.294101 | 0.239607 | 1.18586 | 1.37388 | 0.0361423 | 0.256648 |
| 1031 | 10680 | 0.182491 | 0.194757 | 1.38474 | 1.42921 | 0.0692884 | 0.370599 |
| 1217 | 10680 | 0.238764 | 0.321816 | 1.58043 | 1.41798 | 0.00177903 | 0.227715 |
| 1459 | 10680 | 0.175843 | 0.0941948 | 1.44335 | 1.63839 | 0.038015 | 0.205899 |

空参考填值0/count0/陈旧sentinel1/missing1，不删除查询；不声称模型预测相同。实际可用数和陈旧度差异继续构成matched/wrong比较的解释限制。新basket是五通道扩展协议，不等同旧四A的AB参考。



## 6. 训练统计与masked RMSE



每seed training_statistics.json及provenance CSV记录每字段独立训练拟合的count、center、population SD、scale和回退。输入使用训练可见唯一对象月；目标使用可达监督月份去重后的训练B可见目标；静态使用训练对象。占位/插补/隐藏值不计入统计。共同统计供三方法使用。

保留4A损失类型/等权：每目标×步长独立SSE/N，九个RMSE以1/9求和。补齐口径在生成前写入build_config：batch无支持分量贡献0、不按active数重归一；全空batch返回skip_update，必须不更新优化器；零残差选择零次梯度，不在数值加epsilon。完整验证累计SSE/count后计算，任何零支持分量拒绝选模。

手工张量验证数值、缺标签任意值/NaN不变性、缺失梯度0、全空batch和完美残差梯度、跨batch累计；seed101可见监督另用固定人为残差测试。loss_fixture_results.json不是模型预测/性能结果。batch损失是局部随机近似，不宣称是完整epoch非线性RMSE梯度的无偏估计；详见method_comparison_protocol.md。



## 7. 风险定向验证和下一步



逐seed校验可见值与source noisy在mask位置位级相同、其他位置NaN；长表回读一致；对象/掩码/划分/查询与4A一致；全部目标步长标签数以及参考数量/陈旧度与4A预检对齐。CSV浮点摘要仅允许预设2e-14序列化误差，离散计数、索引、数组精确比较。

seed101内存副本扰动验证隐藏值、未来数值/未来实际mask不影响当前自身输入或donor；验证/测试及隐藏值变化不影响训练统计。三方法共用监督和查询，不按donor删困难窗口。读取器拒绝评价包；未修改任何源来进行扰动。

可进入下一轮seed101最小TFT适配及运行检查：True。下一轮应实现模型张量适配、确认decoder隔离、年龄实际连接和损失累计/skip_update集成，再决定训练；本轮不自动进入。保留年度季节混叠、Damage饱和、未校准模型月和正式重建来源限制，不挑年龄或替换模拟器。



## 8. 文件与复现



入口run_all.py，覆盖保护及示例见README.md；dataset_manifest.csv列出所有交付文件角色、大小和SHA。各seed visible/queries/supervision/donor_provenance及training_statistics；独立isolated_evaluation/目录；接口、损失、构建和验证脚本均在本目录。本轮没有修改论文或原始实验。
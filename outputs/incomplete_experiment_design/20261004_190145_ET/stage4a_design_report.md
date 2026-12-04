# 阶段4A：共同异质不完整数据库设计与可用性检查



目录：`D:\P2_0927_01\outputs\incomplete_experiment_design\20261004_190145_ET`；源：`D:\P2_0927_01\outputs\extended_monthly_source\20261004_184616_ET`。



## 1. 核心交付与范围



核心是**D00：同一500对象总体内同时存在年龄、间隔、时间缺失和变量子集异质性**。不是把同质数据集并排列为主研究。五正式seed各自一套总体；101只作开发，不能合成一套“共同物理总体”。原A/B身份保留但新增测量协议不受原通道限制。本轮交付42套元数据/掩码（6seed×7条件），不含正式测量数值训练包。

最高优先级约束来自用户转述导师要求；本轮没有重新读取导师邮件原件，不声称附件邮件原文已经独立核对。逐条映射见supervisor_requirements_traceability.csv。原始实验保持冻结。



## 2. 精简推荐条件



| id | purpose | comparison_type | age_rule | interval | point_probability | block_length | variable_rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D00 | CORE: one heterogeneous common database | primary database | bands240 | mixed | mixed | mixed | mixed23 |
| E01 | Align record age, same length | explanatory age composition | early240 | mixed | mixed | mixed | mixed23 |
| E02 | Monthly schedule | explanatory frequency | bands240 | 1 | mixed | mixed | mixed23 |
| E03 | Remove random point loss | explanatory point loss | bands240 | mixed | 0 | mixed | mixed23 |
| E04 | Remove contiguous block loss | explanatory block loss | bands240 | mixed | mixed | 0 | mixed23 |
| E05 | Original AB/XYZ visibility | explanatory measurement protocol | bands240 | mixed | mixed | mixed | original |
| R00 | Long trajectory reference | reference, not old A1 | full | 1 | 0 | 0 | original |

D00为必须的核心；E01–E05仅为解释性单机制移除，R00为新接口长轨迹参考。E05改变测量数量和组合，不能解释成纯组合收益。原A1严格四A的AB参考保持历史身份；新增所有条件统一采用其他9对象的实际可用记录，R00不等于原A1。



## 3. 共同数据库中具体对象提供什么



每对象在同一720月轴保留240月记录：年龄范围按分区/kind平衡分配到1–240、241–480、481–720，完全由720/3确定；不是依据Damage饱和选段。频率1/6/12平衡分配；相位floor(U×interval)，计划规则(age−1)%interval=phase。点缺失概率0/.2/.5按对象平衡分配；一次缺失删除该次检测全部已测变量。半数对象一个60模型月缺失块，起点均匀选自record_start..record_end−59；另一半无块。2/3变量各半，从独立五通道排列取前k，故同样数量可有不同组合；不强制cell覆盖所有变量。

这些比例/年龄段/块长度都是合成压力测试选择，没有真实桥梁检测制度证据。分配在partition×原kind内独立平衡，各机制独立流；三分组余数保留而不伪称精确1/3。D00_object_plans.csv给出每对象具体年龄、间隔、相位、点缺失概率、块起点和变量；D00_scheduled_visits.csv.gz逐个计划月给出丢失原因及五变量最终可见标记；D00.npz保留所有720月独立布尔原因。没有互斥原因码。

年龄外、未计划、变量未测、随机丢失和块丢失可同时成立，各自分母见mask_reason_summary.csv；缺失原因数不能直接相加。点缺失分母是原本处于年龄范围且计划检测的访问，标量分母进一步乘该对象可测变量数；块损失按实际计划访问统计。



| seed | B_objects | B_without_all_XYZ | B_with_no_XYZ_measurement | B_with_AB_self_input | different_subsets | two_variable_objects | three_variable_objects |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 300 | 293 | 15 | 244 | 20 | 250 | 250 |
| 613 | 300 | 284 | 10 | 244 | 20 | 250 | 250 |
| 827 | 300 | 285 | 12 | 246 | 20 | 250 | 250 |
| 1031 | 300 | 282 | 13 | 242 | 20 | 250 | 250 |
| 1217 | 300 | 287 | 13 | 226 | 20 | 250 | 250 |
| 1459 | 300 | 288 | 22 | 246 | 20 | 250 | 250 |

这些B仍是评价对象；没有XYZ可测的对象不能贡献自身XYZ监督，但可作为无目标标签的测试/输入对象，模型仅通过其他训练对象的有效标签学习。不能以完整源值补这些标签。



## 4. 窗口推荐与可用性



推荐新增统一历史**60个月**，预测未来**1/2/3模型月**。只比较seed101掩码覆盖候选5/24/36/60，无模型性能和目标分布选择。预先规则：取9个间隔×点缺失强度组中最差“可测变量至少2次历史观测比例”，选择达到最佳候选90%的最短窗口。实测：`{"5": 0.0, "24": 0.18398289918472857, "36": 0.37760690962713295, "60": 0.669973703083911}`。这是可用性折中，不保证所有稀疏窗口有两次观测。

完整候选、0/1/≥2比例、访问次数、最近观测陈旧度、完全无历史、各目标步长标签数见development_window_strata.csv、window_feasibility.csv与label_availability.csv。年度观测在60月内计划约5次，但点/块损失可导致0或1次；增加窗口不能创造监督。年度观测的主要任务仍是稀疏历史→未来月度状态，而非未来3次年度检测。

历史包含origin月，目标从下一月起；保持月度网格，不删除压缩空月。主要查询要求完整历史网格及三目标月在固定记录年龄范围内，而不要求有观测。跨情景共享查询交集见query_overlap.csv。老龄段全部保留；年龄对照的分布变化必须单独说明。



## 5. 稀疏监督与参考可用性



| seed | candidate_windows | windows_any_valid_label | windows_no_valid_label | available_label_slots | unique_object_month_labels | objects_with_labels | cells_with_labels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 32040 | 13348 | 18692 | 4361 | 4361 | 84 | 30 |
| 613 | 32040 | 13790 | 18250 | 3450 | 3450 | 77 | 30 |
| 827 | 32040 | 13538 | 18502 | 4086 | 4086 | 78 | 29 |
| 1031 | 32040 | 13522 | 18518 | 4655 | 4655 | 89 | 30 |
| 1217 | 32040 | 13684 | 18356 | 4708 | 4708 | 93 | 30 |
| 1459 | 32040 | 12919 | 19121 | 4940 | 4940 | 94 | 30 |

上表仅列核心训练Crebar H+1及任一标签窗口概况；完整三目标×三步×分区见label_availability.csv，重叠窗口计数与独立对象月计数分别给出。每个seed/条件的train、validation各9分量零支持条目数：0。计数非零仅证明可形成监督，不能证明预测效果、泛化能力或信息充足。年度高缺失与完全不测目标的对象监督尤其稀疏。

| seed | windows | matched_zero_fraction | wrong_zero_fraction | matched_count_mean | wrong_count_mean | matched_all_channels_empty_fraction | count_exact_match_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 10680 | 0.19335 | 0.19672 | 1.4961 | 1.3239 | 0.051124 | 0.21161 |
| 613 | 10680 | 0.15946 | 0.24345 | 1.3227 | 1.2753 | 0.039513 | 0.28876 |
| 827 | 10680 | 0.2941 | 0.23961 | 1.1859 | 1.3739 | 0.036142 | 0.25665 |
| 1031 | 10680 | 0.18249 | 0.19476 | 1.3847 | 1.4292 | 0.069288 | 0.3706 |
| 1217 | 10680 | 0.23876 | 0.32182 | 1.5804 | 1.418 | 0.001779 | 0.22772 |
| 1459 | 10680 | 0.17584 | 0.094195 | 1.4434 | 1.6384 | 0.038015 | 0.2059 |

没有donor的测试窗口保留，同一目标/情景的所有方法使用相同查询。缺通道参考值标准化后0、count0、missing1；完全空池回到相同自身输入条件。错误参考固定同分区无固定点置换，匹配潜在池数9及4A+5B身份组成，但实际通道计数和陈旧度仍可能不同，表中如实给出；不能宣称严格可用性匹配，也不按目标相似性筛映射。



## 6. 最小输入/损失适配及因果检查



新增自身输入是五通道可用值+mask+距最后观测时间+窗口内从未观测标记，年龄age/720进入encoder和known decoder。自身含AB时不再称3D-only。参考只取同cell其他9对象在origin或以前且落在窗口的实际可见观测，按通道取每donor最新值再中位聚合，附count和陈旧程度。该池与原四A参考不同，必须标为新增协议；比较方法的自身信息相同。

需要独立TFT adapter与target×horizon masked loss，现有NaN处理、共享weight和序列长度分母不足。缺失标签的零只是计算占位，不参与监督、不用于scaler。验证选模只用可见标签；完整noisy的独立测试评价器不得回流到输入/训练/验证。具体分母、归一化与回退见evaluation_protocol.md、model_interface_requirements.md。

seed101独立预处理原型执行20项检查，全部通过=True：未来值/未来实际缺失/隐藏值扰动不改变特征，验证测试数值不改变训练输入scaler，同cell同分区/时间截止，以及空输入回退。没有加载模型或运行预测；不能据此声称TFT适配已经完成。



## 7. 成本与执行顺序



每240月记录每B对象有240−60−2=178个候选origin；每正式seed核心train/validation/test各180/60/60个B对象。R00每对象720−60−2=658个origin。数量和仅输入张量内存下界见compute_budget.csv，不含梯度、激活、优化器或DataFrame开销。

核心D00仅需未来5seed×3个学习方法=15次训练；其余5解释性条件+1参考若全部执行，再90次，总105次。持续值方法35个seed×条件评价任务、无需训练。101仅接口开发、不合入正式结果。本轮实际训练/推理次数0。没有GPU测速，时长NOT AVAILABLE。

推荐保留全部合法月度origin，用索引和按批切片避免全部窗口复制。若之后资源不足，候选降采样规则为每对象每12月块按对象ID+块索引确定一个origin，年度内余数循环，所有方法共用；必须另行冻结并重新核对监督覆盖，不在本轮默认采用，也不按标签值/误差抽样。



## 8. 问题、边界与阶段4B门槛



结构检查300项全部通过=True；保护清单1011文件哈希未变=True。正式数值未加载；只读身份/static与掩码计算，哈希扫描字节不是目标分布分析。推荐配置冻结在正式掩码生成之前，SHA见recommended_design_config.sha256。没有重抽更有利种子。

七条件均可构建，核心共同数据库具备进入阶段4B源测量遮蔽构建的设计条件；但尚不具备直接训练条件。4B需实现并验证隔离输入/监督/评价读取接口、标签mask和训练统计；后续训练前还须验证TFT适配、损失梯度/分母和年龄真实进入模型。

限制：部分对象无目标监督，部分查询无通道donor；年度对象固定相位使其自身季节变化混叠，群体相位分散不能消除；老龄Damage饱和保留；正式总体重建证据等级不变；模型月不是校准桥龄。阶段3已查看正式生成器长期诊断，此事实公开，不能称本设计在看任何正式数据前完成或externally preregistered。

停止于阶段4A：没有正式数值训练包、模型训练/推理、原代码/数据/论文修改。完整复现见README.md。
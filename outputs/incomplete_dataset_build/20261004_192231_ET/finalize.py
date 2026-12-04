from common import *
OUT=output_arg();cfg=frozen(OUT);assert not (OUT/'build_status.json').exists()
checks=pd.read_csv(OUT/'validation_checks.csv');counts=pd.read_csv(OUT/'dataset_counts.csv');don=pd.read_csv(OUT/'donor_availability.csv');lab=pd.read_csv(OUT/'label_counts.csv')
final=[]
for r in pd.read_csv(OUT/'protected_source_manifest.csv').to_dict('records'):
 h=sha(r['path']);final.append(dict(path=r['path'],sha256_before=r['sha256_before'],sha256_after=h,unchanged=h==r['sha256_before']))
csvwrite(OUT/'protected_source_final_checks.csv',final)
code_ok=all(sha(Path(__file__).parent/name)==h for name,h in cfg['implementation_sha256'].items());good=bool(checks.passed.all()) and all(r['unchanged'] for r in final) and code_ok
status=dict(status='D00_BUILD_AND_INTERFACES_VERIFIED' if good else 'COMPLETED_WITH_FAILED_CHECKS',seeds=SEEDS,formal_seeds=SEEDS[1:],scenario='D00',checks=len(checks),failed_checks=checks[~checks.passed].to_dict('records'),protected_files=len(final),protected_hashes_unchanged=all(r['unchanged'] for r in final),frozen_implementation_hashes_unchanged=code_ok,visible_databases=6,objects_per_database=500,monthly_points_per_object=720,supervised_object_population='original B only,300 per seed; actual contributors fewer due to variable/time masks',training_performed=False,inference_performed=False,TFT_instantiated=False,optimizer_updates=0,age_in_interface=True,model_age_benefit_demonstrated=False,ready_for_next_seed101_minimal_TFT_adapter_check=good,full_training_ready=False,remaining_gate='Implement minimal TFT tensor adapter, verify decoder isolation, loss integration and feature positions with seed101 before any formal training',limitations=['logical reader isolation, not filesystem security boundary','expanded five-channel nine-object basket, not old2D-to3D protocol','fixed formal reconstruction provenance retained','annual aliasing and late Damage saturation retained','correct/wrong actual availability differs; no strict matching claim','minibatch masked RMSE is local stochastic surrogate, exact pooled selection metric requires accumulated SSE/count'])
write(OUT/'build_status.json',status)
protocol='''# Shared comparison protocol

Three future learning methods: self_only, matched_basket, wrong_basket. QueryDataset uses exactly the same query NPZ, supervised-row list and training statistics for all. Encoder own values/masks/recency/never flags/age/schedule and3 static configuration fields are identical. Only basket_context20 differs. Test never filters empty histories, empty donors or targets that were never measured on that object. No models have been instantiated; common tensor shapes do not prove a future model implementation has identical parameter counts.

The common database retains500 objects/50 cells per population. B objects alone are targets; A and peer B can donate actually observed channels. Correct pool=other9 in same cell. Wrong pool=9 in fixed same-partition wrong cell excluding the target's original within-cell B slot. Both potential pools have4A+5B; actual availability and staleness differ. Empty reference means no extra observed information; it does NOT imply separately trained models would produce identical predictions.

Input normalization uses unique visible train object-month measurements, not carried values or zero placeholders. Static normalization uses unique training objects. Target normalization uses deduplicated reachable visible training B object-month labels. A constant field uses scale1; an unsupported input uses mean0/scale1 with flags, and unsupported target blocks construction. Fallback means use only these target-training means. No persistence predictions are computed.

Loss preserves4A: L_batch=(1/9) sum_hj sqrt(SSE_hj/N_hj). When N=0 the component value/gradient is0 and fixed1/9 weighting is retained, not renormalized across active components. All-empty batch returns skip_update=True and must skip any optimizer update, including weight decay. At exact zero residual use zero subgradient; the loss value is exact with no added epsilon. Different observed sample counts never multiply a component's fixed weight. Batch loss is a local stochastic surrogate: nonlinear RMSE and changing support mean it is not an unbiased gradient estimate of the pooled epoch objective. This limitation is explicit; no optimizer/sampler is selected or tested here.

Validation/epoch selection is computed from accumulated9 SSEs and9 effective counts across the whole partition, then the same equal1/9 expression. Do not average batch RMSEs. Any zero-support epoch component makes the selection metric invalid (raises error); an empty diagnostic epoch can return None with strict support checking disabled, never a usable zero score. Target mask never becomes a predictor. Loss placeholders are not truths, observations or scaler inputs.

EvaluationReader is the only provided API for privileged complete-noisy fixed test truth. Its module is not imported by input/supervision loaders. These reject evaluation-role packages and do not accept source paths. This is deliberate software-role isolation, not OS access control; future training code must be reviewed to keep evaluation reading outside fitting/selection. There is no complete validation truth package. All error calculations this round compare array correspondence or hand loss fixtures, not model performance.

Simulation units; age is a synthetic model-month convention, not verified bridge calendar age. Full formal populations are reconstructed and historically subset-verified; new measurement protocols over hidden prefix channels are synthetic reconstructions, not newly discovered historical observations. Original baseline and four-A AB reference comparisons remain unchanged. Expanded D00 basket uses arbitrary visible five-channel peer data; future gains cannot all be described as2D-to3D transfer.
'''
(OUT/'method_comparison_protocol.md').write_text(protocol,encoding='utf-8')
def table(d,cols):
 rows=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for _,r in d.iterrows():rows.append('| '+' | '.join(f'{r[c]:.6g}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
 return '\n'.join(rows)
report=['# 阶段4B：D00共同异质不完整数据库与隔离数据接口','',f'本次目录：`{OUT}`。冻结4A SHA：`{cfg["design_sha256"]}`。本轮build_config SHA：`{sha(OUT/"build_config.json")}`。','',
'## 1. 完成范围','',f'状态：**{status["status"]}**。六套D00实际构建；每套500对象×720模型月×5通道，全部360,000对象月记录保留。只复用4A D00计划、掩码和映射，无新随机抽样，无E01–E05/R00构建。',
f'检查共{len(checks)}项，失败{int((~checks.passed).sum())}项；{len(final)}个保护文件哈希未变={status["protected_hashes_unchanged"]}；本轮实现哈希未变={code_ok}。没有TFT实例、模型前向、优化器、训练或性能评价。','',
'## 2. 可见数据库和来源','',
'每seed/visible/common_visible.npz仅保存masked visible values、mask、三静态配置、身份/年龄/计划与错误cell映射；不可见值保持NaN。没有完整noisy/latent备用字段，也没有exposure、transport或对象倍数等潜在参数。frozen_masks.npz保留独立缺失原因，object_plans.csv原样复制4A计划；object_configuration_link.csv仅连接已批准配置。visible_monthly.csv.gz逐月列出可见数值、五变量mask/可测标记和各缺失原因，空月不删除。',
'原始source文件路径与SHA独立列在source_provenance.csv，不作为模型读取接口参数。仅构建器和独立评价导出器读取源noisy；latent未用于构建。101仅开发，五个正式seed分别保存且不合并物理对象身份。前缀隐藏noisy和正式完整总体的阶段2/3重建限制均保留。','',
'## 3. 对象、监督和固定查询','',
'全部500对象保留并可按自身可见记录进入参考池；只有原B对象参与训练、验证及测试目标查询。这是保持任务连续性的实现选择，不是导师要求全部500对象贡献监督。A只提供观测/参考，B也可为其他B提供参考。',
table(counts,['seed','partition','objects','A_objects','B_objects','cells','visible_scalars','query_windows','windows_with_any_visible_label','windows_without_visible_label','B_objects_with_any_label']),
'每B对象178个origin，历史60月，未来1/2/3月；train32,040、validation10,680、test10,680查询。训练/验证的无标签窗口在原查询保留，并单列excluded_zero_label.csv，supervised_indices将其排除出损失；测试10,680查询完整保留，包括无历史/无参考/从未测目标对象。','',
'## 4. 三类隔离读取接口','',
'`interfaces.VisibleStore/InputReader/QueryDataset`只接受D00_VISIBLE_ONLY包；目标值和标签mask不是输入特征。`SupervisionReader`仅接受train/validation的D00_VISIBLE_LABELS包，从可见未来目标取得mask；缺标签有限0只是计算占位。`evaluation_only.EvaluationReader`显式接受offline_test_evaluation用途的独立D00_PRIVILEGED_TEST_EVALUATION包；普通读取器拒绝它，普通模块不导入评价模块。没有完整validation真值包。',
'测试真值存于根目录isolated_evaluation/seed_*/test_truth.npz，与每seed可见训练包目录分开。这是软件读取角色隔离，不是防止任意文件访问的安全沙箱；未来训练适配必须继续遵守。','',
'## 5. 因果预处理、donor与年龄','',
'历史不压缩：encoder(60,22)含五通道因果前向保持值、实际mask、recency/60、窗口内never标记、age_months/720及已知schedule。只从60月窗口内取值，初段缺失标准化0并标记never。decoder(3,2)仅未来已知年龄和计划，不含未来真实mask/数值。static(3)是EnvironmentClass/CoverThickness/MaterialClass；basket_context(20)为逐通道中位值、count/9、陈旧程度/60及missing。',
'年龄实际进入接口：encoder第20列（0-based），decoder第0列；位置/shape/18个实际查询年龄样例见feature_schema.json和age_feature_samples.json。这里只证明数据接口带年龄，未证明任何模型利用年龄提高效果。',
'matched来自同cell其他九对象；wrong严格复用同分区无固定点映射，排除相同B槽位。每通道取每donor窗口内截至origin最新实际观测，再取中位数。donor_provenance按分区/方法保存九来源ID、各通道源索引/月龄、有效数、mask和中位陈旧度。所有来源身份/时间/可见性经过检查，无自身或跨分区参考。',
table(don[(don.partition=='test')&(don.variable=='Crebar')],['seed','windows','matched_zero_fraction','wrong_zero_fraction','matched_count_mean','wrong_count_mean','matched_all_channels_empty_fraction','count_exact_match_fraction']),
'空参考填值0/count0/陈旧sentinel1/missing1，不删除查询；不声称模型预测相同。实际可用数和陈旧度差异继续构成matched/wrong比较的解释限制。新basket是五通道扩展协议，不等同旧四A的AB参考。','',
'## 6. 训练统计与masked RMSE','',
'每seed training_statistics.json及provenance CSV记录每字段独立训练拟合的count、center、population SD、scale和回退。输入使用训练可见唯一对象月；目标使用可达监督月份去重后的训练B可见目标；静态使用训练对象。占位/插补/隐藏值不计入统计。共同统计供三方法使用。',
'保留4A损失类型/等权：每目标×步长独立SSE/N，九个RMSE以1/9求和。补齐口径在生成前写入build_config：batch无支持分量贡献0、不按active数重归一；全空batch返回skip_update，必须不更新优化器；零残差选择零次梯度，不在数值加epsilon。完整验证累计SSE/count后计算，任何零支持分量拒绝选模。',
'手工张量验证数值、缺标签任意值/NaN不变性、缺失梯度0、全空batch和完美残差梯度、跨batch累计；seed101可见监督另用固定人为残差测试。loss_fixture_results.json不是模型预测/性能结果。batch损失是局部随机近似，不宣称是完整epoch非线性RMSE梯度的无偏估计；详见method_comparison_protocol.md。','',
'## 7. 风险定向验证和下一步','',
'逐seed校验可见值与source noisy在mask位置位级相同、其他位置NaN；长表回读一致；对象/掩码/划分/查询与4A一致；全部目标步长标签数以及参考数量/陈旧度与4A预检对齐。CSV浮点摘要仅允许预设2e-14序列化误差，离散计数、索引、数组精确比较。',
'seed101内存副本扰动验证隐藏值、未来数值/未来实际mask不影响当前自身输入或donor；验证/测试及隐藏值变化不影响训练统计。三方法共用监督和查询，不按donor删困难窗口。读取器拒绝评价包；未修改任何源来进行扰动。',
f'可进入下一轮seed101最小TFT适配及运行检查：{good}。下一轮应实现模型张量适配、确认decoder隔离、年龄实际连接和损失累计/skip_update集成，再决定训练；本轮不自动进入。保留年度季节混叠、Damage饱和、未校准模型月和正式重建来源限制，不挑年龄或替换模拟器。','',
'## 8. 文件与复现','',
'入口run_all.py，覆盖保护及示例见README.md；dataset_manifest.csv列出所有交付文件角色、大小和SHA。各seed visible/queries/supervision/donor_provenance及training_statistics；独立isolated_evaluation/目录；接口、损失、构建和验证脚本均在本目录。本轮没有修改论文或原始实验。']
(OUT/'stage4b_dataset_build_report.md').write_text('\n\n'.join(report),encoding='utf-8')
rows=[]
for p in sorted(OUT.rglob('*')):
 if not p.is_file() or p.name=='dataset_manifest.csv' or '__pycache__' in p.parts:continue
 rel=str(p.relative_to(OUT));role='privileged_test_evaluation' if 'isolated_evaluation' in p.parts else 'visible_observations_and_metadata' if 'visible' in p.parts else 'visible_supervision_only' if 'supervision' in p.parts else 'donor_source_metadata' if 'donor_provenance' in p.parts else 'query_indices' if 'queries' in p.parts else 'protocol_code_or_audit'
 rows.append(dict(path=str(p),relative_path=rel,role=role,training_reader_access='forbidden' if role=='privileged_test_evaluation' else 'role-specific; see interface schema',bytes=p.stat().st_size,sha256=sha(p)))
csvwrite(OUT/'dataset_manifest.csv',rows);print(json.dumps(status,ensure_ascii=False),flush=True)

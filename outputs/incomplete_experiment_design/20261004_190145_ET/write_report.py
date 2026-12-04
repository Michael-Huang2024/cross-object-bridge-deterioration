from design_common import *
OUT=output_arg();cfg=read(OUT/'recommended_design_config.json');L=cfg['selected_history_months']
assert sha(OUT/'recommended_design_config.json')==(OUT/'recommended_design_config.sha256').read_text().strip()
assert not (OUT/'design_status.json').exists(),'Report already finalized; preserve this version'
checks=pd.read_csv(OUT/'scenario_checks.csv');causal=pd.read_csv(OUT/'seed101_causal_interface_checks.csv');lab=pd.read_csv(OUT/'label_availability.csv');don=pd.read_csv(OUT/'donor_availability.csv');win=pd.read_csv(OUT/'window_feasibility.csv');budget=pd.read_csv(OUT/'compute_budget.csv');sub=pd.read_csv(OUT/'variable_subset_summary.csv');over=pd.read_csv(OUT/'query_overlap.csv')
final=[]
for r in pd.read_csv(OUT/'protected_source_manifest.csv').to_dict('records'):
 h=sha(r['path']);final.append(dict(path=r['path'],before=r['sha256_before'],after=h,unchanged=h==r['sha256_before']))
csvwrite(OUT/'protected_source_final_checks.csv',final)
sources=[(ROOT/'src/run_tft.py','60-99;128-149;174-219','old 32-step window frame; three unknown reals; no label mask; MultiLoss RMSE; original training budget'),(ROOT/'src/run_configuration_confirmation.py','32-94','static configuration, hardcoded7500 windows and4500/1500/1500; train partition fit; no age input'),(Path(r'C:\Users\micha\AppData\Roaming\Python\Python314\site-packages\pytorch_forecasting\data\timeseries\_timeseries.py'),'96-146;296-301;1164-1165;1482;1520-1525','finite tensor check; missing timesteps does not permit NA; single weight column'),(Path(r'C:\Users\micha\AppData\Roaming\Python\Python314\site-packages\pytorch_forecasting\metrics\base_metrics\_base_metrics.py'),'324-344;875-908;914-949','MultiLoss shares y_actual[1] weight; stock horizon masking handles lengths; denominator is lengths, not independent observed target/horizon mask')]
csvwrite(OUT/'interface_source_evidence.csv',[dict(path=str(p),lines=lines,sha256=sha(p),finding=f) for p,lines,f in sources])
def table(df,cols):
 rows=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for _,r in df.iterrows():rows.append('| '+' | '.join(f'{r[c]:.5g}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
 return '\n'.join(rows)
latest=lab[lab.stage.isin(['recommended_development','formal_metadata_only'])];starve=latest[(latest.partition.isin(['train','validation']))&(latest.available_label_slots==0)]
core=latest[(latest.scenario=='D00')&(latest.partition=='train')&(latest.target=='Crebar')&(latest.horizon==1)]
needs=[]
for seed in SEEDS:
 plan=pd.read_csv(OUT/f'masks/seed_{seed}/D00_object_plans.csv');b=plan[plan.kind==1]
 noxyz=~b.measured_variables.str.contains('Csurf|Crebar|Damage');ab=b.measured_variables.str.contains('Deff|Jcl')
 needs.append(dict(seed=seed,B_objects=len(b),B_with_no_XYZ_measurement=int(noxyz.sum()),B_with_AB_self_input=int(ab.sum()),B_without_all_XYZ=int((~b.measured_variables.apply(lambda s:all(x in s.split('|') for x in CHANNELS[2:]))).sum()),different_subsets=plan.measured_variables.nunique(),two_variable_objects=int((plan.measured_count==2).sum()),three_variable_objects=int((plan.measured_count==3).sum())))
csvwrite(OUT/'core_population_summary.csv',needs)
status=dict(status='DESIGN_AND_MASK_PRECHECK_COMPLETED' if checks.passed.all() and causal.passed.all() and not len(starve) and all(r['unchanged'] for r in final) else 'COMPLETED_WITH_BLOCKING_FINDINGS',core_database='D00, one joint heterogeneous record collection per seed',conditions=7,primary_conditions=1,formal_seeds=SEEDS[1:],selected_history_months=L,precheck_mask_sets=42,scenario_checks=int(len(checks)),scenario_checks_pass=bool(checks.passed.all()),causal_seed101_checks=int(len(causal)),causal_checks_pass=bool(causal.passed.all()),protected_file_count=len(final),protected_files_unchanged=all(r['unchanged'] for r in final),formal_numeric_values_loaded=False,formal_target_distributions_reexamined=False,formal_training_packages_exported=False,trained_or_inferred=False,train_validation_target_horizon_zero_support_rows=starve.to_dict('records'),ready_for_stage4B_source_masking=bool(checks.passed.all() and causal.passed.all() and not len(starve) and all(r['unchanged'] for r in final)),training_ready=False,remaining_implementation_gates=['separate observed-feature and hidden evaluation storage; enforce permitted readers','implement/test target x horizon masked loss and training-only target normalization','implement independent age-aware causal TFT input adapter; fixed queries and donor cutoffs','verify zero-label batch handling and epoch metric denominator; old loss/loader cannot be reused unchanged'],limitations=['some B have no own XYZ labels; keep evaluation and share training across objects','zero donors retained; counts/staleness may differ between correct and wrong pools','annual per-object sampling aliases12-step season despite varied phases','full formal source reconstructed; model-month convention uncalibrated','prior Stage3 formal generator diagnostics already known; no preregistration claim','Damage old-age saturation retained across all720 months'])
write(OUT/'design_status.json',status)
evaluation=f'''# Evaluation and supervision protocol

## Three boundaries

1. **Visible history:** D00 records only final_observed values; no latent and no complete-noisy lookup outside the mask. {L} consecutive monthly grid rows ending at origin age a; origin-month observations are included. Targets are a+1,a+2,a+3 model months, never three next scheduled inspections. Grid gaps stay in place.
2. **Train/validation labels:** for each original B and each of9 target/horizon cells, include only an actual final_observed measurement. Missing targets have finite computational placeholders plus a separate boolean label mask; a placeholder is not supervision. Zero-label windows are counted, and excluded from the training/validation loss only, never from test queries. No complete noisy for training, interpolation, validation labels or checkpoint selection.
3. **Independent test truth:** a separate evaluator reads complete noisy for the fixed test queries, including unmeasured target channels. This is privileged synthetic offline evaluation, not observed field validation. Do not hand this source handle to a model, scaler or loader. Latent is excluded from the primary evaluation.

## Query identity and ages

Query key=(dataset_seed,original_object_id,origin_age,horizon,target). Targets remain all300 original B objects, with60 B per test partition. Keep a global query universe origin age={L}..717. A scenario is eligible when its full history grid and all3 future months are within the object's fixed record range. No eligibility filter uses observed counts, donor presence or y values. Its primary query set is identical across all methods. D00 has equal240-month records at1–240/241–480/481–720, so each object has240-L-2 eligible origins. Coverage outside the eligible range is reported as unavailable, not silently deleted.

All720 monthly rows remain in source/mask files. Cross-condition comparisons must use query_overlap.csv and additionally report the exact intersection of query keys. E01 versus D00 changes age composition; only the early-band objects have overlapping queries. Pooled errors on different ages cannot be a pure missingness effect. R00's broader age coverage and record length also preclude that interpretation. Do not remove late Damage records or replace the designated Crebar focus because Damage error is small.

## Normalization and loss recommendation (implementation choice)

Input scalers: per variable, unique actually visible training-partition object-month values, with a fixed shared scaler rule across three learned methods. Target center/scale: unique training B object-month target labels reachable by at least one eligible training window and final_observed, independently by target. Deduplicate overlapping-window labels for fitting. Standardize only with those statistics. No support is a blocking target, never filled from val/test. Constant scale: record constant target and use scale1.

For target j and horizon h, accumulate SSE_jh=sum(mask_jh*(prediction_jh-normalized_target_jh)^2) and N_jh=sum(mask_jh). Joint loss/validation criterion is equally weighted masked RMSE over3 targets and3 horizons: (1/9)sum_jh sqrt(SSE_jh/N_jh), where epoch-level support must be positive for all9 components. Do not count zero placeholders or use sequence length as denominator. In minibatches, absent components contribute no gradient; use observed-component accounting and an explicitly tested strategy to approximate the same fixed epoch objective without overweighting frequent targets. An all-empty batch is skipped. This exact denominator/gradient behavior must be validated before training; this round does not implement training loss. Checkpoint selection uses the observed-label-only epoch joint criterion; target-specific masked metrics also logged. Retain max100 epochs/patience10 and existing model hyperparameters as continuity defaults, not a new hyperparameter search.

Primary test summary remains Crebar pooled three monthly horizons RMSE in simulation units. Report all3 targets, each horizon, MAE as secondary; correct versus self and correct versus wrong, absolute and relative changes. Equal method queries and labels; no model-specific filtering. Describe five independent regenerated populations/seeds, not independent overlapping windows. Test cell is the cluster unit for any later paired uncertainty analysis; no statistical tests computed here.

## Four fair methods

- SELF_AVAILABLE: all own actually observed channels, masks, recency, age, original configuration. It is **not 3D-only** when own AB is measured.
- MATCHED_BASKET: identical own input + other9 same-cell objects' allowed observations. Reference can include B peers, but never query object's labels or future peer measurements.
- WRONG_PARTITION_SAFE: same input slots and9 potential donors from a fixed wrong cell in the same partition. Exclude peer with same original within-cell B slot to preserve4A+5B potential pool; map is a deterministic random cycle, no fixed points. Actual per-channel counts/ages need not match and are explicitly audited; no claim of strict availability-matched control. No mapping uses targets or similarity.
- PERSISTENCE_UNTRAINED: plan only; per target use last own observed value inside history; no own history uses the train observed-label mean for that target. No complete-noisy fallback. It has not been run this round.

All three learned methods should use the same planned tensor dimensions and backbone/init/budget; Self sets reference values/counts to0 and missing flags to1. Whether parameters are exactly identical must be checked when the new adapter is implemented, not asserted now. Wrong/Matched references use the same training-visible scaling rule. Original A0/A1/A2 checkpoints, inputs and results remain historical and untouched; R00 is a new protocol, not confirmation A1.
'''
(OUT/'evaluation_protocol.md').write_text(evaluation,encoding='utf-8')
interface=f'''# Minimum independent TFT interface adaptation

## Verified local source

See interface_source_evidence.csv for exact file paths, line ranges and SHA. Existing run_tft.window_frame assumes32 points, five XYZ history rows, complete3-target decoder, origin/31 and7500 windows. configured_datasets asserts4500/1500/1500, has no age-known feature and no arbitrary-variable masks. run_one uses stock MultiLoss([RMSE]*3), no target-by-horizon availability mask.

Installed pytorch-forecasting1.8.0 _timeseries.py:96–146 rejects NA/nonfinite values; allow_missing_timesteps handles missing rows rather than NA channels. MultiLoss at _base_metrics.py:324–344 passes the same y_actual[1] weight to each metric; stock MultiHorizonMetric at875–949 divides by sequence lengths and masks padding. It does not by itself establish correct9 independently missing label denominators. A shared weight or setting NaNs to0 is insufficient. Source inspected as text only; no project imports, model construction or prediction.

## Recommended minimum change, independent new code only

1. Keep original500 IDs, cell split/configuration and originalkind metadata. Construct new window IDs using seed/object/origin, not hardcoded7500. Source generation is not touched.
2. Encoder[{L},22]: normalized five own last-visible values, five actual-observation masks, five recency/{L}, five never-observed-in-this-window flags, age_months/720 and known schedule flag. Only forward carry within the window; if no prior sample, standardized value0, never flag1 and recency sentinel1. No backward fill/interpolation or use of a pre-window value. The sentinel is distinguished by never flag. Own channel identity is fixed by variable names, not compacted to a variable-length list.
3. Static original configuration: EnvironmentClass, CoverThickness, MaterialClass. Origin basket context20 features: five medians, five count/9, five median staleness/{L}, five channel-missing flags. All methods have these slots. No donor channel: value/count0, staleness sentinel1, missing1. Entire empty pool uses same own-input behavior; retain query.
4. Donor pool=other9 same-cell objects, last allowed observation per channel in[origin-L+1,origin], median across available donors. No future timestamps, no same-object source. Wrong pool uses same-partition fixed derangement; fewer actual sources and age differences are recorded as a limitation. Median need not synchronize donor ages; report staleness. Same model age is not real-world calendar synchronicity; this simulator has no commissioning-date calendar.
5. Known decoder features are age(a+h)/720 and scheduled indicator only. Age is a required actual predictor in encoder and decoder, not just saved metadata. Future realized random/block dropout, target visibility mask, label values and future reference never become predictor features. Known schedule is legitimate; unforeseen dropout is not. age/720 is a fixed design scale, fitted on no outcomes; retain original origin_time/scalers in old models.
6. Separate encoder covariates from target storage. Independent adapter or custom dataset/collate must transport finite feature tensors,9-element label masks, and separate target scale. Decoder target placeholders must not become covariates or fit scalers. Stock MultiLoss requires explicit target/horizon-aware masked metric adaptation; see evaluation_protocol.md. These changes are implementation necessities, not a new methodological contribution and not supervisor-specified hyperparameters.
7. Required tests before training: masked-label gradients/denominators including empty batches; train-only normalization including constant/unsupported targets; future/hidden perturbation invariance; age reaches actual model input; no decoder teacher-forcing leakage; window/query equality; donor identity/time/partition checks; model structure/init equality. Stage4A seed101 checks validate the standalone causal preprocessing concept only, not an adapted TFT implementation.

Scope: no model weights loaded, no forward passes, no loss optimization. Existing training code unmodified. New preprocessing prototype exports only pass/fail evidence, not numeric training tensors.
'''
(OUT/'model_interface_requirements.md').write_text(interface,encoding='utf-8')
requirements=[('共同数据库','D00同时分配年龄/间隔/点缺失/区段/2或3变量；每seed一个500对象数据库','record_type_summary.csv; masks/seed_*/D00_object_plans.csv'),('保留对象/原比较','保留所有原ID/cell/kind/config/划分；历史checkpoint与结果哈希保护','protected_source_final_checks.csv'),('不同年龄且全寿命覆盖','等长240月，1–240/241–480/481–720分组，720行保留','D00_object_plans.csv; D00.npz'),('不同频率和时间缺失','1/6/12间隔、分散相位、0/.2/.5点缺失、0或60月连续段','D00_scheduled_visits.csv.gz; mask_reason_summary.csv'),('真实不同变量组合','每对象固定2/3个任意五变量子集，不强制B有XYZ','variable_subset_summary.csv; core_population_summary.csv'),('年龄实际进入预测','未来独立适配的encoder/decoder均输入age/720；本轮只有预处理验证','model_interface_requirements.md; seed101_causal_interface_checks.csv'),('data-basket互补且无隐藏未来','其他9对象实际观测截至origin，逐变量中位数/计数/陈旧程度/回退','donor_availability.csv; evaluation_protocol.md'),('公平判断整合价值','自身可用、匹配、分区内错配，统一自身输入/年龄/窗口/标签/查询；持续值计划','evaluation_protocol.md'),('实现选择不冒充导师要求','60等候选窗口、masked loss、回退与9对象池属于推荐实现选择','candidate_design_config.json; design_decisions.csv'),('局限不改变研究问题','保留老龄Damage、年度季节混叠、重建来源；不修改模拟器或挑年龄','stage4a_design_report.md')]
csvwrite(OUT/'supervisor_requirements_traceability.csv',[dict(requirement=a,response=b,evidence=c) for a,b,c in requirements])
rows=['# 阶段4A：共同异质不完整数据库设计与可用性检查','',f'目录：`{OUT}`；源：`{SOURCE}`。','',
'## 1. 核心交付与范围','',
'核心是**D00：同一500对象总体内同时存在年龄、间隔、时间缺失和变量子集异质性**。不是把同质数据集并排列为主研究。五正式seed各自一套总体；101只作开发，不能合成一套“共同物理总体”。原A/B身份保留但新增测量协议不受原通道限制。本轮交付42套元数据/掩码（6seed×7条件），不含正式测量数值训练包。',
'最高优先级约束来自用户转述导师要求；本轮没有重新读取导师邮件原件，不声称附件邮件原文已经独立核对。逐条映射见supervisor_requirements_traceability.csv。原始实验保持冻结。','',
'## 2. 精简推荐条件','',table(pd.DataFrame(cfg['scenarios']),['id','purpose','comparison_type','age_rule','interval','point_probability','block_length','variable_rule']),
'D00为必须的核心；E01–E05仅为解释性单机制移除，R00为新接口长轨迹参考。E05改变测量数量和组合，不能解释成纯组合收益。原A1严格四A的AB参考保持历史身份；新增所有条件统一采用其他9对象的实际可用记录，R00不等于原A1。','',
'## 3. 共同数据库中具体对象提供什么','',
'每对象在同一720月轴保留240月记录：年龄范围按分区/kind平衡分配到1–240、241–480、481–720，完全由720/3确定；不是依据Damage饱和选段。频率1/6/12平衡分配；相位floor(U×interval)，计划规则(age−1)%interval=phase。点缺失概率0/.2/.5按对象平衡分配；一次缺失删除该次检测全部已测变量。半数对象一个60模型月缺失块，起点均匀选自record_start..record_end−59；另一半无块。2/3变量各半，从独立五通道排列取前k，故同样数量可有不同组合；不强制cell覆盖所有变量。',
'这些比例/年龄段/块长度都是合成压力测试选择，没有真实桥梁检测制度证据。分配在partition×原kind内独立平衡，各机制独立流；三分组余数保留而不伪称精确1/3。D00_object_plans.csv给出每对象具体年龄、间隔、相位、点缺失概率、块起点和变量；D00_scheduled_visits.csv.gz逐个计划月给出丢失原因及五变量最终可见标记；D00.npz保留所有720月独立布尔原因。没有互斥原因码。',
'年龄外、未计划、变量未测、随机丢失和块丢失可同时成立，各自分母见mask_reason_summary.csv；缺失原因数不能直接相加。点缺失分母是原本处于年龄范围且计划检测的访问，标量分母进一步乘该对象可测变量数；块损失按实际计划访问统计。','',table(pd.DataFrame(needs),['seed','B_objects','B_without_all_XYZ','B_with_no_XYZ_measurement','B_with_AB_self_input','different_subsets','two_variable_objects','three_variable_objects']),
'这些B仍是评价对象；没有XYZ可测的对象不能贡献自身XYZ监督，但可作为无目标标签的测试/输入对象，模型仅通过其他训练对象的有效标签学习。不能以完整源值补这些标签。','',
'## 4. 窗口推荐与可用性','',f'推荐新增统一历史**{L}个月**，预测未来**1/2/3模型月**。只比较seed101掩码覆盖候选5/24/36/60，无模型性能和目标分布选择。预先规则：取9个间隔×点缺失强度组中最差“可测变量至少2次历史观测比例”，选择达到最佳候选90%的最短窗口。实测：`{json.dumps(cfg["development_coverage_worst"])}`。这是可用性折中，不保证所有稀疏窗口有两次观测。',
'完整候选、0/1/≥2比例、访问次数、最近观测陈旧度、完全无历史、各目标步长标签数见development_window_strata.csv、window_feasibility.csv与label_availability.csv。年度观测在60月内计划约5次，但点/块损失可导致0或1次；增加窗口不能创造监督。年度观测的主要任务仍是稀疏历史→未来月度状态，而非未来3次年度检测。',
'历史包含origin月，目标从下一月起；保持月度网格，不删除压缩空月。主要查询要求完整历史网格及三目标月在固定记录年龄范围内，而不要求有观测。跨情景共享查询交集见query_overlap.csv。老龄段全部保留；年龄对照的分布变化必须单独说明。','',
'## 5. 稀疏监督与参考可用性','',table(core,['seed','candidate_windows','windows_any_valid_label','windows_no_valid_label','available_label_slots','unique_object_month_labels','objects_with_labels','cells_with_labels']),
'上表仅列核心训练Crebar H+1及任一标签窗口概况；完整三目标×三步×分区见label_availability.csv，重叠窗口计数与独立对象月计数分别给出。每个seed/条件的train、validation各9分量零支持条目数：'+str(len(starve))+'。计数非零仅证明可形成监督，不能证明预测效果、泛化能力或信息充足。年度高缺失与完全不测目标的对象监督尤其稀疏。',
table(don[(don.scenario=='D00')&(don.partition=='test')&(don.variable=='Crebar')],['seed','windows','matched_zero_fraction','wrong_zero_fraction','matched_count_mean','wrong_count_mean','matched_all_channels_empty_fraction','count_exact_match_fraction']),
'没有donor的测试窗口保留，同一目标/情景的所有方法使用相同查询。缺通道参考值标准化后0、count0、missing1；完全空池回到相同自身输入条件。错误参考固定同分区无固定点置换，匹配潜在池数9及4A+5B身份组成，但实际通道计数和陈旧度仍可能不同，表中如实给出；不能宣称严格可用性匹配，也不按目标相似性筛映射。','',
'## 6. 最小输入/损失适配及因果检查','',
'新增自身输入是五通道可用值+mask+距最后观测时间+窗口内从未观测标记，年龄age/720进入encoder和known decoder。自身含AB时不再称3D-only。参考只取同cell其他9对象在origin或以前且落在窗口的实际可见观测，按通道取每donor最新值再中位聚合，附count和陈旧程度。该池与原四A参考不同，必须标为新增协议；比较方法的自身信息相同。',
'需要独立TFT adapter与target×horizon masked loss，现有NaN处理、共享weight和序列长度分母不足。缺失标签的零只是计算占位，不参与监督、不用于scaler。验证选模只用可见标签；完整noisy的独立测试评价器不得回流到输入/训练/验证。具体分母、归一化与回退见evaluation_protocol.md、model_interface_requirements.md。',
f'seed101独立预处理原型执行{len(causal)}项检查，全部通过={bool(causal.passed.all())}：未来值/未来实际缺失/隐藏值扰动不改变特征，验证测试数值不改变训练输入scaler，同cell同分区/时间截止，以及空输入回退。没有加载模型或运行预测；不能据此声称TFT适配已经完成。','',
'## 7. 成本与执行顺序','',
f'每240月记录每B对象有240−{L}−2={238-L}个候选origin；每正式seed核心train/validation/test各180/60/60个B对象。R00每对象720−{L}−2={718-L}个origin。数量和仅输入张量内存下界见compute_budget.csv，不含梯度、激活、优化器或DataFrame开销。',
'核心D00仅需未来5seed×3个学习方法=15次训练；其余5解释性条件+1参考若全部执行，再90次，总105次。持续值方法35个seed×条件评价任务、无需训练。101仅接口开发、不合入正式结果。本轮实际训练/推理次数0。没有GPU测速，时长NOT AVAILABLE。',
'推荐保留全部合法月度origin，用索引和按批切片避免全部窗口复制。若之后资源不足，候选降采样规则为每对象每12月块按对象ID+块索引确定一个origin，年度内余数循环，所有方法共用；必须另行冻结并重新核对监督覆盖，不在本轮默认采用，也不按标签值/误差抽样。','',
'## 8. 问题、边界与阶段4B门槛','',
f'结构检查{len(checks)}项全部通过={bool(checks.passed.all())}；保护清单{len(final)}文件哈希未变={all(r["unchanged"] for r in final)}。正式数值未加载；只读身份/static与掩码计算，哈希扫描字节不是目标分布分析。推荐配置冻结在正式掩码生成之前，SHA见recommended_design_config.sha256。没有重抽更有利种子。',
'七条件均可构建，核心共同数据库具备进入阶段4B源测量遮蔽构建的设计条件；但尚不具备直接训练条件。4B需实现并验证隔离输入/监督/评价读取接口、标签mask和训练统计；后续训练前还须验证TFT适配、损失梯度/分母和年龄真实进入模型。',
'限制：部分对象无目标监督，部分查询无通道donor；年度对象固定相位使其自身季节变化混叠，群体相位分散不能消除；老龄Damage饱和保留；正式总体重建证据等级不变；模型月不是校准桥龄。阶段3已查看正式生成器长期诊断，此事实公开，不能称本设计在看任何正式数据前完成或externally preregistered。',
'停止于阶段4A：没有正式数值训练包、模型训练/推理、原代码/数据/论文修改。完整复现见README.md。']
(OUT/'stage4a_design_report.md').write_text('\n\n'.join(rows),encoding='utf-8')
csvwrite(OUT/'output_manifest_sha256.csv',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='output_manifest_sha256.csv' and '__pycache__' not in p.parts])
print(json.dumps(status,ensure_ascii=False),flush=True)

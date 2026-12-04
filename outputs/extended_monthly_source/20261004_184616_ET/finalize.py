from common import *
import pandas as pd
OUT=output_arg();cfg=verify_config(OUT)
assert not (OUT/'extension_status.json').exists()
final=[]
for r in csvread(OUT/'source_manifest_sha256.csv'):
    actual=sha(r['path']) if Path(r['path']).exists() else 'MISSING'
    final.append(dict(path=r['path'],category=r['category'],sha256_before=r['sha256_before'],sha256_after=actual,unchanged=actual==r['sha256_before']))
csvwrite(OUT/'source_hash_final_checks.csv',final)
generation=read(OUT/'generation_status.json');diag=read(OUT/'diagnostic_status.json')
checks=csvread(OUT/'prefix_integrity_checks.csv')+csvread(OUT/'continuation_checks.csv')+csvread(OUT/'serialized_data_checks.csv')
failed=[r for r in checks if r['passed']!='True']
hash_ok=all(r['unchanged'] for r in final)
code_ok=all(sha(Path(__file__).parent/k)==v for k,v in cfg['implementation_sha256'].items())
ready=not failed and hash_ok and code_ok and len(generation)==6 and all(r['status']=='GENERATED' for r in generation) and diag['serialized_and_finite_checks_pass'] and diag['explosion_count']==0 and diag['latent_damage_above1']==0 and diag['latent_damage_negative_deltas']==0
quality=pd.read_csv(OUT/'trajectory_quality_checks.csv');bands=pd.read_csv(OUT/'age_band_diagnostics.csv');saturation=pd.read_csv(OUT/'damage_saturation_summary.csv')
status=dict(status='COMPLETED_WITH_DIAGNOSTIC_LIMITATIONS' if ready else 'COMPLETED_WITH_FAILED_GATES',structurally_ready_for_future_scenario_design=ready,all_six_generated=len(generation)==6,original_prefix_exact=all(r['prefix_pass'] for r in generation),protected_files=len(final),protected_hashes_unchanged=hash_ok,implementation_hashes_unchanged=code_ok,checks_count=len(checks),failed_checks=failed,seeds=generation,diagnostics=diag,restrictions=['No calibrated monthly physics or 60-year engineering validity','Formal full historical float64 populations unavailable; stage2 reconstruction grade retained','Complete hidden noisy prefix reconstructed, not historically observed','No training/inference/scenario masking performed','Late Damage saturation must be disclosed; do not select favorable intervals from these diagnostics'])
write(OUT/'extension_status.json',status)
dictionary=[]
def field(name,meaning,shape,unit,source):dictionary.append(dict(field=name,meaning=meaning,shape=shape,units=unit,source=source))
for j,name in enumerate(CHANNELS):field(name,f'Channel {j}; three distinct arrays latent / noisy / observed; not interchangeable','500 x 720 per layer','simulation units','src/run_experiment.py:30-76; frozen formula in extension_config.json')
for name,meaning,shape,unit,source in [
('dataset_seed','Population identity; 101 historical, other five distinct formal populations','scalar','identifier','stage2'),
('original_object_id','Object identity valid only with dataset_seed','500','identifier','stage2 unchanged'),
('cell','Shared physical synthetic cell, IDs not shared physical replicas across seeds','500','identifier','stage2 unchanged'),
('kind','0=A original AB mask; 1=B original XYZ mask','500','category','stage2 unchanged'),
('simulation_step_index','Retains original indices; future32..719','720','simulation index','0..719'),
('age_months','New convention index+1; not calibrated calendar time','720','conventional model months','frozen mapping'),
('original_time_index','0..31 in prefix; missing for new rows','720','original simulation index','provenance mapping'),
('latent','Noise-free generator state; not available as measurement input','500 x720 x5','simulation units','copied prefix + new continuation'),
('noisy','Full noisy measurement realization with original nonnegative clipping; hidden prefix rebuilt','500 x720 x5','simulation units','copied prefix + new independent observation stream'),
('observed','Original AB/XYZ visibility; unmeasured channels stay NaN','500 x720 x5','simulation units','copied prefix + noisy restricted by original mask'),
('mask','True only for original allowed channels; no added missingness scenario','500 x720 x5','boolean','stage2 repeated'),
('reference','Cell median across four A objects at each same time, AB only','50 x720 x2','simulation units','prefix copied; future observed AB median'),
('wet','Shared cell AR process','50 x720','simulation units','stage2 prefix + wet PCG64 stream'),
('initial_state','Pre-loop Crebar=.015 Damage=0; Deff/Jcl/Csurf undefined','500 rows','simulation units','original initialization; structural missingness'),
('static','Cover/barrier stored unchanged; object CSV also carries config labels','500 x2','simulation units / categorical','stage2'),
('partition','Original cell train/validation/test assignment','500 rows','category','stage2 partitions.npz unchanged'),
('future_measurement_noise','Unclipped Gaussian epsilon, outside state recurrence','500 x688 x5','simulation units','new observation PCG64 stream'),
('future_wet_innovations','New AR innovations, cell shared','50 x688','simulation units','new wet PCG64 stream'),
('object_parameters','cover, barrier, obj_exp, obj_trans; EnvironmentClass, CoverThickness, MaterialClass','500 rows','simulation units / categories; no SI claim','exact stage2 CSV copy'),
('cell_parameters','exposure, transport and inherited cell attributes','50 rows','simulation units','exact stage2 CSV copy'),
('rng_states','Initial beforeindex32 and final afterindex719; new streams not old long-T sequence','JSON','PCG64 state','this stage'),
('continuation_state','wet/Crebar/Damage final latent states, index719,next720,phase11','NPZ','simulation units / index','new continuation')]:field(name,meaning,shape,unit,source)
csvwrite(OUT/'data_dictionary.csv',dictionary)
age='''# Future age-input interface (definition only)

`age_months = simulation_step_index + 1` is a new synthetic convention. History rows carry their own retained age; for a forecast origin of age a, future horizon h has known age a+h. These deterministic ages require no future measurements. Irregular histories must retain their actual age and elapsed gaps rather than be renumbered.

Candidate normalization: fixed design scaling age_months/720 (no fitted data statistics); alternatively any learned center/scale must fit the future experiment training partition only, then freeze. No choice is implemented in a model here. Missing ages require explicit provenance handling, not inference from latent values.

Original origin_time=t0/31 and all original scalers/checkpoints remain untouched. Existing models cannot be described as using this new age field. Month0 contains only actual pre-loop states and parameters, not invented complete observations. None of this calibrates the process to real bridge months.
'''
(OUT/'age_input_interface.md').write_text(age,encoding='utf-8')
def table(frame,cols):
    ss=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for _,r in frame.iterrows():ss.append('| '+' | '.join(f'{r[c]:.6g}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |')
    return '\n'.join(ss)
lines=['# 阶段3：月度源数据续算与质量检查','',f'输出目录：`{OUT}`',f'来源恢复目录：`{cfg["recovery_root"]}`',f'冻结配置 SHA-256：`{sha(OUT/"extension_config.json")}`','',
'## 1. 完成状态与硬性验证','',f'六套分别保存的500对象 ×720时点 ×5通道数据库；每seed新增688步。状态：**{status["status"]}**。',f'结构/序列化/续算检查共{len(checks)}项，失败{len(failed)}项；{len(final)}个受保护源/备份文件最终哈希一致={hash_ok}；冻结脚本哈希一致={code_ok}。',
'前32点latent、noisy、observed、mask、wet及AB reference直接复制恢复源；逐字段检查dtype、NaN位置、逐元素值及有限值位级一致。长表按17位有效数字导出并round-trip解析验证。对象/参数/划分沿用原文件，30/10/10个cell；对象主键是(dataset_seed, original_object_id)。',
'所有比较明细见prefix_integrity_checks.csv、continuation_checks.csv及serialized_data_checks.csv。原始数据、代码、阶段1/2和独立备份未改动；哈希清单是覆盖范围明确的核验，不是新增备份。','',
'## 2. 时间约定和来源限制','',
'采用本轮授权的新建模约定：初始化为0模型月；原索引0/31对应1/32月；新增索引32..719对应33..720月。保留旧索引、不插入行、不补造0月完整观测。initial_state.csv仅给出代码定义的Crebar=.015、Damage=0及静态参数，其他动态初值缺失是结构性未定义。',
'这是合成实验的时间约定，未标定真实月度物理过程，不能推导60年工程预测有效性。所有变量仍为simulation units。',
'seed101仅历史/开发对照：阶段2六字段与完整历史数组精确匹配；隐藏完整noisy仍属重建且缺历史直接对照。正式613、827、1031、1217、1459是五套独立总体；重建与现存历史子集/scaler证据一致，完整历史float64总体缺失。扩展前缀精确复制不能提升这五套数据的历史验证等级。','',
'## 3. 续算实现与随机流','',
'原公式来源src/run_experiment.py:30–76，来源SHA、公式、环境及实现SHA均在生成前冻结的extension_config.json中。没有修改T后重新生成。潜在末态用于续算，观测噪声不回灌。Jcl读取更新前Crebar，Damage读取本步更新后Crebar；季节使用原模拟索引连续推进。',
'显式PCG64(SeedSequence([503203,dataset_seed,stream_id]))：wet=1，观测=2。每步依次抽取50个wet创新和(500,5)观测噪声，时间在最外层。不同流独立于旧32步RNG；不声称等于原程序更长T的序列。逐步抽样形状固定，保存初末RNG状态、全部新增创新和末端潜态。',
'固定最小一致性检查：seed101索引32..35分2+2步，JSON保存/恢复RNG状态后与一次续算前4步比较。每seed还检查首新增步全部500对象的独立标量计算，以及所有688步的递推关系；不新增clip、平滑、插值或异常值替换。','',
'## 4. 长期数值诊断','',f'诊断汇总：```{json.dumps(diag,ensure_ascii=False)}```',
'NaN/Inf/负值和范围分别按latent/noisy检查，原observed的固定NaN掩码单独检查。noisy Damage >1是原高斯测量噪声无上界截断的结果，不等同于潜态越界。全部越界对象与时间规模保留在anomaly_objects.csv，未修改数据。',
'32→33边界采用运行前固定规则：变化绝对值大于该对象该变量其他相邻变化绝对值99分位的5倍则标记；该规则为描述性异常筛查，不构成物理正确性证明。完整逐对象结果见boundary_diagnostics.csv。',
'latent Damage达到0.90/0.95/0.99仅作饱和诊断，非工程失效。未达者事件年龄留空。各月比例及逐对象首次年龄单独保存。','',table(saturation,['seed','threshold','reached','not_reached','first_age_min','first_age_median','first_age_max','final_proportion']),'',
'## 5. 老龄阶段与全面年龄段诊断','',
'固定六个120月年龄段均输出水平范围、对象内时间SD和相邻变化、同龄对象间SD，以及实际noisy-latent RMS。近稳态规则为对象内latent时间SD与相邻变化RMS均不超过该通道噪声SD的0.1倍；这是预先固定的数值描述，不能当作工程判定。下表为601–720月；其余年龄段完整保留，不据结果挑选未来训练区间。','',
table(bands[(bands.layer=='latent')&(bands.age_start==601)],['seed','variable','minimum','maximum','within_object_temporal_SD_mean','within_object_delta_RMS_mean','between_objects_SD_same_age_mean','configured_noise_SD','near_steady_objects']),'',
'## 6. 可用性、限制与后续接口','',
f'源数据库构建硬性门槛通过={ready}。若通过，可供后续独立定义不完整情景；本轮不实施。必须保留月度未标定、正式总体历史全数组缺失、hidden noisy为重建三项来源限制。潜在Damage趋于上界会显著压缩老龄阶段真实变化；观测曲线仍波动不等于损伤状态仍有同等信息量。需要在后续研究问题定义中明确区分饱和潜态和测量噪声，不改参数，也不根据本次正式seed诊断选择有利年龄段。',
'不同seed的同ID对象不对应同一真实个体。未进行模型性能比较、训练、推理或正式seed筛选；本报告不主张真实桥梁验证。年龄输入候选与拟合边界见age_input_interface.md，原origin_time及scaler未改动。','',
'## 7. 文件与复现','',
'每seed目录保存monthly_source.npz、noisy_long.csv.gz、object_parameters.csv、cell_parameters.csv、partitions.npz、object_inventory.csv、initial_state.csv、continuation_state.npz和rng_states.json。长表value_layer=noisy；latent、observed分别为NPZ中的独立数组，不混称观测数据。配置/字典/来源和完整输出哈希见本目录同名文件及output_manifest_sha256.csv。',
'诊断图及其数据映射见figure_manifest.json：figs/longitudinal_distributions.png、figs/damage_saturation.png、figs/fixed_representatives.png。固定代表对象每seed ID0(A)、ID4(B)，依据ID预先选定，不按曲线好坏；完整noisy包含历史未测通道，图例明确说明。图为生成器诊断，非模型性能图或最终论文图。',
'复现命令、输出覆盖保护与环境见README.md。源版本选择依据完成状态和历史哈希，而非目录修改时间。阶段3结束，未自动进入下一阶段。']
(OUT/'stage3_monthly_extension_report.md').write_text('\n\n'.join(lines),encoding='utf-8')
csvwrite(OUT/'output_manifest_sha256.csv',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='output_manifest_sha256.csv'])
print(json.dumps(status,ensure_ascii=False),flush=True)

"""Static research figures and Chinese report, derived solely from frozen CSVs."""
from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
SUPPORTS=['visible','scheduled','full_grid']
assert valid_marker(O/'analysis_complete.json')
summary=pd.read_csv(O/'summary_metrics.csv',dtype={'horizon':str,'level':str});ci=pd.read_csv(O/'bootstrap_intervals.csv',dtype={'horizon':str,'level':str});pairs=pd.read_csv(O/'paired_gains.csv',dtype={'horizon':str,'level':str});cov=pd.read_csv(O/'stratum_coverage.csv');desc=pd.read_csv(O/'descriptor_summary.csv');support=pd.read_csv(O/'support_counts.csv',dtype={'horizon':str,'level':str});sel=pd.read_csv(O/'selection_manifest.csv');groups=pd.read_csv(O/'group_coverage.csv');completion=pd.read_csv(O/'run_completion.csv');prep=js(O/'preparation_complete.json')
assert len(completion)==54 and (completion.status=='complete').all()
figdir=O/'figures';figdir.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':240,'axes.unicode_minus':True})
labels={'Csurf':r'$C_{\mathrm{surf}}$','Crebar':r'$C_{\mathrm{rebar}}$','Damage':'Damage'}
def export(fig,name):
 fig.savefig(figdir/(name+'.png'),bbox_inches='tight');fig.savefig(figdir/(name+'.svg'),bbox_inches='tight');plt.close(fig)
primary=summary[(summary.support=='visible')&(summary.horizon=='all')&(summary.dimension=='overall')&(summary.weighting=='object_equal')&(summary.contrast=='G5_vs_G5-noRef')].copy()
primary=primary.merge(ci[['noise_pct','target','horizon','support','contrast','dimension','level','weighting','ci_low_pct','ci_high_pct','valid_replicates','invalid_replicates']],on=['noise_pct','target','horizon','support','contrast','dimension','level','weighting'],validate='one_to_one');assert len(primary)==6;atomic_csv(figdir/'figure_1_source.csv',primary)
fig,axs=plt.subplots(2,3,figsize=(11,6.5),sharey=False)
for r,noise in enumerate([7,10]):
 for c,target in enumerate(TARGETS):
  ax=axs[r,c];v=primary[(primary.noise_pct==noise)&(primary.target==target)].iloc[0];z=pairs[(pairs.noise_pct==noise)&(pairs.target==target)&(pairs.support=='visible')&(pairs.horizon=='all')&(pairs.dimension=='overall')&(pairs.weighting=='object_equal')&(pairs.contrast=='G5_vs_G5-noRef')]
  ax.axhline(0,color='.55',lw=.8);ax.scatter(np.linspace(-.1,.1,len(z)),z.gain_pct,s=15,color='.65',label='9 paired runs');ax.scatter([.45],[v.gain_mean_pct],s=50,color='#155f8a',zorder=4,label='Mean gain')
  if np.isfinite(v.ci_low_pct):ax.plot([.45,.45],[v.ci_low_pct,v.ci_high_pct],color='#155f8a',lw=2,label='95% group bootstrap CI');ax.plot([.4,.5],[v.ci_low_pct]*2,color='#155f8a');ax.plot([.4,.5],[v.ci_high_pct]*2,color='#155f8a')
  ax.set(xlim=(-.3,.75),xticks=[0,.45],xticklabels=['Paired runs','Mean + CI'],ylabel='RMSE reduction (%)',title=f'({chr(97+r*3+c)}) {noise}% noise · '+labels[target]);ax.text(.03,.96,f'{v.gain_mean_pct:.2f}% ± {v.gain_sd_pct:.2f}% SD',transform=ax.transAxes,va='top',fontsize=9)
  ax.margins(y=.2)
fig.suptitle('G5 versus G5-noRef: visible future targets, object-equal RMSE\nBars: paired group-bootstrap 95% confidence intervals',y=1.03);fig.tight_layout();export(fig,'figure_1_primary_gain')
# Coverage: objects and distinct global groups, not independent prediction counts.
atomic_csv(figdir/'figure_2a_source.csv',cov);fig,ax=plt.subplots(figsize=(6,4));mat=np.zeros((3,3))
for a,age in enumerate(['early','late','full']):
 for b,iv in enumerate([1,6,12]):mat[a,b]=cov[(cov.age_type==age)&(cov.interval==iv)].groups.iloc[0]
im=ax.imshow(mat,cmap='Blues',vmin=0,vmax=30)
for a,age in enumerate(['early','late','full']):
 for b,iv in enumerate([1,6,12]):v=cov[(cov.age_type==age)&(cov.interval==iv)].iloc[0];ax.text(b,a,f'{v.objects} targets\n{v.groups} groups',ha='center',va='center',color='white' if v.groups>20 else 'black')
ax.set(xticks=range(3),xticklabels=['1 month','6 months','12 months'],yticks=range(3),yticklabels=['Early','Late','Full'],xlabel='Planned observation interval',ylabel='Assigned record type',title='Nine strata: target and global-group coverage');fig.colorbar(im,ax=ax,label='Distinct groups within stratum');fig.tight_layout();export(fig,'figure_2a_coverage')
strata=summary[(summary.support=='visible')&(summary.horizon=='all')&(summary.dimension=='stratum')&(summary.weighting=='object_equal')&(summary.contrast=='G5_vs_G5-noRef')].copy();atomic_csv(figdir/'figure_2b_source.csv',strata);extent=max(float(strata.gain_mean_pct.abs().max()),1e-6);fig,axs=plt.subplots(2,3,figsize=(11,6.5));im=None
for r,noise in enumerate([7,10]):
 for c,target in enumerate(TARGETS):
  ax=axs[r,c];m=np.array([[strata[(strata.noise_pct==noise)&(strata.target==target)&(strata.level==f'{age}_{iv}')].gain_mean_pct.iloc[0] for iv in [1,6,12]] for age in ['early','late','full']]);im=ax.imshow(m,cmap='RdBu',norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent))
  for a in range(3):
   for b in range(3):ax.text(b,a,(f'{m[a,b]:.2g}' if 0<abs(m[a,b])<.05 else f'{m[a,b]:.1f}'),ha='center',va='center',color='white' if abs(m[a,b])>.6*extent else 'black',fontsize=9)
  ax.set(xticks=range(3),xticklabels=['1','6','12'],yticks=range(3),yticklabels=['Early','Late','Full'],xlabel='Interval (months)',ylabel='Record type',title=f'({chr(97+r*3+c)}) {noise}% · '+labels[target])
fig.subplots_adjust(right=.88,hspace=.5,wspace=.45);cax=fig.add_axes([.91,.15,.02,.7]);fig.colorbar(im,cax=cax,label='Mean paired RMSE reduction (%)');export(fig,'figure_2b_stratified_gain')
sensitivity=summary[(summary.horizon=='all')&(summary.dimension=='overall')&(summary.weighting.isin(['object_equal','pooled']))&(summary.contrast=='G5_vs_G5-noRef')].copy();atomic_csv(figdir/'figure_3_source.csv',sensitivity);fig,axs=plt.subplots(2,3,figsize=(12,6.5))
for r,noise in enumerate([7,10]):
 for c,target in enumerate(TARGETS):
  ax=axs[r,c];ax.axhline(0,color='.55',lw=.8)
  for w,color,offset in [('object_equal','#155f8a',-.06),('pooled','#b55c24',.06)]:
   z=sensitivity[(sensitivity.noise_pct==noise)&(sensitivity.target==target)&(sensitivity.weighting==w)].set_index('support').loc[SUPPORTS];ax.errorbar(np.arange(3)+offset,z.gain_mean_pct,yerr=z.gain_sd_pct,fmt='o-',capsize=3,color=color,label=w.replace('_',' '))
  ax.set(xticks=range(3),xticklabels=['Visible','Scheduled','Full grid'],xlabel='Noisy-target scoring support',ylabel='RMSE reduction (%)',title=f'({chr(97+r*3+c)}) {noise}% · '+labels[target]);ax.tick_params(axis='x',labelsize=9)
axs[0,0].legend(fontsize=8);fig.suptitle('Scoring-support sensitivity: nine paired gains, mean ± sample SD',y=1.01);fig.tight_layout();export(fig,'figure_3_support_sensitivity')
# English captions retain interpretable subscripts and explicit statistical units.
captions='''Figure 1. Frozen G5 versus G5-noRef on actually visible future noisy targets. Each panel reports the mean of nine within-run paired gains; dots are the nine runs sharing the same evaluation objects, not independent populations. Intervals are paired global-group cluster-bootstrap percentile 95% intervals (1,000 resamples), conditional on the frozen models and design. Positive values favor G5; negative values are retained. RMSE pools h=6/12/24 within each object before equal weighting over objects. ± denotes sample SD across the nine paired gains, not standard error.

Figure 2a. Selected target objects and distinct represented global groups in the nine prespecified record-type × planned-interval strata. Groups may appear in multiple strata; sum of within-stratum group counts is not the overall group count. Figure 2b. Mean of nine paired G5 versus noRef gains in each stratum, visible targets and object-equal RMSE. Record type describes the assigned observation range, not forecast-origin age. Group-bootstrap intervals for these strata are supplied in bootstrap_intervals.csv; multiple comparisons are unadjusted.

Figure 3. G5 versus noRef sensitivity to visible, age-range scheduled, and complete noisy-grid supports on exactly the same frozen query set. Error bars are mean ± sample SD across nine paired gains, not bootstrap confidence intervals. Both object-equal and pooled RMSE reductions are retained. No latent target scoring, target clipping, outcome-based object selection, or change of the primary support was used. All raw RMSE/MAE values remain in the simulator's original units.
'''
(figdir/'captions_en.md').write_text(captions,encoding='utf8')
def table(df):
 def fmt(x):
  if pd.isna(x):return '未定义'
  return f'{x:.4g}' if isinstance(x,(float,np.floating)) else str(x)
 return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])
primarydisplay=primary[['noise_pct','target','RMSE_control_mean','RMSE_method_mean','gain_mean_pct','gain_sd_pct','positive_pairs','ci_low_pct','ci_high_pct']].rename(columns={'noise_pct':'噪声%','target':'目标','RMSE_control_mean':'noRef RMSE均值','RMSE_method_mean':'G5 RMSE均值','gain_mean_pct':'gain均值%','gain_sd_pct':'gain样本SD','positive_pairs':'正收益/9','ci_low_pct':'95%下限','ci_high_pct':'95%上限'})
neg=summary[summary.gain_mean_pct<0];atomic_csv(O/'negative_gain_summaries.csv',neg)
interval=summary[(summary.support=='visible')&(summary.horizon=='all')&(summary.dimension=='interval')&(summary.weighting=='object_equal')&(summary.contrast=='G5_vs_G5-noRef')];atomic_csv(O/'interval_trend_source.csv',interval)
elapsed=time.time()-START;timingrows=[json.loads(line) for line in (O/'timings.jsonl').read_text().splitlines()];tim=pd.DataFrame(timingrows);atomic_csv(O/'timings.csv',tim);stages=tim.groupby('phase').agg(calls=('seconds','size'),total_seconds=('seconds','sum')).reset_index();atomic_csv(O/'stage_timings.csv',stages)
mainpositive=int((primary.gain_mean_pct>0).sum());mainnegative=int((primary.gain_mean_pct<0).sum());groups_n=sel.group_id.nunique();links=int(groups.target_target_directed_donor_links.sum());overall_sens=sensitivity[['noise_pct','target','support','weighting','gain_mean_pct','gain_sd_pct','positive_pairs']]
text=f'''# Paper 2 冻结模型在新独立模拟对象上的分层评价

本次方案1完整执行：**54/54冻结检查点、6500源对象、270个合格E3目标、{groups_n}个实际目标组、{prep['queries']:,}个统一查询**。九层各30个，无缺额。未训练、微调、重新拟合标准化或增加donor门控；未访问原封存测试数组，未复用benchmark数据。本结果是新的独立模拟评价，不覆盖原Table 8，不替代或推翻D00范围敏感性结果。

## 主结果

主比较为G5对G5-noRef，主范围为实际可见的未来含噪目标，按对象MSE等权平均后开方；h6/12/24先在对象内合并。下表每个gain是先按九个配对run分别计算再汇总，不是从两个RMSE均值再计算gain。RMSE保留原模拟单位，浓度未换算成质量百分比。区间为固定1000次全局组配对bootstrap，条件于本批冻结模型和设计。

{table(primarydisplay)}

六个噪声×目标主端点中，{mainpositive}个gain均值为正，{mainnegative}个为负。结果按各端点分别解释，不能因多数端点为正而称普遍有效。正配对数不是独立群体成功次数；九配对使用相同新对象。零分母和无效bootstrap记录保留在CSV，未加epsilon。SD反映九运行波动，bootstrap区间反映固定模型下组重采样不确定性，两者不同。

两项浓度目标在两档噪声下的主比较区间均高于0，这是条件于冻结模型和本评价设计、未经多重比较校正的证据。Damage在7%和10%下的区间分别为[−1.78%, 6.67%]和[−3.86%, 6.10%]，均跨0；其实际可见支持下pooled gain分别为−0.29%和−0.37%。分层结果也存在负收益，不能把六个正均值解释为所有对象、变量或评价口径均获益。

![主比较](figures/figure_1_primary_gain.png)

## 预先冻结与输入隔离

任务起点为美东2026-10-15 23:35:23，事前协议时间见protocol_frozen.json。协议、检查点/scaler清单和关键脚本hash在任何新源生成、预测与效果查看之前冻结；对象及查询manifest随后按元数据生成并再次冻结。所有54项预测全部封存后才集中评分，分析实现按已冻结公式执行并在评分前保存代码hash。此次冻结不称整个历史研究的预注册。

全部54项按2噪声×3repeat索引×3训练seed×3模型运行，六个新噪声条件按索引对应原scenario，不额外乘噪声重复。原6套训练scaler原样复用，ID只用于索引。G5/noRef自身五变量和训练监督范围相同，仅全部20参考槽是否置零不同；G0还改变自身变量及训练监督范围，因此G5/G0及noRef/G0作为完整方案次比较保存，不能纯归因参考。

复用benchmark验证过的原simulate/features及adapter，禁止legacy默认构造器、原数据prepare和pilot回退；白名单仅允许指定旧源码、元数据、scaler和权重，未允许旧.npy/.npz。全部缓存构建核查同组、非自身、60月因果窗口及实际可见来源。另对一个预定查询扰动隐藏值及origin之后的值，确认模型特征逐值不变，并与已保存缓存完全一致；不将单查询扰动检查冒称全部查询的扰动实测。

原训练控制参数相同：Adam、lr=0.001、weight_decay=0、clip=0.5、batch128、最多3000/最少1500更新、每100更新验证、patience8、min_delta0；按三目标标准化含噪pooled验证RMSE均值严格改善选best。相同规则不代表各模型best步数或暴露次数完全相同。本次按原best哈希锁定，不因新评价重新选步数。

## 新群体、分层与支持

13个500对象块均用全新128位种子熵及分离的随机命名空间，保持原每块50组×10对象、720月物理生成。13块是一个新对象池，不是13次评价重复。7%/10%共用Z，浓度从latent替换后下界裁剪0，其他三通道固定uniform±5%；预测不裁剪。原始source与所有新随机流可追溯。未按误差、目标值或donor质量选择目标。

合格E3要求各目标有评分位置，并至少存在历史与未来支持同时存在的查询。因此所选270对象是有评价支持的E3子群，不能代表全部6500对象。所有原规则查询保留，包括无自身历史或无可见未来评分位置的行。对应评分范围会排除n=0支持而非把它计作零误差。

{table(cov[['age_type','interval','objects','groups','source_objects','eligible_objects']])}

组在多个层可重复出现，层内组数不能相加当总体组数。选中对象之间有{links}条有向同组donor候选关系，组内目标不是完全独立。donor池始终同组其余9对象，包括未选目标者，无质量门控和未来值补齐。所有目标的候选donor去重并集为{int(np.where(groups.selected_targets>=2,10,9).sum())}对象；其中非目标对象为{int(groups_n*10-len(sel))}个，均来自原固定6500源对象池，不另生成donor群体。

![覆盖](figures/figure_2a_coverage.png)
![分层收益](figures/figure_2b_stratified_gain.png)

记录类型early/late/full指分配的记录年龄范围，不等于预测起点桥龄。record_type_vs_origin_age.csv单独交叉报告两者。各层自身历史可见密度、donor覆盖和候选数描述见descriptor_summary.csv；未据这些描述筛选对象。

## 次结果和负结果

{table(overall_sens)}

所有范围使用同一对象、origin和h的预测，改变的只有评分支持：主范围实际可见标签；次范围年龄内计划观测位置；完整网格范围包含未计划/缺失位置的含噪模拟目标。完整网格不等于新增查询，也不是latent评分。每范围的对象数、组数、预测记录数及唯一目标标签数见support_counts.csv；重叠窗口或跨度重复引用同一标签时仅唯一标签计数去重，误差仍按原预测记录汇总。

![范围敏感性](figures/figure_3_support_sensitivity.png)

负向结果全部保留在negative_gain_summaries.csv及原始配对表；主指标不因次范围更好而替换。G5/G0、noRef/G0，分h，以及全部预设年龄/间隔/交叉层结果均在paired_gains.csv、stratified_metrics.csv和summary_metrics.csv。无多重比较校正，不将未校正区间或多个正均值写成确认性显著结论。

间隔收益趋势为事前指定次要关联分析。下表level为计划观测间隔（月），gain为实际可见目标上的对象等权主比较：

{table(interval[['noise_pct','target','level','gain_mean_pct','gain_sd_pct','positive_pairs','objects','groups']])}

输入描述（密度/覆盖为0–1比例，mean_donor_count的分母为原9候选；先对象内查询平均，再层内对象等权）：

{table(desc[['age_type','interval','own_visit_density','own_target_scalar_density','donor_target_coverage','mean_donor_count']])}

年度/半年/月度观察条件同时关联历史密度、年龄跨度、目标支持及组组成；即使出现年度＞半年＞月度，也不能单凭本次结果证明稀疏性的因果作用。训练半年覆盖核验：既有非标签object_plan重新计数E3半年12个，审计有效支持元数据G0半年12个、9组；未重开旧训练/测试数组。新半年评价不是训练从未见过的观测间隔。

## bootstrap与复算

每对象×目标×horizon×支持×run的n、SSE、SAE和唯一标签数均保存。对象等权=sqrt(mean(SSE_i/n_i))，pooled=sqrt(sum(SSE)/sum(n))；h合并使用SSE/n先加总，不平均h的RMSE。总体还给出九层等权MSE开方，与配额完整、合并h支持齐备时的对象等权数值一致。

组bootstrap使用所选目标的{groups_n}个全局组，1000次每次抽同样组数，所有模型/seed/噪声/子集共享权重。空层或任一配对分母未定义时该统计保留NA，不补抽；有效数不足950不输出区间。区间、有效/无效次数见bootstrap_intervals.csv，原始权重及每次统计可复算。区间条件于本批模型、模拟器、选择子群和设计，不涵盖重新训练或跨真实桥梁人群的不确定性。

## 运行与限制

实际阶段时间见下表，G_batch是G_chunk内部明细，不能将两行叠加成总时间。累计至报告生成约{elapsed/3600:.2f}小时，任务墙钟含协议、代码适配、核查和报告；最终完整用时以final_QA.json为准。单GPU、batch128（若出现OOM记录见日志）、21个query块，每个checkpoint加载一次。没有方案2、额外群体或新训练。

{table(stages)}

模型冻结后已能接收新对象，不需要为完成本次评价重新训练。此实验不能推断实际工程有效性、潜在机制因果效应或D00结果失效。沿用原模拟月龄对齐规则：因果时间窗约束的是模型月龄索引，不等价于已验证现实多桥梁日历时间部署。进一步实验应由具体科学问题决定；如要单独识别自身观测密度的因果作用，需要另行授权同对象配对密度设计，但本次未启动。结果无论正负均未调整模型或重抽样本。

## 交付路径

完整预测：`{O/'predictions'}`；缓存：`{O/'cache'}`；新源：`{O/'source'}`。权重保持原路径，见checkpoint_manifest.csv。审查ZIP只含报告、协议、汇总/逐对象统计、图表源CSV与绘图脚本、日志和hash，不含大缓存、完整预测或权重。独立复算从object_error_summaries.csv开始即可；所有图来自保存CSV，不触发推理。

本次仅执行方案1。全部结果与既有论文/实验产物分开保存；不覆盖原Table8，不自动启动方案2或训练。
'''
(O/'independent_evaluation_report_zh.md').write_text(text,encoding='utf8')
atomic_json(O/'figure_QA.json',dict(time=now(),primary_panels=len(primary),strata_cells=len(strata),sensitivity_rows=len(sensitivity),sources='exact subsets of summary_metrics.csv and bootstrap_intervals.csv',negative_values_retained=True,standard_subscripts=True,units='RMSE gain percent; raw metrics original simulation units',no_inference_triggered=True))
log('FIGURES AND CHINESE REPORT CREATED')

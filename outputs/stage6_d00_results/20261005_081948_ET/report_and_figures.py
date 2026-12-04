from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import fitz
def frame(name):return pd.read_csv(OUT/name,dtype={'horizon':str,'group':str})
def table(df,columns):
 def fmt(v):
  if pd.isna(v):return 'NA'
  return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)
 return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(fmt(r[c]) for c in columns)+' |' for _,r in df.iterrows()])
def main():
 assert read(OUT/'analysis_status.json')['completed']
 m=frame('main_metrics.csv');p=frame('paired_improvements.csv');ag=frame('aggregate_improvements.csv');sp=frame('subgroup_paired_improvements.csv');sag=frame('subgroup_aggregate_improvements.csv');arms=frame('arm_summary.csv');support=frame('subgroup_support.csv');donor=frame('donor_availability_summary.csv');sat=frame('existing_damage_saturation_summary.csv')
 figdir=OUT/'figs';figdir.mkdir(exist_ok=True);plotdata=OUT/'figure_data';plotdata.mkdir(exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 palette={'self_only':'#666666','matched_basket':'#0072B2','wrong_basket':'#D55E00'};markers=['o','s','^','D','v'];offset=np.linspace(-.14,.14,5)
 captions=[];qa=[]
 def finish(fig,name,caption):
  fig.savefig(figdir/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white');fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
  doc=fitz.open(figdir/(name+'.pdf'));assert len(doc)==1 and len(doc[0].get_text())>100
  doc[0].get_pixmap(matrix=fitz.Matrix(1.2,1.2)).save(figdir/(name+'_pdf_preview.png'))
  qa.append(dict(figure=name,pdf_pages=len(doc),pdf_width_points=doc[0].rect.width,pdf_height_points=doc[0].rect.height,pdf_text_characters=len(doc[0].get_text()),png_exists=True,vector_pdf=True));doc.close();captions.append('**'+name+'**. '+caption)
 overall=p[(p.metric=='RMSE')&(p.horizon=='pooled')];overall.to_csv(plotdata/'figure1_overall_points.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(10.5,4.7),sharey=True)
 for ax,contrast,title,color in zip(axs,['matched_vs_self','matched_vs_wrong'],['Matched vs self-only','Matched vs wrong basket'],['#0072B2','#D55E00']):
  for j,target in enumerate(TARGETS):
   z=overall[(overall.target==target)&(overall.contrast==contrast)].set_index('seed')
   for k,seed in enumerate(SEEDS):ax.scatter(j+offset[k],z.loc[seed,'improvement_percent'],marker=markers[k],s=45,color=color,alpha=.8)
   ax.plot([j-.19,j+.19],[z.improvement_percent.mean()]*2,color='black',lw=2.2)
  ax.axhline(0,color='#555555',lw=.8);ax.set_xticks(range(3),TARGETS);ax.set_title(title);ax.grid(axis='y',alpha=.15);ax.set_xlabel('Prediction target')
 axs[0].set_ylabel('Pooled three-step RMSE reduction (%)')
 handles=[Line2D([],[],marker=markers[k],ls='',color='#555555',label=str(s),markersize=6) for k,s in enumerate(SEEDS)]+[Line2D([],[],color='black',lw=2,label='Five-seed mean')]
 fig.legend(handles=handles,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.01));fig.subplots_adjust(bottom=.22,wspace=.12)
 finish(fig,'figure1_overall_improvement','Pooled three-step RMSE reductions for matched basket versus self-only and wrong basket. Symbols show all five dataset seeds; black horizontal segments show the arithmetic mean of seed-level percentage reductions. Positive values favor matched basket. All negative values are retained. No confidence intervals or significance tests are shown.')
 hdata=arms[(arms.metric=='RMSE')&(arms.horizon!='pooled')];hdata.to_csv(plotdata/'figure2_horizon_seed_summary.csv',index=False)
 m[m.horizon!='pooled'].to_csv(plotdata/'figure2_horizon_seed_metrics.csv',index=False)
 fig,axs=plt.subplots(1,3,figsize=(12,4.4))
 for ax,target in zip(axs,TARGETS):
  for method in METHODS:
   d=hdata[(hdata.target==target)&(hdata.method==method)].copy();d['h']=d.horizon.astype(int);d=d.sort_values('h')
   ax.errorbar(d.h,d.mean_error,yerr=d.sample_SD,marker='o',color=palette[method],label=method.replace('_',' '),lw=1.5,capsize=3)
  ax.set_title(target);ax.set_xticks([1,2,3],['H+1','H+2','H+3']);ax.set_xlabel('Forecast horizon (model months)');ax.set_ylabel('RMSE (simulation units)');ax.grid(axis='y',alpha=.15)
 fig.legend(handles=axs[0].get_legend_handles_labels()[0],labels=axs[0].get_legend_handles_labels()[1],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.01));fig.subplots_adjust(bottom=.23,wspace=.36)
 finish(fig,'figure2_horizon_rmse','Horizon-specific RMSE for self-only, matched basket and wrong basket. Each point is the unweighted arithmetic mean of five seed-specific RMSEs; error bars are sample standard deviations across seeds (ddof=1), not confidence intervals. Panels have separate vertical scales in simulation units. H+1, H+2 and H+3 denote one, two and three synthetic model months ahead.')
 age=sp[(sp.dimension=='assigned_age_band')&(sp.metric=='RMSE')&(sp.horizon=='pooled')&(sp.contrast=='matched_vs_self')];age.to_csv(plotdata/'figure3_age_seed_points.csv',index=False)
 fig,axs=plt.subplots(1,3,figsize=(12,4.7),sharey=True)
 for ax,target in zip(axs,TARGETS):
  for j,group in enumerate(GROUPS['assigned_age_band']):
   z=age[(age.target==target)&(age.group==group)].set_index('seed');valid=z.improvement_percent.dropna()
   for k,seed in enumerate(SEEDS):
    v=z.loc[seed,'improvement_percent']
    if np.isfinite(v):ax.scatter(j+offset[k],v,color=palette['matched_basket'],marker=markers[k],s=38,alpha=.85)
   if len(valid):ax.plot([j-.19,j+.19],[valid.mean()]*2,color='black',lw=2)
   ax.text(j,.98,f'n={len(valid)} seeds',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
  ax.axhline(0,color='#555555',lw=.8);ax.set_title(target);ax.set_xticks(range(3),GROUPS['assigned_age_band']);ax.set_xlabel('Assigned object record band (model months)');ax.grid(axis='y',alpha=.15);ax.margins(y=.18)
 axs[0].set_ylabel('Pooled RMSE reduction: matched vs self (%)');fig.legend(handles=handles,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.01));fig.subplots_adjust(bottom=.23,wspace=.1)
 finish(fig,'figure3_assigned_age_improvement','Exploratory post-test analysis of matched-versus-self pooled RMSE reduction by the object’s pre-existing assigned record age band (1–240, 241–480 or 481–720 model months). Symbols show every supported seed; black segments indicate their arithmetic mean, and n indicates the number of seeds with defined percentage reductions. Groups are assigned to objects, not selected from favorable forecast ages. Actual forecast-origin age ranges and sample counts are supplied in subgroup_support.csv. No causal age effect or statistical significance is inferred.')
 (OUT/'figure_captions_en.md').write_text('\n\n'.join(captions)+'\n',encoding='utf-8');save('figure_checks.csv',qa)
 status=read(OUT/'analysis_status.json');pooled=ag[ag.horizon=='pooled'];arm_pool=arms[arms.horizon=='pooled'];lines=['# Stage6 D00正式结果整理与解释','## 结论与数值来源',
 'Stage5B中的8.843%、12.405%、−3.144%均是三步合并 **RMSE** 的五seed平均相对改善，绝非MAE改善。冻结evaluation_protocol.json的improvement字段及evaluate.py的RMSE取值路径一致；原字段为paired_improvements.csv.improvement_percent、aggregate_summary.csv.mean_improvement_percent。Stage6另行报告MAE，未替换原口径。',
 '正式seed613、827、1031、1217、1459；15份固定best checkpoint对应ordinary-evaluation预测。每seed60个测试B对象、10个测试cell、10680个窗口、每目标32040个三步残差。每对象178个预测起点。模型输入为60月五通道可见历史及mask/recency/never、配置、年龄与计划；matched/wrong另有origin已知五通道basket上下文。',
 '真值是独立评价包中完整的含噪test noisy XYZ，预测已逆变换至simulation units。评价mask是所有有限真值位置，三方法相同且全True；它不是输入观测mask或训练可见标签mask。即使对象从未测某目标，该目标仍可离线评价。没有把缺失占位零当成真值，保留原有真实零值。',
 '## 指标定义和核对',
 'RMSE=sqrt(sum((prediction−truth)^2)/N)；MAE=sum(abs(prediction−truth))/N。H+1/2/3分别计算；三步合并使用全部窗口×3残差，不平均三个RMSE。Improvement=100×(control_error−matched_error)/control_error，RMSE和MAE独立计算。每seed先算改善，再跨seed均值、样本SD(ddof=1)、正向seed数。分母为零为未定义，不加epsilon；没有将不同目标的原始量纲误差平均为总分。',
 f'180项RMSE/MAE行（各行含两指标）以及原RMSE汇总核对通过；最大绝对指标差{status["max_metric_difference"]:.3g}。预测NPZ中保存的truth与独立test noisy评价包真值逐值相同，三方法seed/cell/object/window/origin/horizon/target完全对齐。基准查询键无重复；不同origin预测同一未来月份是合法重叠记录，全部保留。CSV核对rtol=atol=1e-12，仅处理文本序列化精度。没有重新推理、训练或选checkpoint。',
 table(pd.read_csv(OUT/'alignment_checks.csv'),['seed','method','queries','objects','cells','residuals_per_target','keys_exact','evaluation_mask_all_true']),
 '## 总体结果：三步合并改善（RMSE、MAE分开）',table(pooled,['target','metric','contrast','mean_improvement','sample_SD','positive_seeds','effective_seeds']),
 '## 三方法原始单位误差：跨seed汇总',table(arm_pool,['target','metric','method','mean_error','sample_SD','effective_seeds']),
 '## 各seed、目标与预测步长完整主表']
 for target in TARGETS:
  for horizon in HORIZONS:
   lines.append(f'### {target} / '+('三步合并' if horizon=='pooled' else 'H+'+horizon))
   for metric in ['RMSE','MAE']:
    rows=[]
    for seed in SEEDS:
     d=m[(m.seed==seed)&(m.target==target)&(m.horizon==horizon)].set_index('method');z=p[(p.seed==seed)&(p.target==target)&(p.horizon==horizon)&(p.metric==metric)].set_index('contrast')
     rows.append(dict(seed=seed,self_only=d.loc['self_only',metric],matched=d.loc['matched_basket',metric],wrong=d.loc['wrong_basket',metric],matched_vs_self_percent=z.loc['matched_vs_self','improvement_percent'],matched_vs_wrong_percent=z.loc['matched_vs_wrong','improvement_percent']))
    lines.extend([metric+'，simulation units；百分数正值表示matched更好。',table(pd.DataFrame(rows),list(rows[0]))])
 lines.extend(['## 探索性分组与支持数量','全部分组明确属于 **测试结果查看后的探索性分析**。一次只看一个维度，不跨因素细分，不搜索阈值。年龄按既定对象record_start/record_end分类；观测间隔按计划1/6/12月分类；变量数按固定测量2/3通道分类；target_in_measured_subset按目标是否在固定可测子集中分类。后者不代表目标每月都有实际观测。三方法各子组共用评价记录和全部真值。',
 table(support,['seed','dimension','group','cells','objects','windows','origin_age_min','origin_age_max']),
 '每组各seed/cell数、对象数、窗口数、有效残差及实际origin年龄上下限全部保留在subgroup_metrics.csv及subgroup_paired_improvements.csv（目标是否可测的支持随目标变化，不能用其他目标的数量代替）。有效seed不足时标NA，不补造数值。跨seed汇总对seed等权，不将重叠窗口当独立重复。'])
 for dimension in GROUPS:
  lines.extend(['### '+dimension,table(sag[(sag.dimension==dimension)&(sag.horizon=='pooled')],['group','target','metric','contrast','mean_improvement','sample_SD','positive_seeds','effective_seeds'])])
 damage_age=sag[(sag.dimension=='assigned_age_band')&(sag.horizon=='pooled')&(sag.target=='Damage')&(sag.metric=='RMSE')]
 lines.extend(['## Damage负结果与饱和：现象和解释分开','数据直接显示：总体Damage matched相对self RMSE平均−3.143889%，仅2/5正向；MAE及各seed绝对误差见主表。年龄分组的实际结果如下，完整保留高龄和退化组：',table(damage_age,['group','contrast','mean_improvement','sample_SD','positive_seeds','effective_seeds']),
 '既有Stage3诊断直接显示：五正式总体各500对象在720月前均达到latent Damage≥0.99；首次达到年龄最大值分别为613:396、827:423、1031:456、1217:553、1459:488模型月。诊断阈值是数值饱和标准，非工程失效标准。它覆盖完整500对象，不能直接当成当前测试B子组的饱和比例；详见existing_damage_saturation_summary.csv及三个分段边界比例。',
 '与现象一致但未验证的解释：高龄latent Damage接近饱和时，增量动力信号可能变弱，而noisy评价仍包含观测噪声。这样的变化可能限制参考信息收益，但本轮没有控制饱和、噪声或其他因素的独立实验，不能断言Damage变差由饱和导致，也不能用分组相关性证明因果。对象年龄组同时具有不同状态组成及其他缺失因素。',
 '## matched / wrong解释边界','同分区错cell参考是既定对照；其潜在donor池同为9对象，但实际可用通道数量、空参考比例及陈旧程度不同。donor_availability_summary.csv按seed、方法及五通道列出实际数量与可用时陈旧度。下表是逐seed/通道均值的描述性摘要，不是严格信息量匹配：',table(donor.groupby('method',sort=False).agg(mean_visible_donor_count=('mean_visible_donor_count','mean'),zero_reference_fraction=('zero_reference_fraction','mean'),mean_staleness_when_available=('mean_staleness_when_available','mean')).reset_index(),['method','mean_visible_donor_count','zero_reference_fraction','mean_staleness_when_available']),
 'matched与wrong误差差异不能全部归因于物理匹配的因果效应。本轮没有使用attention或变量重要性作因果论证。',
 '## 三张图',*[f'![{name}]({"figs/"+name+".png"})' for name in ['figure1_overall_improvement','figure2_horizon_rmse','figure3_assigned_age_improvement']],
 '英文图注见figure_captions_en.md；PNG与矢量PDF同时交付。Fig2误差线是五seed样本SD，不是置信区间；Fig1/3显示全部seed点及均值，不挑最好seed。绘图数据在figure_data/。',
 '## 导师要求逐条对应','1. 保留原500对象及原实验：D00每seed保留500对象，Stage6只读冻结数据与预测，原32点与原baseline作为历史保留；只用原B对象监督和评价，其余A/B可见记录作为donor。','2. 共同异质数据库：D00同时包含不同年龄、1/6/12月观测计划、单点与连续区段缺失、2/3变量子集；现有对象计划、mask和15次正式结果构成直接证据。','3. 年龄作为输入：Stage5A图连接检查及Stage5B特征映射保留encoder/decoder age_months/720。本轮结果没有独立证明年龄本身带来增益。','4. 检验data-basket预测价值：相同查询、真值、自身输入和损失口径下比较self/matched/wrong；主要支持Crebar的描述性收益，Csurf及Damage分别完整报告。','5. E01–E05和R00：仅保留Stage4A冻结设计，本轮未构建、训练或评价。D00是一个固定联合异质场景，不能写成覆盖所有缺失模式；未实施的PERSISTENCE_UNTRAINED设计臂没有作为已完成对照。',
 '## 论文可用结论与限制','可以写：在固定D00合成联合异质协议及这五个总体下，matched对Crebar三步合并RMSE相对self/wrong均5/5改善；Csurf相对self有4/5改善；Damage相对self平均退化，收益依赖目标。H+3的Crebar matched相对wrong并非5/5改善，不能把合并一致性泛化到每步和每组。','不能写：所有3D变量改善、统计显著、物理匹配因果作用、年龄输入单独有效、真实桥梁验证、对所有缺失机制普遍鲁棒。五seed间SD描述总体/划分/训练变化；没有p值或CI。模型月未物理校准、重建数据来源、Damage饱和及年度采样季节混叠均保留。扩展basket含同cell其他对象可见五变量，与原四A AB参考和原窗口不同；本轮百分数不能和原始实验作同条件直接比较。',
 '## 差异、缺失与复现','没有发现影响现有结果有效性的指标差异或缺失预测；原报告保持不变。本轮无必要新增训练。analysis_status.json、metric_reconciliation.csv、aggregate_reconciliation.csv、input_manifest.csv与protected_inputs_final.csv提供机器可读核查。复现入口run_stage6.py，输出必须为新目录，详见README.md。'])
 (OUT/'stage6_results_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
 english=['# D00 Results draft (simulation study)',
 'The D00 evaluation used five independently regenerated synthetic populations (seeds 613, 827, 1031, 1217 and 1459), each containing 500 objects in 50 cells. Within each population, heterogeneous record age ranges, monthly/semiannual/annual schedules, point and block missingness, and fixed two- or three-variable measurement subsets coexisted in one common database. The TFT received 60 model months of causally processed visible history, observation indicators, recency, static configuration, and known ages and schedules. Self-only, matched-basket and within-partition wrong-basket models were evaluated using the same 10,680 test queries from 60 B objects in ten held-out cells per seed. Checkpoints were selected solely using visible validation labels before opening the independent test truth package.',
 'All errors were calculated against complete noisy test targets in simulation units, including targets unavailable in the input records. Three-step pooled RMSE was calculated from all residuals rather than by averaging horizon-specific RMSEs. Relative reductions were first calculated within each seed and then averaged across five seeds; reported SDs are sample SDs across seeds. RMSE and MAE were summarized separately.']
 for target in TARGETS:
  english.append('## '+target)
  for metric in ['RMSE','MAE']:
   aa=arm_pool[(arm_pool.target==target)&(arm_pool.metric==metric)].set_index('method')
   english.append(f"For {target}, mean pooled {metric} (between-seed SD) was "+', '.join(f"{aa.loc[method,'mean_error']:.6f} ({aa.loc[method,'sample_SD']:.6f}) for {method.replace('_',' ')}" for method in METHODS)+'.')
   for contrast in ['matched_vs_self','matched_vs_wrong']:
    r=pooled[(pooled.target==target)&(pooled.metric==metric)&(pooled.contrast==contrast)].iloc[0];english.append(f"The matched-basket {metric} reduction relative to {'self-only' if contrast=='matched_vs_self' else 'wrong basket'} averaged {r.mean_improvement:.3f}% (SD {r.sample_SD:.3f} percentage points), with positive reductions in {int(r.positive_seeds)}/{int(r.effective_seeds)} seeds.")
  h=ag[(ag.target==target)&(ag.metric=='RMSE')&(ag.contrast=='matched_vs_self')&(ag.horizon!='pooled')].sort_values('horizon');english.append('Matched-versus-self RMSE reductions at H+1, H+2 and H+3 averaged '+', '.join(f'{r.mean_improvement:.3f}%' for r in h.itertuples())+', respectively. Horizon-specific three-method errors are supplied in main_metrics.csv.')
 english.extend(['## Exploratory record-group results','The age, observation-interval and variable-subset analyses were performed after viewing the overall test results and are exploratory. Each analysis used one pre-existing design dimension at a time, retained identical evaluation records across methods and summarized effects within each seed before cross-seed description. Assigned record age bands were 1–240, 241–480 and 481–720 model months; the actual forecast-origin age ranges were 60–237, 300–477 and 540–717 months. Measurement-subset membership identifies channels configured as measurable, not guaranteed monthly observations.'])
 for target in TARGETS:
  d=sag[(sag.target==target)&(sag.dimension=='assigned_age_band')&(sag.horizon=='pooled')&(sag.metric=='RMSE')&(sag.contrast=='matched_vs_self')].set_index('group');english.append(f"For {target}, matched-versus-self pooled RMSE reductions across the three assigned age bands averaged "+', '.join(f"{d.loc[g,'mean_improvement']:.3f}% ({int(d.loc[g,'positive_seeds'])}/{int(d.loc[g,'effective_seeds'])} positive seeds)" for g in GROUPS['assigned_age_band'])+'.')
 english.extend(['## Interpretation limits','The pooled Crebar results support an additional predictive value of the matched basket within this fixed synthetic D00 protocol. They do not establish universal or statistically significant improvement. Csurf and Damage must be reported separately, including the negative mean Damage result relative to self-only. Existing generator diagnostics show eventual latent Damage saturation, but neither these diagnostics nor the exploratory age associations establish that saturation caused the Damage performance difference. Matched and wrong references differ in actual availability and staleness, preventing attribution of the entire contrast to a causal physical-matching effect. Overlapping windows and horizons are not independent experimental replications. Model months are a new synthetic convention, and reconstruction provenance and annual seasonal aliasing remain limitations. Only D00 was built, trained and tested; E01–E05 and R00 remain unimplemented designs. These expanded five-channel basket results cannot be directly compared as identical conditions with the original four-A AB-reference baseline, and no real-bridge validation is claimed.'])
 (OUT/'manuscript_results_en.md').write_text('\n\n'.join(english)+'\n',encoding='utf-8')
 print(pooled[['target','metric','contrast','mean_improvement','sample_SD','positive_seeds']].to_string(index=False))
if __name__=='__main__':main()

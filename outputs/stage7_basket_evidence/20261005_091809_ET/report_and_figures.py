"""Stage7 scientific figures and Chinese evidence report; no model imports."""
from analyze_stage7 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch,Rectangle
import pymupdf
plt.rcParams.update({'font.size':10,'axes.titlesize':12,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'})
COLORS={'self_only':'#666666','matched_basket':'#0072B2','wrong_basket':'#D55E00'}
def df(name):return pd.read_csv(OUT/name)
def table(frame,cols):
    f=frame[cols].copy()
    def fmt(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in r)+' |' for r in f.itertuples(index=False,name=None))
def main():
    figdir=OUT/'figs';figdir.mkdir(exist_ok=True)
    fdata=OUT/'figure_data';fdata.mkdir(exist_ok=True)
    figurechecks=[]
    def export(fig,name):
        fig.savefig(figdir/(name+'.png'),dpi=260,bbox_inches='tight')
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)
        doc=pymupdf.open(figdir/(name+'.pdf'));assert len(doc)==1
        assert len(doc[0].get_text())>100
        doc[0].get_pixmap(matrix=pymupdf.Matrix(1.25,1.25)).save(figdir/(name+'_pdf_preview.png'))
        figurechecks.append(dict(figure=name,PDF_pages=len(doc),PDF_text_characters=len(doc[0].get_text()),PNG_present=True,vector_PDF=True))
        doc.close()
    examples=df('mask_example_selection.csv');m=load(OUT/'mask_example_data.npz')
    # No interpolation: five pixel rows show actual final observed channels.
    fig,axes=plt.subplots(9,1,figsize=(14.5,14),sharex=True)
    palette=['#F2F2F2','#009E73','#E69F00','#56B4E9','#0072B2','#CC79A7']
    cmap=ListedColormap(palette)
    for k,(ax,row) in enumerate(zip(axes,examples.itertuples())):
        visible=m['final_observed'][k].T
        data=np.where(visible,np.arange(1,6)[:,None],0)
        ax.imshow(data,interpolation='nearest',aspect='auto',cmap=cmap,vmin=0,vmax=5,extent=[.5,720.5,4.5,-.5])
        lo=int(row.record_start);hi=int(row.record_end)
        ax.add_patch(Rectangle((lo-.5,-.5),hi-lo+1,5,fill=False,edgecolor='#333333',linewidth=1))
        eligible=m['within_age_range'][k]&m['scheduled_observation'][k]
        point=eligible&m['random_point_dropout'][k]&~m['block_dropout'][k]
        ages=m['age_months']
        ax.scatter(ages[point],np.full(point.sum(),5.15),marker='x',s=8,color='#D55E00',linewidths=.7,zorder=4)
        block=np.flatnonzero(m['block_dropout'][k]&m['within_age_range'][k])
        if len(block):ax.plot([ages[block.min()]-.5,ages[block.max()]+.5],[5.15,5.15],color='#D55E00',lw=3,solid_capstyle='butt')
        ax.set_yticks(range(5),CHANNELS,fontsize=8);ax.set_ylim(5.7,-.8)
        for boundary in [240.5,480.5]:ax.axvline(boundary,color='#999999',lw=.65,ls='--')
        ax.set_title(f'Object {int(row.original_object_id)} | record {lo}–{hi} | every {int(row.interval)} month(s) | {row.measured_variables.replace("|", ", ")}',loc='left',fontsize=9,pad=3)
        ax.set_xlim(.5,720.5);ax.tick_params(axis='x',labelsize=9)
    axes[-1].set_xticks([1,120,240,360,480,600,720]);axes[-1].set_xlabel('Age (model months; synthetic convention)')
    fig.suptitle('D00 actual visible masks: nine plan-selected development objects (seed 101)',fontsize=14,y=.995)
    legend=[Patch(facecolor='#F2F2F2',edgecolor='#bbbbbb',label='Missing / unavailable'),Patch(facecolor='white',edgecolor='#333333',label='Assigned 240-month record range'),Line2D([0],[0],marker='x',color='#D55E00',ls='',label='Point deletion on eligible planned visit'),Line2D([0],[0],color='#D55E00',lw=3,label='Continuous deletion block')]
    fig.legend(handles=legend,loc='lower center',ncol=2,fontsize=9,bbox_to_anchor=(.52,-.001))
    fig.subplots_adjust(top=.958,bottom=.065,hspace=.55,left=.075,right=.99)
    export(fig,'figure1_actual_missingness')
    # Actual pooled errors precede relative comparisons; no cross-target error averaging.
    metrics=pd.read_csv(B6/'main_metrics.csv',dtype={'horizon':str});metrics=metrics[metrics.horizon=='pooled']
    metrics.to_csv(fdata/'figure2_actual_pooled_errors.csv',index=False,float_format='%.17g')
    fig,axes=plt.subplots(1,3,figsize=(12,4.6))
    methodorder=['self_only','matched_basket','wrong_basket']
    for ax,target in zip(axes,TARGETS):
        for seed in FORMAL:
            z=metrics[(metrics.target==target)&(metrics.seed==seed)].set_index('method')
            ax.plot(range(3),z.loc[methodorder,'RMSE'],color='#aaaaaa',lw=1,alpha=.8,zorder=1)
        for i,method in enumerate(methodorder):
            z=metrics[(metrics.target==target)&(metrics.method==method)].set_index('seed')
            for j,seed in enumerate(FORMAL):ax.scatter(i,z.loc[seed,'RMSE'],color=COLORS[method],marker=['o','s','^','D','v'][j],s=43,zorder=3)
        ax.set_title(target);ax.set_xticks(range(3),['Self','Matched','Wrong']);ax.set_ylabel('Pooled three-step RMSE (simulation units)');ax.grid(axis='y',alpha=.2)
    fig.legend([Line2D([0],[0],marker=k,ls='',color='#444444',label=str(s)) for s,k in zip(FORMAL,['o','s','^','D','v'])],FORMAL,loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=[0,.11,1,1]);export(fig,'figure2_seed_paired_rmse')
    boot=df('conditional_cell_bootstrap.csv');means=boot[(boot.seed=='five_seed_mean')&(boot.effect=='absolute_error_reduction')].set_index('target')
    pairs=df('paired_errors_by_seed.csv');effects=pairs[(pairs.metric=='RMSE')&(pairs.contrast=='matched_vs_self')]
    effects.to_csv(fdata/'figure3_seed_absolute_effects.csv',index=False,float_format='%.17g')
    means.reset_index().to_csv(fdata/'figure3_conditional_intervals.csv',index=False,float_format='%.17g')
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.5))
    for ax,target in zip(axes,TARGETS):
        z=effects[effects.target==target].set_index('seed');v=means.loc[target]
        for j,seed in enumerate(FORMAL):ax.scatter(-.25+j*.125,z.loc[seed,'absolute_error_reduction'],marker=['o','s','^','D','v'][j],color='#0072B2',s=40)
        ax.vlines(.95,v.lower_2_5,v.upper_97_5,color='#111111',lw=2)
        ax.hlines([v.lower_2_5,v.upper_97_5],.86,1.04,color='#111111',lw=2)
        ax.scatter(.95,v.observed_effect,marker='D',color='#111111',s=55,zorder=5)
        ax.axhline(0,color='#666666',lw=1);ax.set_xlim(-.4,1.3);ax.set_xticks([0,.95],['Five seed effects','Mean + conditional interval'],fontsize=8)
        ax.set_title(target);ax.set_ylabel('RMSE(Self) − RMSE(Matched)\n(simulation units)');ax.grid(axis='y',alpha=.2)
    fig.legend([Line2D([0],[0],marker=k,ls='',color='#0072B2',label=str(s)) for s,k in zip(FORMAL,['o','s','^','D','v'])],FORMAL,loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=[0,.10,1,1]);export(fig,'figure3_absolute_effect_conditional_interval')
    csv('figure_checks.csv',figurechecks)
    captions='''# English figure captions

**Figure 1. Actual heterogeneous and incomplete D00 records.** Five channel rows per object mark only actually visible measurements on the common monthly grid; pale cells indicate missing or unavailable measurements, without interpolation. Boxes identify assigned 240-month ranges. Orange crosses identify point deletions on planned in-range visits outside deletion blocks, and orange lines identify continuous deletion blocks. The nine seed-101 development objects were selected before plotting by assigned age band, observation interval, deletion eligibility and ascending object ID, without using forecast errors. They are illustrative rather than representative of all 500 objects or formal seeds. The complete source array, masked model-visible records and privileged offline test truth are distinct packages; this figure contains masks only, not hidden measurements.

**Figure 2. Actual pooled RMSE and paired seed trajectories.** For each target, points show the five formal seeds and lines connect the self-only, matched-basket and wrong-basket errors from the same seed. Pooled RMSE is computed from all saved test-window and three-horizon residuals, in simulation units. Each seed uses identical evaluation records across methods. Lines are descriptive paired comparisons, not independent window replications; panels use separate vertical scales.

**Figure 3. Absolute matched-basket RMSE reductions and conditional test-cell intervals.** Blue symbols show RMSE(self) minus RMSE(matched) for each formal seed; the black diamond is their equal-weight arithmetic mean. Bars show the 2.5th–97.5th percentiles from 10,000 paired whole-cell resamples, independently within each seed's ten held-out cells, with models and the five seeds fixed. Each draw retains all objects, origins and horizons in sampled cells and recalculates pooled RMSE from cell SSE and counts. These are approximate conditional 95% intervals for test-cell composition, not between-training uncertainty, simultaneous multiplicity-adjusted intervals or population-wide inference. Positive values favor matched basket; the zero line and negative results are retained. Wrong-basket intervals are not computed because its reference connections cross test cells.
'''
    (OUT/'figure_captions_en.md').write_text(captions,encoding='utf-8')
    summary=df('paired_error_summary.csv');composition=df('dataset_composition.csv');missing=df('missingness_summary.csv');usage=df('supervision_and_reference_usage.csv');loso=df('leave_one_seed_out.csv')
    actual=summary[summary.contrast=='matched_vs_self'][['target','metric','control_mean_error','control_sample_SD','matched_mean_error','matched_sample_SD']].copy()
    wrong=summary[summary.contrast=='matched_vs_wrong'][['target','metric','control_mean_error','control_sample_SD']].rename(columns={'control_mean_error':'wrong_mean_error','control_sample_SD':'wrong_sample_SD'})
    actual=actual.merge(wrong,on=['target','metric'])
    full=composition[(composition.partition=='all')&(composition.object_role=='all_objects')]
    totalmiss=missing[(missing.partition=='all')&(missing.object_role=='all_objects')&(missing.variable=='ALL_FIVE_CHANNELS')]
    protocol='''# Conditional paired whole-cell bootstrap protocol

Primary contrast only: matched vs self; pooled three-step RMSE for Csurf, Crebar and Damage. Ten thousand iterations. RNG: explicit NumPy Generator(PCG64(SeedSequence([2026100507, dataset_seed]))), independently for each of the five seeds. Each iteration samples ten of that seed's ten sorted test-cell IDs with replacement. A repeated cell contributes its SSE and count repeatedly. The same cell indices are used for both methods and all three targets. Seed-specific cell IDs are not cross-seed physical matches.

RMSE(draw, arm, target) = sqrt(sum_cell multiplicity × SSE / sum_cell multiplicity × residual_count). Absolute difference = RMSE(self) − RMSE(matched). Relative difference = 100 × absolute difference / RMSE(self); a zero denominator is NA, never stabilized with epsilon. The reported five-seed effect is the equal arithmetic mean of the five seed-level effects in that iteration. Percentiles are NumPy's default linear 2.5 and97.5 percentiles. The observed effect is calculated from the unresampled saved predictions, not the bootstrap mean.

Cell SSE/count reconstruction was reconciled to Stage6 pooled RMSE. Matched donor pools were checked in all train/validation/test provenance packages: same cell, same partition, exclude self, actual visible source records, origin−59 ≤ source index ≤ origin. Only if these checks pass is the cell bootstrap run. Global preprocessing and trained models remain fixed. Wrong basket has cross-cell reference edges and is not assigned this bootstrap interval.

Interpretation: approximate95% test-cell composition interval conditional on the fixed five trained models and seeds. It excludes full uncertainty from retraining or regenerated populations, is limited by ten cells per seed, and is neither a simultaneous multiplicity-adjusted interval nor general across-seed population inference. No significance stars, hypothesis testing or interval-driven method switching.

bootstrap_cell_draws.npz preserves seed-specific sorted cell IDs and10,000×10 sampled indices for each seed; cell_sufficient_statistics.csv permits exact sufficient-statistic reconstruction. bootstrap_mean_effect_draws.csv.gz preserves the equal-five-seed absolute/relative effect distribution. Initial/final RNG states are recorded per seed. Seed sample SD and this conditional interval describe different sources of variation.
'''
    (OUT/'statistical_protocol.md').write_text(protocol,encoding='utf-8')
    report=['# Stage7：数据篮子构成展示与配对统计补充','## 1. 实际误差先于改善百分比',
    '本轮只读取Stage4B冻结可见数据库/计划/掩码/参考来源及Stage5B固定ordinary-evaluation预测，复用Stage6核对口径。无训练、推理、调参或checkpoint重选。五正式seed613、827、1031、1217、1459用于误差统计；101仅为开发构成和示例，绝不并入五seed主结果。单位simulation units，年龄为新增模型月约定。',
    '三方法每seed相同10个测试cell、60个B对象、10,680个窗口；每目标三步合并32,040个残差。真值为独立评价包的完整含噪test noisy目标，不是稀疏输入/监督标签，也不是latent。原真实零值保留。',
    '以下先展示五seed实际RMSE/MAE均值及样本SD。不同目标的绝对误差不平均成总分。',table(actual,list(actual.columns)),
    '逐seed实际control/matched误差和绝对差如下；paired_errors_by_seed.csv保存完整精度（三种方法的实际误差可由两个比较读取）。RMSE直接合并全部三步残差，不平均三个horizon RMSE。',
    table(pairs,['target','metric','seed','contrast','control_error','matched_error','absolute_error_reduction','improvement_percent']),
    '## 2. 配对改善、种子稳定性',
    '绝对差=control_error−matched_error；相对改善=100×绝对差/control_error；正值表示matched更好。每seed先算，再报告五seed均值、样本SD(ddof=1)、中位数、min/max、正向seed数。分母0标NA，不加epsilon。',
    table(summary,['target','metric','contrast','mean_absolute_error_reduction','absolute_sample_SD','mean_seed_relative_improvement','relative_sample_SD','relative_median','relative_min','relative_max','positive_seeds']),
    '两种百分数不可混用：mean_seed_relative_improvement是逐seed改善率均值，relative_change_of_mean_errors是平均误差相对变化。它们使用不同加权口径，下面同时显示，正文沿用前者。',table(summary,['target','metric','contrast','mean_seed_relative_improvement','relative_change_of_mean_errors']),
    '## 3. Leave-one-seed-out描述性敏感性',
    '每次排除一个seed计算其余四seed平均绝对差与平均相对改善；不重新训练、不属于交叉验证、不据此剔除seed。完整五次值保存在leave_one_seed_out.csv。',
    table(summary,['target','metric','contrast','loso_absolute_min','loso_absolute_max','loso_relative_min','loso_relative_max','loso_absolute_direction_stable','loso_relative_direction_stable']),
    'Csurf和Crebar的主比较RMSE在每一次leave-one-seed-out中均保持平均正向；Damage主比较的绝对差及相对改善范围跨0，总体方向会随排除的seed改变。Crebar MAE方向一致性弱于RMSE，必须分别陈述；完整MAE敏感性和matched/wrong方向见上述表，不能把RMSE稳定性推广到全部误差指标。',
    '## 4. 共同数据库构成：500对象不是500监督对象',
    '六套数据库各自500对象/50cell，独立身份(dataset_seed,original_object_id)，月度网格500×720=360,000对象月、1,800,000五通道标量槽。每对象固定一个240月记录范围。每seed300/100/100对象和30/10/10cell划分；4A+6B每cell，合计200A和300B。年龄/计划/子集不同者共同存在，不拆成同质数据库。',
    table(full,['seed','dataset_role','objects','cells','age_band_1_240_objects','age_band_241_480_objects','age_band_481_720_objects','interval_1_objects','interval_6_objects','interval_12_objects','measured_2_variables_objects','measured_3_variables_objects']),
    'dataset_composition.csv同时按全体/分区及A/B用途列出完整统计。variable_subset_counts.csv逐seed/分区/A-B角色列出实际具体变量组合（含所有实际两变量组合），不是仅标2/3个变量。',
    'A只贡献参考候选，不贡献目标监督；B贡献训练/验证可见未来XYZ标签，也可为别的对象提供参考。matched池为同cell其他九对象，排除自身，不将参考对象/参考标量算成监督样本。不是全部500对象都提供监督。',
    table(usage[usage.role=='formal'],['seed','partition','all_objects','A_reference_only_objects','B_supervision_candidate_objects','B_objects_with_any_visible_future_label','actual_supervised_windows','independent_test_queries','visible_label_slots']),
    '测试所有固定B查询保留，包括无自身历史/目标从未测量/无参考查询。test中的visible_label_slots仅描述D00可见标签稀疏性，不用于完整离线评价筛选。训练/验证有效监督窗口与对象数列明；窗口重叠，不视作独立物理重复。',
    '## 5. 实际缺失率、访问及原因',
    '完整网格分母=对象数×720×变量数；记录范围分母=对象数×240×变量数。两种分母都包括未测变量和未安排观测月份。ALL_FIVE_CHANNELS分母含5通道。零不代表缺失，判断仅由冻结mask；每套存在并保留真实可见零值。',
    table(totalmiss,['seed','domain','denominator_scalar_slots','visible_values','missing_values','missing_fraction']),
    'missingness_summary.csv另逐五变量、分区、A/B角色给出可见/缺失数和比例。',
    table(full,['seed','planned_visit_object_months','actual_visit_object_months','object_months_all_channels_missing','within_record_all_channels_missing','visible_true_zeros']),
    '实际访问次数采用可核查代理：至少一通道实际可见的对象月；与object_months_with_any_visible_channel数值相同。这不是独立外部访问日志，无法确认真实工程访问。另给出计划访问次数和日历月有任意对象可见数。完整网格与240月范围的全空月份分别报告。',
    'missingness_reason_counts.csv独立统计年龄范围外、计划间隔、未测变量、单点删除、区段删除的原因掩码。这些可重叠，不能直接相加成为总缺失率。ordered_mask_reductions.csv固定顺序：年龄范围→观测计划→可测变量→单点删除→区段删除；逐步新增减少量互斥且合计等于总缺失，它不同于独立原因掩码计数。精确AND重构final_observed已检查。',
    '完整源数据库用于来源追溯；训练接口仅加载masked可见值/缺失标记/批准配置/年龄/计划，隐藏完整noisy仅供独立测试评价，latent不作为测量输入。本轮没有加载完整源数据库。',
    '## 6. 配对cell bootstrap及解释范围',
    '已核查五正式seed训练/验证/测试matched donor元数据与实现：全部同cell、同分区、排除自身、来源实际可见且在origin之前60月窗口内，跨cell不存在本比较的参考连接。reference_connection_checks.csv保留15项分区检查及源码路径interfaces.py:40–57。wrong在固定同分区错误cell建立跨cell参考，本轮不套用此cell区间。',
    '固定模型及五seed；每seed从其10测试cell有放回抽10cell，保留整cell全部对象/origin/三个horizon，重复cell按次数贡献SSE/count。两方法及三目标同样抽样，从SSE/count重算RMSE，逐seed计算效应再五seed等权平均。10,000次；显式PCG64，SeedSequence([2026100507,dataset_seed])；不同seed同名cell不作为对应物理重复。精确随机抽样及阶段状态均保存。',
    '“固定五个已训练模型及seed条件下，基于测试cell重采样的近似95%区间。”采用2.5%/97.5%线性分位数，不将跨seed SD标成CI。',
    table(boot[boot.seed=='five_seed_mean'],['target','effect','observed_effect','bootstrap_mean','bootstrap_median','lower_2_5','upper_97_5','contains_zero']),
    '各seed条件区间也在conditional_cell_bootstrap.csv。区间不包含重新训练/重新生成总体的全部不确定性；每seed仅10cell，精度有限；不是多重比较校正的同时区间，不等同于跨seed总体推断，不支持真实桥梁普遍有效性。本轮不检验p值、不加显著性星号、不根据是否跨0更换统计方法。',
    '## 7. 图件',
    '![Actual missingness](figs/figure1_actual_missingness.png)',
    '示例在配置中预先固定规则：seed101、三个年龄段×三个间隔、每格优先具有两类有效删除的最低ID。示例ID与变量组合见mask_example_selection.csv，完全不读取预测效果选择。浅色是真实缺失，不插值。九示例并不代表全体；全体分布由统计表说明。',
    '![Paired RMSE](figs/figure2_seed_paired_rmse.png)',
    '![Absolute effects and conditional intervals](figs/figure3_absolute_effect_conditional_interval.png)',
    '三图均PNG+矢量PDF；英文图注见figure_captions_en.md，绘图数据见figure_data及mask_example_data.npz。负值、零线和全部seed保留。',
    '## 8. 解释、导师要求对应与Stage6补充',
    '直接证据：D00每套500对象在共同月度轴上同时具有三类年龄范围、1/6/12月计划、单点/连续缺失及具体2/3变量子集；来源清单/实际mask/构成表可核查。年龄在已验证TFT接口和Stage5B中作为age_months/720输入；本轮不证明年龄本身的独立增益。相同查询与真值比较self/matched/wrong，保留原baseline和原32点与既有结果。',
    '比Stage6更完整：首先给出实际误差，再并列绝对差及逐seed相对改善；区分平均改善与平均误差之比；完整数据库和缺失原因可见；leave-one-seed-out显示方向对种子的敏感性；固定模型下test-cell组成的条件bootstrap给出明确不确定性范围。',
    '主要结论：Crebar pooled RMSE的matched收益有五seed同方向支持，且主比较的leave-one-seed-out方向稳定；MAE种子方向不如RMSE一致。Csurf平均收益保留负seed；Damage相对self平均退化且方向对seed组成敏感，条件区间跨0。不能写所有目标改善或普遍显著。',
    '既有Damage长期饱和诊断与Stage6年龄分析是描述性线索，不证明退化由饱和导致。Stage6年龄/频率/变量可用性仅作为已有测试后探索性发现引用，不重新分组或搜索分界。matched/wrong实际可用参考量和陈旧度不同，不能将其差异全部当成物理匹配因果作用。',
    '仍有限制：单一D00联合异质协议、五个再生成总体与训练重复、有限测试cell、重叠窗口、正式前缀重建而非完整历史数组逐值验证、新增月度约定未物理校准、Damage饱和、年度季节混叠；无真实桥梁验证。E01–E05/R00/persistence未实施，本轮无新增训练或场景，不将D00写成所有缺失模式。',
    '未发现本轮新增计算所需一致性或matched cell连接的有效性问题；源文件前后SHA复核。完整项目并未重复审计，哈希清单覆盖本轮读取文件，不声称完整基线备份。',
    '## 9. 文件与复现',
    'README.md列出单一入口run_stage7.py与新目录复现规则。input_manifest.csv记录来源及SHA；output_manifest_sha256.csv和delivery_status.json记录交付状态。bootstrap_cell_draws.npz+cell_sufficient_statistics.csv可重算区间，bootstrap_mean_effect_draws.csv.gz保留五seed分布。轻量ZIP仅包含本轮报告、汇总表、图、掩码小示例、统计抽样与脚本；无模型、完整源数组、大型预测长表或备份。'
    ]
    (OUT/'stage7_evidence_report.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print('Three PNG/vector-PDF figures and report generated.',flush=True)
if __name__=='__main__':main()

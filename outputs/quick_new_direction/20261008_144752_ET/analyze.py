from build import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cfg=json.loads((O/'frozen_config.json').read_text());status=json.loads((O/'training_status.json').read_text());assert status['completed']
rows=[];support=[];alignment=[];preds={}
count=np.load(O/'cache/validation_G2/counts.npy');hasU=(count[:,:2]>0).all(1)
origins=np.load(O/'cache/validation_G0/forecast_origin.npy');groups={'all':np.ones(len(origins),bool),'actual_U_reference':hasU,'age_1_240':(origins+1<=240),'age_241_480':((origins+1>=241)&(origins+1<=480)),'age_481_720':origins+1>=481}
for run in status['runs']:
 init=run['init_seed'];arm=run['arm'];p=O/f'init_{init}'/arm/'validation_predictions.npz'
 with np.load(p) as z:a={k:z[k] for k in z.files}
 preds[init,arm]=a;key=np.c_[a['object_id'],a['forecast_origin']];assert len(np.unique(key,axis=0))==len(key)
 if arm!='G0':
  b=preds[init,'G0'];assert all(np.array_equal(a[k],b[k]) for k in ['object_id','cell','forecast_origin','window_id','horizon'])
  assert np.array_equal(a['label_mask'][:,:,-3:],b['label_mask']) and np.array_equal(a['truth'][:,:,-3:],b['truth'],equal_nan=True)
 alignment.append(dict(init_seed=init,arm=arm,unique_keys=True,common_T_keys_truth_mask_equal=True,queries=len(key),visible_T_label_values=int(a['label_mask'][:,:,-3:].sum())))
 for name,sel in groups.items():
  for j,ch in enumerate(a['targets']):
   for horizon in ['pooled',1,2,3]:
    pred=a['prediction'][sel,:,j];truth=a['truth'][sel,:,j];mask=a['label_mask'][sel,:,j]
    if horizon!='pooled':pred=pred[:,horizon-1:horizon];truth=truth[:,horizon-1:horizon];mask=mask[:,horizon-1:horizon]
    diff=(pred-truth)[mask];n=len(diff);rmse=float(np.sqrt(np.mean(diff**2))) if n else np.nan;mae=float(np.mean(abs(diff))) if n else np.nan
    rows.append(dict(data_seed=cfg['source_seed'],init_seed=init,arm=arm,group=name,target=str(ch),horizon=horizon,RMSE=rmse,MAE=mae,valid_residuals=n,query_windows=int(sel.sum()),objects=int(len(np.unique(a['object_id'][sel]))),cells=int(len(np.unique(a['cell'][sel]))),units='simulation units',status='OK' if n else 'NA_NO_VISIBLE_LABELS'))
  valid=a['label_mask'][sel,:,-3:].any((1,2));idx=np.flatnonzero(sel)
  support.append(dict(init_seed=init,arm=arm,group=name,queries=int(sel.sum()),objects=len(np.unique(a['object_id'][sel])),cells=len(np.unique(a['cell'][sel])),label_supported_windows=int(valid.sum()),supported_objects=len(np.unique(a['object_id'][idx[valid]])),visible_T_labels=int(a['label_mask'][sel,:,-3:].sum()),origin_age_min=int(origins[sel].min()+1) if sel.any() else None,origin_age_max=int(origins[sel].max()+1) if sel.any() else None))
df=pd.DataFrame(rows);df.to_csv(O/'metrics_by_arm_target.csv',index=False);csv('validation_support.csv',support);csv('validation_alignment.csv',alignment)
pairs=[]
for (init,group,target,horizon),g in df.groupby(['init_seed','group','target','horizon'],dropna=False):
 g=g.set_index('arm')
 for control,experiment in [('G0','G2'),('G0','G5'),('G2','G5'),('G5','G55')]:
  if control not in g.index or experiment not in g.index:continue
  for metric in ['RMSE','MAE']:
   c=float(g.loc[control,metric]);e=float(g.loc[experiment,metric]);diff=c-e
   pairs.append(dict(data_seed=cfg['source_seed'],init_seed=init,group=group,target=target,horizon=horizon,contrast=experiment+'_vs_'+control,metric=metric,control_error=c,experiment_error=e,absolute_reduction=diff,improvement_pct=100*diff/c if np.isfinite(c) and c!=0 else np.nan,status='OK' if np.isfinite(c) and c!=0 and np.isfinite(e) else 'NA_EMPTY_OR_ZERO_DENOMINATOR'))
pair=pd.DataFrame(pairs);pair.to_csv(O/'paired_improvements.csv',index=False)
summary=pair.groupby(['group','target','horizon','contrast','metric'],dropna=False).agg(mean_improvement_pct=('improvement_pct','mean'),sample_SD=('improvement_pct','std'),minimum=('improvement_pct','min'),maximum=('improvement_pct','max'),positive_initializations=('improvement_pct',lambda x:int((x>0).sum())),available_initializations=('improvement_pct','count'),mean_absolute_reduction=('absolute_reduction','mean')).reset_index();summary.to_csv(O/'initialization_summary.csv',index=False)
history=pd.read_csv(O/'training_history.csv');budget=json.loads((O/'budget_frozen.json').read_text());inits=budget['initializations']
fig,axes=plt.subplots(len(inits),4,figsize=(13,3.1*len(inits)),squeeze=False,layout='constrained')
for ri,init in enumerate(inits):
 for ci,arm in enumerate(cfg['arms']):
  ax=axes[ri,ci];h=history[(history.init_seed==init)&(history.arm==arm)];ax.plot(h['update'],h.mean_train_batch_loss,label='Train batch mean',color='#f28e2b');ax.plot(h['update'],h.validation_metric,label='Common T validation',color='#4c78a8');ax.set_title(f'{arm}, init {init}',fontsize=10);ax.set_xlabel('Optimizer updates');ax.set_ylabel('Normalized masked RMSE');ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.savefig(O/'learning_curves.png',dpi=180);plt.close(fig)
def table(d):
 def fmt(x):return 'NA' if pd.isna(x) else (f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x))
 return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))
pooled=pair[(pair.group=='all')&(pair.horizon=='pooled')];main=df[(df.group=='all')&(df.horizon=='pooled')]
def short(contrast,metric):
 z=pooled[(pooled.contrast==contrast)&(pooled.metric==metric)];return '; '.join(f"{r.target}, init{r.init_seed}: {r.improvement_pct:+.3f}%" for r in z.itertuples())
report='# 新随机观测开发方向验证\n\n'
report+='**本次是否真正实现新的随机观测方案？是。** 新源库种子20261008，500对象/50cell、720个更新后模型月；年龄早期/晚期/完整范围、1/6/12月随机相位、计划访问的单点删除、60月区段及独立0–5变量方案均重新一次性生成。旧D00/R1/quick数据、mask、权重和预测未用于本轮构建或初始化。\n\n'
report+='**指定2D帮助3D的方向证据：本轮不一致，短预算下方向未定。** G2/G0 RMSE：'+short('G2_vs_G0','RMSE')+'。MAE：'+short('G2_vs_G0','MAE')+'。Crebar只在一个初始化改善，Csurf及Damage的整体RMSE两次均退化。实际有U参考子组仍无跨目标一致RMSE收益，不能据此宣布2D辅助普遍无效。\n\n'
report+='**全部可用数据帮助3D的方向证据：Csurf、Crebar有较一致的开发方向证据，Damage依赖误差指标。** G5/G0 RMSE：'+short('G5_vs_G0','RMSE')+'。MAE：'+short('G5_vs_G0','MAE')+'。三目标RMSE均在两次初始化改善，但Damage的MAE一正一负。G5/G2的三目标RMSE/MAE两次均改善；因多个信息与监督因素同时变化，不能全部归因于2D。本轮是开发验证集结果，仍不是独立测试证据。\n\n'
report+='**仍无法判断：** 一套人口的两个初始化不能证明跨数据生成稳定性；验证集同时选模，不能据此断言泛化或显著性。G5/G2联合改变自身变量、监督与参考范围，不能归因于纯2D/3D贡献。G55/G5增加输出与监督支持，也不是纯输出维度效应。短预算是否充分收敛需结合曲线，未充分收敛时方向未定。导师要求筛选与大篮子对比；无参考共同基线是本次实施选择，非导师原话。\n\n'
report+='## 全体共同验证清单的实际误差\n\n'+table(main[['init_seed','arm','target','RMSE','MAE','valid_residuals']])+'\n\n'
report+='误差单位统一simulation units。先在真实可见标签上计算残差，再合并三个horizon；未直接平均horizon RMSE。不把占位0当真值。G55的U行是相同E3验证清单内可见U的辅助结果，缺失标签排除。\n\n'
report+='## 配对效果\n\n正数=改善；绝对差=对照误差−实验误差，百分比=100×绝对差/对照误差。零分母NA。\n\n'+table(pooled[['init_seed','target','contrast','metric','absolute_reduction','improvement_pct']])+'\n\n'
report+='## 预先按可见性固定的实际有U参考子组\n\n'+table(pair[(pair.group=='actual_U_reference')&(pair.horizon=='pooled')][['init_seed','target','contrast','metric','absolute_reduction','improvement_pct']])+'\n\n子组要求G2在origin前60月内两项U均有其他同cell E2对象可见记录；所有方法采用同一子组。不是按预测效果筛选。\n\n'
report+='## 预设年龄分层，完整保留Damage\n\n按预测起点年龄1–240、241–480、481–720分组；目标年龄跨界仍归于该起点组。所有目标/指标完整结果见CSV。\n\n'+table(pair[(pair.group.str.startswith('age_'))&(pair.target=='Damage')&(pair.horizon=='pooled')][['init_seed','group','contrast','metric','absolute_reduction','improvement_pct']])+'\n\n'
report+='## 实际样本与参考量\n\n'+table(pd.read_csv(O/'window_counts.csv'))+'\n\n'+table(pd.DataFrame(support).query("arm == 'G0'"))+'\n\n参考量、空参考比例及陈旧度见observation_and_reference_counts.csv；源对象资格和组合见object_plan.csv。有效标签条数含重叠窗口重复，不能视为独立物理样本。\n\n'
realized=json.loads((O/'mask_probability_realization.json').read_text())
report+=f"连续60月缺段采用事前冻结的每对象0.5概率抽取，实际{realized['actual_block_objects']}/500对象有区段；不是强制恰好250个的配额。0D对象{realized['zero_dimensional_objects']}个均保留元数据。各组真实唯一对象—月份标签及重叠窗口标签次数见unique_label_counts.csv。\n\n"
report+='## GPU、预算和停止情况\n\n'+table(pd.DataFrame(status['runs']))+'\n\n'
report+=f"正式开发比较GPU队列耗时{status['elapsed_seconds']/60:.2f}分钟；另有discarded模型完整训练/验证测速，见GPU_benchmark.csv，二者不混算。统一更新上限{budget['max_optimizer_updates']}，每100更新验证，patience5。训练样本呈现次数与循环数不同，G5/G55监督更广；相同上限并不代表相同每对象暴露次数。\n\n"
report+='同初始化G0/G2/G5初始参数哈希一致；G0/G2相同更新前缀的样本顺序一致。G55仅必要输出头调整，参数量见model_parameters.csv。CUDA RTX4060，float32，未改精度。学习曲线见learning_curves.png；训练曲线为在线batch损失均值，验证为全清单T指标，G55训练含5目标，不应直接将两线差距解释为过拟合。\n\n'
cost=[]
for run in status['runs']:
 hh=history[(history.init_seed==run['init_seed'])&(history.arm==run['arm'])]
 cost.append(dict(**run,training_interval_seconds=float(hh.train_interval_seconds.sum()),validation_seconds=float(hh.validation_seconds.sum()),checkpoint_seconds=float(hh.checkpoint_seconds.sum()),peak_allocated_bytes=int(hh.peak_allocated.max()),peak_reserved_bytes=int(hh.peak_reserved.max()),best_in_last_two_checks=bool(run['updates']-run['best_update']<=100)))
csv('computational_cost.csv',cost)
report+='best位于最后两次验证检查的运行标为仍可能改善，见computational_cost.csv。这是预算边界提示，不是收敛检验；本轮不追加训练。选模在标准化float32标签上计算，最终原尺度表用保留的float64真实可见值复算，未把标准化占位当真值。\n\n'
report+='## 限制与核验\n\n年龄按模拟月对齐，无真实日历同期性。源公式内已设定可学习关联；720月是轨迹覆盖，预测仅未来1/2/3月。潜在Damage饱和不是预测负结果的已证明原因。未新增p值或显著性筛选。保留测试集未推理/评价。没有根据结果重抽种子、改变mask或选组。\n\n输入哈希和旧文件最终核对见input_hash_final.csv、old_files_hash_final.csv；data_checks.csv、integration_checks.csv、validation_alignment.csv对应具体检查。首次cuDNN年龄梯度预检在eval模式触发框架限制，改为train模式并使用丢弃模型验证；失败日志保留，没有修改数据或放宽规则。文档生成缺少tabulate，使用内置表格格式化，未安装依赖。\n'
(O/'quick_direction_report_zh.md').write_text(report,encoding='utf-8')
print(main[['init_seed','arm','target','RMSE','MAE']].to_string(index=False),flush=True)

"""Automatic full/partial matrix report. Missing results are never manufactured."""
from common import *
import zipfile
def table(df):
 if df.empty:return '无可用结果。\n'
 def fmt(v):
  if isinstance(v,(float,np.floating)):return 'NA' if not np.isfinite(v) else f'{v:.8g}'
  return str(v).replace('|','/').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(fmt(v) for v in r)+' |' for r in df.itertuples(index=False,name=None)])+'\n'
def package():
 excluded={'cache','observations','runs','__pycache__'}
 files=[p for p in O.rglob('*') if p.is_file() and not any(q in excluded for q in p.relative_to(O).parts) and p.suffix not in ['.zip','.tmp'] and p.name not in ['delivery_hashes.json','controller_console.log','controller_stderr.log']]
 write('delivery_hashes.json',{str(p.relative_to(O)):sha(p) for p in files})
 with zipfile.ZipFile(O/'PAPER2_FORMAL_MATRIX_REVIEW_PACKAGE.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in files+[O/'delivery_hashes.json']:z.write(p,p.relative_to(O))

def main():
 cfg=read('protocol.json');runs=read('run_manifest.json');done=[r for r in runs if r['status']=='complete'];reused=[r for r in done if r.get('reused')];fresh=[r for r in done if not r.get('reused')];failed=[r for r in runs if r['status']=='failed'];unfinished=[r for r in runs if r['status'] not in ['complete','failed']]
 ledger=read('budget_ledger.json');termination=read('termination_reason.json');cpu_eval='已通过' if (O/'independent_recompute_result.json').exists() and read('independent_recompute_result.json')['passed'] else '未能确认通过'
 L=['# PAPER2 正式矩阵验证报告',f'\n生成时间：{now()}（America/New_York）。本轮目录：`{O}`。',
 f'**计划54，复用{len(reused)}，本阶段新完成{len(fresh)}，总完成{len(done)}，失败{len(failed)}，未完成{len(unfinished)}。** '+('完整54矩阵已执行。' if len(done)==54 else '矩阵未完整完成，不能宣称54次完成或减少seed后等效完成。'),
 f'阶段结束原因：{termination["reason"]}。累计实际作业截至报告：{ledger["cumulative_active_seconds"]/3600:.4f}小时；本阶段{ledger["stage_active_seconds"]/3600:.4f}小时；此前已计入{cfg["prior_active_seconds"]/3600:.4f}小时。隔夜停止等待未计入；累计上限10.5小时，预留评估/报告30分钟。最终精确收尾时间见`final_status.json`。本阶段完成运行内部训练/验证计时合计{sum(r.get("seconds",0) for r in fresh):.3f}秒，包含早停前实际更新；阶段墙钟还包含准备、加载、保存与评估。',
 '## 1. 授权、来源、GPU与冻结协议',
 '原B门槛失败保存在`provenance/continuation_decision.json`，未改写为通过。依据稳定性诊断及用户本次明确批准，1%仅作为诊断标记，不自动阻断本批训练，未改成2%。不以某个目标恶化、收益不够或文献RMSE为停训依据。',
 'max_updates=3000，min_updates=1500，validate_every=100，patience=8，min_delta=0，batch_size=128，lr=0.001，weight_decay=0，gradient_clip=0.5，history=60，horizons=[6,12,24]。沿用相同TFT架构、损失、Adam、初始化、绝对update采样顺序与标准化；未启用AMP/TF32或修改batch。早停前满足min且连续8次无严格改善即停；best可早于min，分数相同保留更早best。',
 '选模/早停使用三个目标标准化带噪pooled验证RMSE的等权平均。主要评价为每个变量原模拟单位的对象等权RMSE = sqrt(mean_i MSE_i)；必报pooled RMSE = sqrt(sum_i n_i MSE_i / sum_i n_i)、MAE、6/12/24及合并结果。对象等权不是mean_i RMSE_i。主要对照G5/G5-noRef；G5/G0单独报告，后者同时改变自身变量、可监督训练对象与参考，不能全部归因参考。',
 '2档噪声为7%和10%相对标准差（SD），不是±7%/±10%的有界区间。Csurf/Crebar在同一潜在模拟值上一次固定乘性高斯替换，同一噪声seed两强度共享标准正态数组再缩放；其余三通道保持原±5%均匀观测，原下裁剪/缺失mask保持不变。无逐epoch刷新或结果导向重生成。',
 '源人口20261008、split610081、mask610082；噪声seed202610131/202610132/202610133；训练seed610131/610132/610133。9个交叉组合属于同一模拟总体下的重复，不是9个独立模拟总体；两强度也不是独立人口。',
 '显式物理CUDA设备0、单GPU顺序执行；`gpu_preflight.json`记录GPU/显存/PyTorch，`gpu_training_evidence.jsonl`逐运行记录实际模型/encoder/target设备及dtype；GPU不可用直接失败，未降级CPU训练。保留已知CUDA插值反向非逐位确定性限制；同seed不代表重跑逐位相同。']
 if (O/'gpu_preflight.json').exists():L.append('GPU检查：'+json.dumps(read('gpu_preflight.json'),ensure_ascii=False))
 L+=['## 2. 全部组合与恢复状态',table(pd.DataFrame([{k:r.get(k,'') for k in ['run','scenario','noise_seed','training_seed','model','status','reused','updates','best_update','bad','stop_reason','seconds']} for r in runs])),
 '复用6次为训练规则一致且best/预测SHA256核验通过的原结果，未重训或替换。新结果从头初始化；中断仅从本阶段last恢复模型/Adam/Python/NumPy/Torch/CUDA随机状态及bad。每组按G0、G5-noRef、G5调度；组启动预算预留三模型最大剩余工作，预算不足不启动该组。若运行中极端变慢，验证边界保留last并记未完成；不能将部分完成组当作完整配对。明确临时进程/文件占用异常最多同配置重试一次，数值/OOM/数据错误或重复失败停止，失败现场保留。',
 '## 3. 全部变量、权重及跨度结果',
 '所有结果均为validation。observed_value=带噪观测标签，是主要解释依据；clean_value=离线干净模拟真值，不用于选模或早停。Csurf、Crebar使用模拟单位，未转换为真实氯离子质量百分比；Damage也是当前模拟变量。误差降幅(%)=100×(RMSE_control−RMSE_G5)/RMSE_control，正值改善、负值恶化；与RMSE/真实均值的相对RMSE定义区分。']
 if (O/'metrics.csv').exists() and (O/'evaluation_complete.json').exists():
  m=pd.read_csv(O/'metrics.csv',dtype={'horizon':str});g=pd.read_csv(O/'paired_improvements.csv',dtype={'horizon':str});m=m[m.scope=='all'];g=g[g.scope=='all'];dims=['scenario','training_seed','variable','horizon','actual','weighting']
  wide=m.pivot(index=dims,columns='model',values=['RMSE','MAE']);wide.columns=[arm+'_'+metric for metric,arm in wide.columns];wide=wide.reset_index()
  for control in ['G5-noRef','G0']:
   gain=g[g.contrast=='G5_vs_'+control][dims+['RMSE_gain_pct']].rename(columns={'RMSE_gain_pct':'gain_vs_'+control+'_pct'});wide=wide.merge(gain,on=dims,how='left',validate='one_to_one')
  csv('all_combinations_comparison.csv',wide)
  for truth,title in [('observed_value','带噪观测标签：主要验证依据'),('clean_value','干净模拟真值：仅离线诊断')]:L += ['### '+title,table(wide[wide.actual==truth].drop(columns='actual'))]
  L += [f'整体/分跨度配对中负改善率共{int((g.RMSE_gain_pct<0).sum())}条，全部包含于上表。按对象/环境/年龄/可用性分层的完整正负结果见`metrics.csv`和`paired_improvements.csv`，不得仅摘最佳seed。每个固定跨度分别合并该跨度有效记录；all表示将6/12/24所有残差共同聚合，不是简单平均三个RMSE。',
   '## 4. 跨组合描述性汇总',
   '下面以同噪声强度的交叉组合为单位报告均值、标准差、范围及正负数量，不把其当独立人口样本或统计显著性证据。组合数不足9时如实标注，不补齐或只保留表现好的组合。']
  for file in ['cross_combination_metric_summary.csv','cross_combination_gain_summary.csv']:
   if (O/file).exists():L += [f'数据：`{file}`',table(pd.read_csv(O/file,dtype={'horizon':str}))]
  L += ['## 5. 原单位实际值、预测值和固定逐点示例',
   '实际/预测分布统计按原模拟单位计算，含均值、标准差、最小值、四分位数和最大值；密集记录权重的分布均值与对象等权均值分开，后者见metrics.csv。以下展示合并跨度的完整分布统计，逐跨度在CSV中保留。']
  if (O/'value_summary_simulation_units.csv').exists():L.append(table(pd.read_csv(O/'value_summary_simulation_units.csv',dtype={'horizon':str}).query("horizon == 'all'")))
  if (O/'fixed_point_examples.csv').exists():
   ex=pd.read_csv(O/'fixed_point_examples.csv');L += ['逐点示例按启动前固定规则：每个scenario/训练seed/模型/目标/跨度内，按object_id、forecast_origin、target_time排序取第一个有效标签。不是选误差最小点。完整示例CSV保留全部组合；正文仅展示这一固定顺序的前24行。',table(ex[['scenario','training_seed','model','object_id','group_id','forecast_origin','horizon','variable','observed_value','predicted_value','clean_value']].head(24))]
  L += ['## 6. 密集对象、独立支持、简单基线与学习曲线',table(m[['variable','horizon','n_pairs','n_unique_labels','n_objects','n_groups']].drop_duplicates()),
   '现有评价对象是11个、来自6个环境组；重复seed不增加独立对象/环境支持。多跨度重叠预测同一时间标签产生多个误差记录，不能当成独立样本。对象等权体现预定估计目标，不自动带来独立性或低方差。',
   '对象72、229在本混合mask下贡献1731和1515条合并记录，合计3246/3833=84.6856%，对象等权占2/11=18.1818%。这解释两类权重可能有方向差异，不能删去密集对象使结果转正。下表列每次配对、每变量的完整对象贡献；分层指标另见CSV。MSE贡献可加，RMSE百分比不可直接相加。']
  if (O/'object_attribution.csv').exists():
   a=pd.read_csv(O/'object_attribution.csv');L.append(table(a[a.actual=='observed_value'][['scenario','training_seed','variable','object_id','group_id','n','pooled_weight','object_weight','object_RMSE_gain_pct','contribution_pooled','contribution_object_equal']]))
  if (O/'baseline_metrics_common_subset.csv').exists():
   base=pd.read_csv(O/'baseline_metrics_common_subset.csv',dtype={'horizon':str});L += ['持久性/同12步相位季节基线使用起点前60步真实可见历史，缺基线不插值/兜底；与模型在同一可用子集配对，覆盖率见baseline_coverage.csv。Csurf有12步模拟周期，必须保留季节基线；Crebar/Damage季节项仅为诊断。',table(base[(base.horizon=='all')&(base.actual=='observed_value')][['scenario','training_seed','model','variable','weighting','baseline','n_pairs','RMSE','baseline_RMSE','model_gain_pct']])]
  if (O/'convergence_checks.csv').exists():L += ['1%稳定性只作诊断：',table(pd.read_csv(O/'convergence_checks.csv'))]
  if (O/'figures/learning_curves.png').exists():L.append('![全部组合学习曲线](figures/learning_curves.png)')
  L.append('独立逐点指标复算：'+cpu_eval+'。'+(json.dumps(read('independent_recompute_result.json'),ensure_ascii=False) if (O/'independent_recompute_result.json').exists() else '详见错误日志，未确认时不声称全部复算通过。'))
 else:L.append('评估未正常完成，指标不填造；已完成模型和预测保留，详见evaluation_failure.json及logs。')
 L += ['## 7. 未解决的论文验证事项',
 '当前仅一个潜在模拟人口、一种混合观测场景，两档浓度测量噪声。没有因此完成五种观测情景、独立人口复现或真实工程验证。尚缺更多独立环境/对象、独立人口、五场景完整训练、物理浓度标定、实际日历时间可用性、可靠的环境层面不确定性和有效最终测试链。',
 '参考来自同环境其他对象的年龄对齐历史，假定网络共享与环境归属可得；模型年龄因果检查通过不等于真实日历部署证明。G5/G0含多个变化，不能当纯参考效应；G5/noRef是主要参考消融。Damage饱和及参考缺失条件仍需分层解释，完整指标CSV保留这些分层。',
 '测试集本阶段训练/评估次数为0，只加载此前test动态值已被清空的审阅数据和验证预测。历史全项目测试访问仍未完全证实，因此不将本轮验证结果写成独立最终测试。训练更多seed不会修复该缺口。所有54即使完成也不等于SCI发表要求；不存在“所有变量必须改善”或达到文献某个RMSE即可发表的标准。',
 '本研究阶段基于先前6次验证及稳定性诊断获批，结果应称探索性扩展而非完全未看结果的确认性检验。保留全部负结果、失败尝试和未完成项，不根据测试或验证结果重挑模型/seed。',
 '## 8. 文件、状态与复现',
 '配置/授权：protocol.json、authorization.json；历史来源：provenance/；运行清单：run_manifest.json；GPU证据：gpu_preflight.json、gpu_training_evidence.jsonl；训练曲线：training_log.jsonl；逐点预测：point_predictions.csv.gz和predictions/*.npz；全部指标：metrics.csv、paired_improvements.csv、all_combinations_comparison.csv；每15分钟状态：status_15min.json；控制器事件：controller_events.jsonl；最终状态：final_status.json；审阅包：PAPER2_FORMAL_MATRIX_REVIEW_PACKAGE.zip。PT检查点和缓存留在本地及已记录只读来源，不纳入ZIP，防止审阅包过大。',
 '异常中断且没有final_status时，使用同一Python执行controller.py；OS锁及进程检查防重复，完成项按SHA验证后跳过。若已有最终停止状态，不自行清除标志或延长预算；需另行授权。报告仅重建无需训练：',
 '```powershell',f"& 'C:\\Python314\\python.exe' -X utf8 -B '{O/'evaluate.py'}'",f"& 'C:\\Python314\\python.exe' -X utf8 -B '{O/'recompute.py'}'",f"& 'C:\\Python314\\python.exe' -X utf8 -B '{O/'final_diagnostics.py'}'",f"& 'C:\\Python314\\python.exe' -X utf8 -B '{O/'formal_report.py'}'",'```',
 '后台由本机Python控制器执行、每15分钟写本地状态并自动收尾，不依赖Codex对话继续，也不代表Codex在持续人工监控。']
 for name in ['controller_failure.json','evaluation_failure.json']:
  if (O/name).exists():L.append('异常记录`'+name+'`：\n\n```text\n'+(O/name).read_text(encoding='utf-8')+'\n```')
 (O/'PAPER2_FORMAL_MATRIX_REPORT_ZH.md').write_text('\n\n'.join(L)+'\n',encoding='utf-8')
 write('report_complete.json',dict(time=now(),completed=len(done),reused=len(reused),new_complete=len(fresh),failed=len(failed),unfinished=len(unfinished),report=str(O/'PAPER2_FORMAL_MATRIX_REPORT_ZH.md'),test_evaluations=0));print('REPORT_SAVED',O/'PAPER2_FORMAL_MATRIX_REPORT_ZH.md',flush=True)
if __name__=='__main__':main()

"""Independent gated final test; never imported by training/selection."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from common_run import *
import torch
from torch.utils.data import TensorDataset,DataLoader
from adapter import create_model,pack,predict
from data_access import prepare

def main():
 started=time.time();cfg=verify_frozen();state=read(OUT/'queue_state.json')
 assert len(state['tasks'])==15 and all(t['status']=='completed' for t in state['tasks'])
 frozen=OUT/'fixed_checkpoint_manifest.csv';assert sha(frozen)==(OUT/'fixed_checkpoint_manifest.sha256').read_text().strip()
 manifest=pd.read_csv(frozen);assert len(manifest)==15 and not manifest.duplicated(['seed','method']).any()
 for r in manifest.itertuples():assert sha(r.path)==r.sha256
 assert sha(OUT/'evaluation_protocol.json')==cfg['evaluation_protocol_sha256']
 assert torch.cuda.is_available();torch.cuda.set_device(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=True)
 # Explicit privileged reader is imported only after all15 checkpoints are frozen.
 sys.path.insert(0,str(DATA));from evaluation_only import EvaluationReader;sys.path.pop(0)
 dest=OUT/'evaluation';dest.mkdir(exist_ok=True);metrics=[];cellmetrics=[];sources=[];prediction_files=[];align=[]
 for seed in SEEDS:
  seed_dir=DATA/f'seed_{seed}'
  paths=[seed_dir/'queries/test.npz',seed_dir/'donor_provenance/test_matched_basket.npz',seed_dir/'donor_provenance/test_wrong_basket.npz',DATA/'isolated_evaluation'/f'seed_{seed}'/'test_truth.npz',DATA/'evaluation_only.py']
  sources.extend(verify_paths(paths));cache,stats,schema,prep_seconds=prepare(seed,('test',));c=cache['test']
  truth=EvaluationReader(paths[3],purpose='offline_test_evaluation').a
  for key in ['object_id','forecast_origin','window_id']:assert np.array_equal(c[key],truth[key])
  assert np.array_equal(truth['horizons'],[1,2,3]) and np.array_equal(truth['target_channels'],TARGETS) and int(truth['dataset_seed'])==seed
  y=truth['y_true'];assert y.shape==(10680,3,3) and np.isfinite(y).all()
  align.append(dict(seed=seed,queries=len(y),objects=len(np.unique(c['object_id'])),cells=len(np.unique(c['cell'])),residuals_per_target=len(y)*3,shared_truth_and_query=True))
  for method in METHODS:
   row=manifest[(manifest.seed==seed)&(manifest.method==method)].iloc[0];model=create_model(schema);checkpoint=torch.load(row.path,map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['model_state']);model.eval();predictions=[]
   ds=TensorDataset(*[torch.from_numpy(c[k]) for k in ['encoder','decoder','static',method,'target','mask','window_id']]);dl=DataLoader(ds,batch_size=128,shuffle=False,num_workers=0,pin_memory=True)
   begin=time.perf_counter();seen=[]
   with torch.no_grad():
    for b in dl:
     x,_,_,ids=pack(b,stats);p=predict(model,x);assert torch.isfinite(p).all();predictions.append(p.cpu().numpy());seen.extend(ids.tolist())
   torch.cuda.synchronize();inference_seconds=time.perf_counter()-begin;assert np.array_equal(seen,c['window_id'])
   normalized=np.concatenate(predictions);scale=np.array(stats['target']);pred=normalized.astype(np.float64)*scale[:,1]+scale[:,0];res=pred-y
   fp=dest/f'seed_{seed}_{method}_predictions.npz'
   values=dict(dataset_seed=np.array(seed),method=np.array(method),prediction=pred,truth=y,object_id=c['object_id'],cell=c['cell'],window_id=c['window_id'],forecast_origin=c['forecast_origin'],horizon=np.array([1,2,3]),target=np.array(TARGETS),units=np.array('simulation units'))
   if fp.exists():
    previous=load(fp);assert all(np.array_equal(previous[k],v) for k,v in values.items()),'Existing test output differs; stop, do not choose favorable version'
   else:np.savez_compressed(fp,**values)
   prediction_files.append(dict(seed=seed,method=method,path=str(fp),sha256=sha(fp),inference_seconds=inference_seconds,checkpoint_sha256=row.sha256))
   n=len(y);frame=pd.DataFrame(dict(seed=seed,method=method,partition='test',cell=np.repeat(c['cell'],9),object_id=np.repeat(c['object_id'],9),window_id=np.repeat(c['window_id'],9),forecast_origin=np.repeat(c['forecast_origin'],9),horizon=np.tile(np.repeat([1,2,3],3),n),target=np.tile(TARGETS,n*3),y_true=y.reshape(-1),y_pred=pred.reshape(-1),units='simulation units'))
   frame.to_csv(dest/f'seed_{seed}_{method}_predictions.csv.gz',index=False,compression='gzip',float_format='%.17g')
   for j,target in enumerate(TARGETS):
    for horizon in [1,2,3,'pooled']:
     r=res[:,:,j] if horizon=='pooled' else res[:,horizon-1,j]
     metrics.append(dict(seed=seed,method=method,target=target,horizon=horizon,RMSE=float(np.sqrt(np.mean(r*r))),MAE=float(np.mean(abs(r))),residual_count=r.size,units='simulation units',experiment='D00 formal extended incomplete'))
     for cell in np.unique(c['cell']):
      rr=r[c['cell']==cell];cellmetrics.append(dict(seed=seed,method=method,cell=int(cell),target=target,horizon=horizon,RMSE=float(np.sqrt(np.mean(rr*rr))),MAE=float(np.mean(abs(rr))),residual_count=rr.size,units='simulation units'))
   del model,checkpoint,p,x;torch.cuda.empty_cache()
 m=pd.DataFrame(metrics);csvwrite(dest/'metrics_by_seed_target_horizon.csv',metrics);csvwrite(dest/'metrics_by_seed_cell_target_horizon.csv',cellmetrics);csvwrite(dest/'alignment_checks.csv',align);csvwrite(dest/'prediction_manifest.csv',prediction_files);csvwrite(dest/'test_source_hashes.csv',sources)
 pairs=[]
 for seed in SEEDS:
  for target in TARGETS:
   for horizon in [1,2,3,'pooled']:
    d=m[(m.seed==seed)&(m.target==target)&(m.horizon==horizon)].set_index('method')
    for treatment,control in [('matched_basket','self_only'),('matched_basket','wrong_basket'),('wrong_basket','self_only')]:
     a=float(d.loc[control,'RMSE']);b=float(d.loc[treatment,'RMSE']);pairs.append(dict(seed=seed,target=target,horizon=horizon,treatment=treatment,control=control,contrast=treatment+'_vs_'+control,control_RMSE=a,treatment_RMSE=b,absolute_RMSE_reduction=a-b,improvement_percent=100*(a-b)/a if a else None,relative_unstable=a<1e-12,units='simulation units'))
 p=pd.DataFrame(pairs);p.to_csv(dest/'paired_improvements.csv',index=False);aggregate=[]
 for (target,horizon,contrast),g in p.groupby(['target','horizon','contrast'],sort=False):
  z=g.improvement_percent.to_numpy();aggregate.append(dict(target=target,horizon=horizon,contrast=contrast,mean_improvement_percent=float(z.mean()),sample_SD=float(z.std(ddof=1)),min=float(z.min()),max=float(z.max()),positive_seeds=int((z>0).sum()),n_seeds=len(z)))
 csvwrite(dest/'aggregate_summary.csv',aggregate)
 arms=m.groupby(['method','target','horizon'],sort=False).agg(mean_RMSE=('RMSE','mean'),sample_SD_RMSE=('RMSE','std'),mean_MAE=('MAE','mean')).reset_index();arms.to_csv(dest/'arm_aggregate_summary.csv',index=False)
 # No tests/bootstrap: descriptive seed-level summaries, never independent-window inference.
 histories=[]
 for task in state['tasks']:
  f=OUT/f"seed_{task['seed']}"/task['method'];histories.extend(read(f/'history.json'))
 flat=[{k:v for k,v in h.items() if not isinstance(v,list)} for h in histories];csvwrite(OUT/'training_history.csv',flat)
 component=[]
 for h in histories:
  for j,target in enumerate(TARGETS):
   for hi in range(3):component.append(dict(seed=h['seed'],method=h['method'],epoch=h['epoch'],target=target,horizon=hi+1,validation_SSE_standardized=h['validation_sse'][hi][j],validation_count=h['validation_count'][hi][j],validation_RMSE_standardized=float(np.sqrt(h['validation_sse'][hi][j]/h['validation_count'][hi][j]))))
 csvwrite(OUT/'validation_components.csv',component);verify_frozen()
 evaluation_status=dict(completed=True,completed_at=now(),seconds=time.time()-started,models=15,queries_per_seed=10680,test_checkpoint_manifest_sha256=sha(frozen),training_sources_unchanged=True,units='simulation units');write(dest/'evaluation_status.json',evaluation_status)
 def table(rows,cols):return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(r.get(k,'')) for k in cols)+' |' for r in rows])
 pooled=[r for r in aggregate if r['horizon']=='pooled'];events=list(OUT.glob('failure_*.json'));resume=(OUT/'recovery_events.jsonl').read_text() if (OUT/'recovery_events.jsonl').exists() else '无'
 txt=['# Stage5B D00正式GPU训练报告',f'完成15/15；时间{now()}；从首次队列启动至测试结束{(time.time()-state["started_unix"])/3600:.3f}小时。',
 '## 范围与协议','五正式seed613、827、1031、1217、1459；每seed保留500对象、720模型月D00共同异质记录。只用原B对象监督，其他可见A/B记录可作donor。60月自身历史，未来1/2/3月XYZ；年龄/720实入TFT。三方法相同159085参数、同seed初始权重及epoch顺序；self参考常量，matched同cell其他9对象，wrong同分区固定错cell9对象。原32点、原模型与原结果未修改；本轮是扩展不完整记录实验，不等同旧四A AB参考。',
 '复用Stage5A逐字adapter与Stage4B冻结scaler/损失；float32、batch128、Adam .001、clip .5；100轮上限、patience10、min_delta0。完整可见验证标签累计9组SSE/count计算等权masked RMSE；严格下降选best。没有完整验证真值选模。全部15项结束并冻结checkpoint清单后才打开独立测试包，未用测试结果重训或选择。',
 '## 各次训练停止与最佳轮次',table(manifest.to_dict('records'),['seed','method','stopped_epoch','best_epoch','best_validation_metric','stop_reason']),
 '## 训练与恢复',f'失败记录数{len(events)}；恢复记录：{resume}。每epoch原子last含model/Adam/scheduler、早停、Python/NumPy/CPU-CUDA RNG及下一epoch顺序规则；断点按完整epoch恢复，不选多次运行最优。CUDA已有确定性警告保留，不承诺跨次GPU运行位级一致。',
 '## 测试主表：三步合并相对改善',table(pooled,['target','contrast','mean_improvement_percent','sample_SD','positive_seeds','n_seeds']),
 '各seed/目标/H+1、H+2、H+3及合并的RMSE、MAE见evaluation/metrics_by_seed_target_horizon.csv；合并指标从所有残差计算，非horizon RMSE平均。平均改善先逐seed计算再均值，样本SD采用ddof1。负结果全部保留。NPZ和长表保留seed/cell/object/window/origin/horizon/target。单位为simulation units。',
 '## 导师目标对应的描述性结论']
 for r in pooled:
  txt.append(f"{r['target']}，{r['contrast']}：五seed平均改善{r['mean_improvement_percent']:.3f}%，SD{r['sample_SD']:.3f}，正向{r['positive_seeds']}/5。" )
 txt.extend(['本轮检验共同存在年龄、频率、随机/连续缺失与变量子集差异时，额外可见关联记录是否提高预测。结果仅支持上述固定D00合成协议下的描述性比较；不预设matched优于self/wrong，不把三目标或所有年龄均获益作为结论。',
 '## 限制','五种子对应再生成总体/划分/训练的变化；对象窗口与horizon相互重叠，不是独立物理重复。本轮不报告p值或置信区间。matched/wrong实际可用量及陈旧程度不同，不能将差异全部归于物理匹配因果作用。Damage饱和、年度混叠、月度约定未物理校准和重建前缀来源限制保留。完整测试noisy仅离线评价；有限三个目标和固定缺失分配不证明普遍真实桥梁有效性。',
 '## 可追溯文件','formal_config.json及SHA；source_manifest_sha256.csv；fixed_checkpoint_manifest.csv及SHA；各seed/method的last/best、epoch JSON、history和training.log；progress历史；evaluation预测/指标；README复现及恢复命令。'])
 (OUT/'stage5b_formal_gpu_report.md').write_text('\n\n'.join(txt),encoding='utf-8')
 csvwrite(OUT/'result_manifest_sha256.csv',[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(OUT.rglob('*')) if f.is_file() and f.suffix not in ['.tmp'] and f.name not in ['result_manifest_sha256.csv','queue.lock','progress.json','progress.md','queue_state.json','stdout.log','stderr.log','progress_history.jsonl'] and 'progress_history' not in f.parts])
 print('15 frozen models evaluated; report complete',flush=True)
if __name__=='__main__':main()

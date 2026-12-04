"""Post-completion read-only numeric verification; no training or inference."""
from common_run import *
cfg=verify_frozen();state=read(OUT/'queue_state.json');ev=read(OUT/'evaluation/evaluation_status.json')
assert state['status']=='completed' and ev['completed'] and len(state['tasks'])==15
manifest=pd.read_csv(OUT/'result_manifest_sha256.csv');bad=[]
for r in manifest.itertuples():
 if sha(r.path)!=r.sha256:bad.append(r.path)
assert not bad,bad
fixed=OUT/'fixed_checkpoint_manifest.csv';assert sha(fixed)==(OUT/'fixed_checkpoint_manifest.sha256').read_text().strip()==ev['test_checkpoint_manifest_sha256']
metrics=pd.read_csv(OUT/'evaluation/metrics_by_seed_target_horizon.csv',dtype={'horizon':str});aggregate=pd.read_csv(OUT/'evaluation/aggregate_summary.csv',dtype={'horizon':str})
assert len(metrics)==180 and len(aggregate)==36
values={};alignment=[];completed=[]
for seed in SEEDS:
 reference=None;orders={};initial=set()
 for method in METHODS:
  task=next(t for t in state['tasks'] if t['seed']==seed and t['method']==method);folder=OUT/f'seed_{seed}'/method
  assert sha(folder/'best.pt')==task['best_sha256'] and sha(folder/'last.pt')==task['last_sha256']
  history=read(folder/'history.json');assert len(history)==task['last_completed_epoch']
  best_index=int(np.argmin([h['validation_metric'] for h in history]));assert history[best_index]['epoch']==task['best_epoch']
  assert len(history)-task['best_epoch']==10 and task['bad_epochs']==10
  initial.add(task['initial_weight_sha256'])
  for h in history:
   if h['epoch'] in orders:assert orders[h['epoch']]==h['order_sha256']
   orders[h['epoch']]=h['order_sha256']
  a=load(OUT/'evaluation'/f'seed_{seed}_{method}_predictions.npz')
  if reference is None:reference=a
  else:
   for key in ['truth','object_id','cell','window_id','forecast_origin','horizon','target']:assert np.array_equal(reference[key],a[key])
  assert a['prediction'].shape==a['truth'].shape==(10680,3,3)
  residual=a['prediction']-a['truth'];assert np.isfinite(residual).all()
  for j,target in enumerate(TARGETS):
   for horizon in ['1','2','3','pooled']:
    r=residual[:,:,j] if horizon=='pooled' else residual[:,int(horizon)-1,j]
    rmse=float(np.sqrt(np.mean(r*r)));mae=float(np.mean(abs(r)));values[seed,method,target,horizon]=rmse
    row=metrics[(metrics.seed==seed)&(metrics.method==method)&(metrics.target==target)&(metrics.horizon==horizon)].iloc[0]
    assert np.isclose(rmse,row.RMSE,rtol=1e-12,atol=1e-12) and np.isclose(mae,row.MAE,rtol=1e-12,atol=1e-12)
  completed.append(dict(seed=seed,method=method,epochs=len(history),best_epoch=task['best_epoch']))
 assert len(initial)==1
 alignment.append(dict(seed=seed,queries=10680,objects=len(np.unique(reference['object_id'])),cells=len(np.unique(reference['cell'])),exact_three_method_alignment=True))
for row in aggregate.itertuples():
 treatment,control=row.contrast.split('_vs_');z=np.array([100*(values[s,control,row.target,row.horizon]-values[s,treatment,row.target,row.horizon])/values[s,control,row.target,row.horizon] for s in SEEDS])
 assert np.isclose(z.mean(),row.mean_improvement_percent,rtol=1e-12,atol=1e-12) and np.isclose(z.std(ddof=1),row.sample_SD,rtol=1e-12,atol=1e-12) and int((z>0).sum())==row.positive_seeds
status=dict(checked_at=now(),passed=True,result_manifest_files_verified=len(manifest),source_manifest_files_verified=len(pd.read_csv(OUT/'source_manifest_sha256.csv')),frozen_config_sha256=sha(OUT/'formal_config.json'),frozen_checkpoint_manifest_sha256=sha(fixed),models=15,metrics_recomputed=180,aggregate_rows_recomputed=36,alignment=alignment,checkpoint_and_early_stopping_verified=True,within_seed_initial_weights_and_epoch_orders_identical=True,CSV_tolerance=dict(rtol=1e-12,atol=1e-12),numeric_basis='Saved ordinary-evaluation predictions; no inference or training rerun',script_sha256=sha(Path(__file__)))
write(OUT/'completion_validation.json',status)
print(json.dumps(status,ensure_ascii=True))

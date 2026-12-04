from build import *
status=json.loads((O/'training_status.json').read_text());assert status['completed'];checks=[]
sourcehash=json.loads((O/'execution_sources_sha256.json').read_text())
for name in ['build.py','prepare.py','train.py','adapter.py']:
 assert sha(O/name)==sourcehash[name]
checks.append(dict(check='frozen_generation_input_training_code_unchanged',passed=True))
for manifest,output in [('old_files_sha256.csv','old_files_hash_final.csv'),('input_manifest_sha256.csv','input_hash_final.csv')]:
 rows=[]
 for r in pd.read_csv(O/manifest).itertuples():
  p=Path(r.path);h=sha(p) if p.exists() else None;rows.append(dict(path=str(p),before=r.sha256,after=h,unchanged=h==r.sha256))
 csv(output,rows);checks.append(dict(check=manifest+'_unchanged',passed=all(x['unchanged'] for x in rows),files=len(rows)));assert checks[-1]['passed']
for name in ['data_checks.csv','integration_checks.csv','additional_data_checks.csv']:
 d=pd.read_csv(O/name);checks.append(dict(check=name,passed=bool(d.passed.all()),checks=len(d)));assert checks[-1]['passed']
h=pd.read_csv(O/'training_history.csv');params=pd.read_csv(O/'model_parameters.csv')
for init in params.init_seed.unique():
 pp=params[(params.init_seed==init)&(params.arm!='G55')];assert pp.initial_weight_sha256.nunique()==1 and pp.parameters.nunique()==1
 a=h[(h.init_seed==init)&(h.arm=='G0')];b=h[(h.init_seed==init)&(h.arm=='G2')];x=a.merge(b,on='update',suffixes=('_0','_2'));assert (x.order_sha256_0==x.order_sha256_2).all()
checks.append(dict(check='G0_G2_G5_same_initial_weights_G0_G2_same_batch_order',passed=True))
alignment=pd.read_csv(O/'validation_alignment.csv');assert alignment.common_T_keys_truth_mask_equal.all();checks.append(dict(check='all_validation_T_keys_truth_mask_equal',passed=True))
metrics=pd.read_csv(O/'metrics_by_arm_target.csv');assert set(metrics.arm)=={'G0','G2','G5','G55'}
metricchecks=[]
for key,g in metrics.groupby(['init_seed','arm','group','target']):
 pooled=g[g.horizon=='pooled'].iloc[0];hs=g[g.horizon!='pooled'];n=hs.valid_residuals.sum()
 assert int(n)==int(pooled.valid_residuals)
 if n:
  rm=np.sqrt((hs.RMSE**2*hs.valid_residuals).sum()/n);ma=(hs.MAE*hs.valid_residuals).sum()/n
  assert np.isclose(rm,pooled.RMSE,rtol=1e-12,atol=1e-14) and np.isclose(ma,pooled.MAE,rtol=1e-12,atol=1e-14)
 metricchecks.append(dict(init_seed=key[0],arm=key[1],group=key[2],target=key[3],pooled_count=int(n),pooled_residual_aggregation_verified=True))
csv('metric_consistency_checks.csv',metricchecks);checks.append(dict(check='pooled_RMSE_from_weighted_SSE_not_mean_horizon_RMSE',passed=True))
budget=json.loads((O/'budget_frozen.json').read_text());assert len(status['runs'])==4*len(budget['initializations']);assert h['update'].max()<=budget['max_optimizer_updates']
checks.append(dict(check='all_frozen_runs_complete_no_extra_runs',passed=True,runs=len(status['runs'])))
csv('final_qa.csv',checks);write('completion_status.json',dict(completed=True,time=now(),runs=len(status['runs']),seconds=status['elapsed_seconds'],old_inputs_unchanged=True,retained_test_evaluated=False,formal_queue_started=False,checks=checks))
progress=dict(timestamp=now(),completed=True,completed_models=len(status['runs']),remaining_seconds=0,training_seconds=status['elapsed_seconds'],report='quick_direction_report_zh.md',QA='final_qa.csv',retained_test_evaluated=False)
write('progress.json',progress);(O/'progress.md').write_text('# Completed development comparison\n\n'+json.dumps(progress,ensure_ascii=False,indent=2),encoding='utf-8')
with (O/'progress_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(progress)+'\n')
# Derived convenience view; the original two-stage configuration files remain immutable.
write('effective_config.json',dict(data_model=json.loads((O/'frozen_config.json').read_text()),timed_training_budget=budget,authoritative_files=['frozen_config.json','budget_frozen.json']))
rows=[]
for p in O.rglob('*'):
 if p.is_file() and p.name not in ['output_manifest_sha256.csv']:rows.append(dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)))
csv('output_manifest_sha256.csv',rows)
print('FINAL_QA',json.dumps(checks),flush=True)

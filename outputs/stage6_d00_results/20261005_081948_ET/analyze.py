"""Stage6: saved-prediction analysis only; no torch/model imports or inference."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=Path(r'D:\P2_0927_01')
B5=ROOT/'outputs/tft_formal_gpu/20261004_200259_ET'
B4=ROOT/'outputs/incomplete_dataset_build/20261004_192231_ET'
DESIGN=ROOT/'outputs/incomplete_experiment_design/20261004_190145_ET'
SOURCE=ROOT/'outputs/extended_monthly_source/20261004_184616_ET'
SEEDS=[613,827,1031,1217,1459]
METHODS=['self_only','matched_basket','wrong_basket']
TARGETS=['Csurf','Crebar','Damage']
HORIZONS=['1','2','3','pooled']
GROUPS={'assigned_age_band':['1-240','241-480','481-720'],'observation_interval':['1','6','12'],'measured_variable_count':['2','3'],'target_in_measured_subset':['yes','no']}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig',na_rep='NA',float_format='%.17g')
def metric_row(seed,method,target,horizon,a,take,dimension='overall',group='all'):
 j=TARGETS.index(target);p=a['prediction'][take,:,j];y=a['truth'][take,:,j]
 if horizon!='pooled':p=p[:,int(horizon)-1];y=y[:,int(horizon)-1]
 n=int(take.sum());d=p-y;assert np.isfinite(d).all()
 ages=a['forecast_origin'][take]+1
 return dict(seed=seed,method=method,target=target,horizon=horizon,dimension=dimension,group=group,RMSE=float(np.sqrt(np.mean(d*d))) if n else np.nan,MAE=float(np.mean(abs(d))) if n else np.nan,seed_count=int(n>0),cell_count=len(np.unique(a['cell'][take])),object_count=len(np.unique(a['object_id'][take])),window_count=n,effective_residual_count=d.size,origin_age_min=int(ages.min()) if n else np.nan,origin_age_max=int(ages.max()) if n else np.nan,truth_mean=float(y.mean()) if n else np.nan,truth_SD=float(y.std()) if n else np.nan,truth_zero_fraction=float(np.mean(y==0)) if n else np.nan,truth_min=float(y.min()) if n else np.nan,truth_max=float(y.max()) if n else np.nan,units='simulation units',evaluation_mask='all finite complete test noisy truth; no visible-label filtering',stage='D00 formal' if dimension=='overall' else 'post-test exploratory subgroup')
def pairs(frame):
 out=[]
 for keys,g in frame.groupby(['seed','target','horizon','dimension','group'],sort=False):
  seed,target,horizon,dimension,group=keys;d=g.set_index('method');assert len(d)==3
  for field in ['cell_count','object_count','window_count','effective_residual_count','origin_age_min','origin_age_max']:
   vals=d[field].dropna().to_numpy();assert not len(vals) or np.all(vals==vals[0]),'Unequal subgroup support'
  for control in ['self_only','wrong_basket']:
   for metric in ['RMSE','MAE']:
    c=float(d.loc[control,metric]);m=float(d.loc['matched_basket',metric]);valid=np.isfinite(c) and np.isfinite(m) and c!=0
    out.append(dict(seed=seed,target=target,horizon=horizon,dimension=dimension,group=group,metric=metric,contrast='matched_vs_'+('self' if control=='self_only' else 'wrong'),control=control,treatment='matched_basket',control_error=c,matched_error=m,absolute_error_reduction=c-m,improvement_percent=100*(c-m)/c if valid else np.nan,relative_defined=valid,undefined_reason='zero denominator' if c==0 else ('no support' if not np.isfinite(c) else ''),cell_count=int(d.loc[control,'cell_count']),object_count=int(d.loc[control,'object_count']),window_count=int(d.loc[control,'window_count']),effective_residual_count=int(d.loc[control,'effective_residual_count']),origin_age_min=d.loc[control,'origin_age_min'],origin_age_max=d.loc[control,'origin_age_max'],units='simulation units',stage='D00 formal' if dimension=='overall' else 'post-test exploratory subgroup'))
 return pd.DataFrame(out)
def aggregate_pairs(p):
 rows=[]
 for keys,g in p.groupby(['target','horizon','dimension','group','metric','contrast'],sort=False):
  z=g.improvement_percent.dropna().to_numpy();rows.append(dict(zip(['target','horizon','dimension','group','metric','contrast'],keys))|dict(mean_improvement=float(z.mean()) if len(z) else np.nan,sample_SD=float(z.std(ddof=1)) if len(z)>1 else np.nan,min=float(z.min()) if len(z) else np.nan,max=float(z.max()) if len(z) else np.nan,positive_seeds=int((z>0).sum()),effective_seeds=len(z),total_seeds=5,window_count_sum=int(g.window_count.sum()),residual_count_sum=int(g.effective_residual_count.sum()),statistical_unit='seed; same cell_id across seeds not same physical cell'))
 return pd.DataFrame(rows)
def aggregate_arms(m):
 rows=[]
 for keys,g in m.groupby(['target','horizon','dimension','group','method'],sort=False):
  for metric in ['RMSE','MAE']:
   z=g[metric].dropna().to_numpy();rows.append(dict(zip(['target','horizon','dimension','group','method'],keys))|dict(metric=metric,mean_error=float(z.mean()) if len(z) else np.nan,sample_SD=float(z.std(ddof=1)) if len(z)>1 else np.nan,effective_seeds=len(z),units='simulation units'))
 return pd.DataFrame(rows)
def main():
 assert not (OUT/'main_metrics.csv').exists(),'Preserve prior run; reproduce in a new independent directory'
 assert read(B5/'queue_state.json')['status']=='completed' and read(B5/'evaluation/evaluation_status.json')['completed']
 protocol=read(B5/'evaluation_protocol.json');cfg5=read(B5/'formal_config.json')
 assert sha(B5/'evaluation_protocol.json')==cfg5['evaluation_protocol_sha256']
 assert sha(B5/'formal_config.json')==(B5/'formal_config.sha256').read_text().strip()
 assert sha(B5/'fixed_checkpoint_manifest.csv')==(B5/'fixed_checkpoint_manifest.sha256').read_text().strip()
 before=[];expected5=dict(zip((f5:=pd.read_csv(B5/'result_manifest_sha256.csv')).path,f5.sha256));expected4=dict(zip((f4:=pd.read_csv(B4/'dataset_manifest.csv')).path,f4.sha256))
 inputs=[B5/n for n in ['stage5b_formal_gpu_report.md','formal_config.json','evaluation_protocol.json','evaluate.py','fixed_checkpoint_manifest.csv','completion_validation.json','result_manifest_sha256.csv']]+[B5/'evaluation'/n for n in ['metrics_by_seed_target_horizon.csv','aggregate_summary.csv','paired_improvements.csv','prediction_manifest.csv','evaluation_status.json']]+[DESIGN/'recommended_design_config.json',B4/'feature_schema.json',B4/'method_comparison_protocol.md',SOURCE/'damage_saturation_summary.csv',SOURCE/'damage_saturation_monthly.csv']
 for seed in SEEDS:
  inputs.extend(B5/'evaluation'/f'seed_{seed}_{method}_predictions.npz' for method in METHODS)
  inputs.extend([B4/f'seed_{seed}'/'visible/object_plans.csv',B4/f'seed_{seed}'/'queries/test.npz',B4/'isolated_evaluation'/f'seed_{seed}'/'test_truth.npz'])
  inputs.extend(B4/f'seed_{seed}'/'donor_provenance'/f'test_{method}.npz' for method in METHODS[1:])
 for p in inputs:
  h=sha(p);expected=(expected5|expected4).get(str(p));assert expected is None or h==expected,f'Input hash mismatch: {p}'
  before.append(dict(path=str(p),bytes=p.stat().st_size,sha256=h,role='saved_prediction' if p.name.endswith('_predictions.npz') else 'truth' if p.name=='test_truth.npz' else 'metadata_protocol_or_existing_diagnostic',historical_manifest_verified=expected is not None))
 save('input_manifest.csv',before)
 config=dict(created_at=datetime.datetime.now().astimezone().isoformat(),source_stage5b=str(B5),seeds=SEEDS,methods=METHODS,targets=TARGETS,unit='simulation units',metric_authority='Saved ordinary-evaluation NPZ float64 predictions and complete test noisy truth',original_percentages_metric='RMSE',formula='100*(control_error-matched_error)/control_error',pooling='sqrt(mean(all squared residuals over windows and3 horizons))',aggregate='mean of seed-level metrics/improvements, sample SD ddof1, positive seed count; no CI or significance',zero_denominator='undefined, no epsilon',evaluation_mask='all finite complete test truth, shared among methods; independent of input masks',groups=GROUPS,age_group_rule='object assigned record_start/record_end, not outcome-selected or re-binned by forecast age',group_status='post-test exploratory, one dimension at a time',plots='fixed three figures; all5seed points; PNG and vectorPDF; SD is notCI',source_manifest_sha256=sha(OUT/'input_manifest.csv'),script_sha256={p.name:sha(p) for p in OUT.glob('*.py')})
 write(OUT/'analysis_config.json',config);(OUT/'analysis_config.sha256').write_text(sha(OUT/'analysis_config.json')+'\n')
 mainrows=[];subrows=[];checks=[];supports=[];donors=[];object_records=[];legacy=pd.read_csv(B5/'evaluation/metrics_by_seed_target_horizon.csv',dtype={'horizon':str});legacyagg=pd.read_csv(B5/'evaluation/aggregate_summary.csv',dtype={'horizon':str});differences=[]
 for seed in SEEDS:
  plan=pd.read_csv(B4/f'seed_{seed}'/'visible/object_plans.csv').set_index('original_object_id',drop=False);assert len(plan)==500 and plan.index.is_unique
  q=load(B4/f'seed_{seed}'/'queries/test.npz');truth=load(B4/'isolated_evaluation'/f'seed_{seed}'/'test_truth.npz');reference=None
  for method in METHODS:
   a=load(B5/'evaluation'/f'seed_{seed}_{method}_predictions.npz');assert int(a['dataset_seed'])==seed and str(a['method'])==method and str(a['units'])=='simulation units'
   assert a['prediction'].dtype==a['truth'].dtype==np.float64 and a['truth'].shape==(10680,3,3)
   assert np.array_equal(a['horizon'],[1,2,3]) and np.array_equal(a['target'],TARGETS)
   assert np.array_equal(a['truth'],truth['y_true']) and np.isfinite(a['truth']).all() and np.isfinite(a['prediction']).all()
   for key in ['object_id','forecast_origin','window_id']:assert np.array_equal(a[key],q[key]) and np.array_equal(a[key],truth[key])
   base=pd.DataFrame({k:a[k] for k in ['cell','object_id','window_id','forecast_origin']});assert not base.duplicated().any()
   meta=plan.loc[a['object_id']].reset_index(drop=True);assert (meta.partition=='test').all() and (meta.kind==1).all() and np.array_equal(meta.cell,a['cell'])
   assert np.all(a['forecast_origin']+1-59>=meta.record_start) and np.all(a['forecast_origin']+1+3<=meta.record_end)
   if reference is None:
    reference=a
    for obj,row in plan[plan.partition=='test'].iterrows():object_records.append(dict(seed=seed,**row.to_dict()))
   else:
    for key in ['cell','object_id','window_id','forecast_origin','horizon','target','truth']:assert np.array_equal(a[key],reference[key])
   checks.append(dict(seed=seed,method=method,queries=len(base),unique_full_records=len(base)*9,objects=base.object_id.nunique(),cells=base.cell.nunique(),prediction_shape=str(a['prediction'].shape),prediction_dtype=str(a['prediction'].dtype),truth_exact_to_isolated_noisy=True,keys_exact=True,evaluation_mask_all_true=True,residuals_per_target=32040,all_targets_residuals=96120))
   for target in TARGETS:
    groups={'assigned_age_band':(meta.record_start.astype(str)+'-'+meta.record_end.astype(str)).to_numpy(),'observation_interval':meta.interval.astype(str).to_numpy(),'measured_variable_count':meta.measured_count.astype(str).to_numpy(),'target_in_measured_subset':np.array(['yes' if target in s.split('|') else 'no' for s in meta.measured_variables])}
    for horizon in HORIZONS:
     row=metric_row(seed,method,target,horizon,a,np.ones(len(base),bool));mainrows.append(row)
     old=legacy[(legacy.seed==seed)&(legacy.method==method)&(legacy.target==target)&(legacy.horizon==horizon)].iloc[0]
     for metric in ['RMSE','MAE']:
      delta=row[metric]-float(old[metric]);differences.append(dict(seed=seed,method=method,target=target,horizon=horizon,metric=metric,recomputed=row[metric],stage5b=float(old[metric]),difference=delta,consistent=np.isclose(row[metric],old[metric],rtol=1e-12,atol=1e-12)))
     for dimension,levels in GROUPS.items():
      for group in levels:subrows.append(metric_row(seed,method,target,horizon,a,groups[dimension]==group,dimension,group))
   if method=='self_only':
    for dimension in GROUPS:
     for group in GROUPS[dimension]:
      if dimension=='target_in_measured_subset':continue
      labels=groups[dimension]
      for level in [group]:
       take=labels==level;ages=a['forecast_origin'][take]+1;supports.append(dict(seed=seed,dimension=dimension,group=level,cells=len(np.unique(a['cell'][take])),objects=len(np.unique(a['object_id'][take])),windows=int(take.sum()),origin_age_min=int(ages.min()) if len(ages) else np.nan,origin_age_max=int(ages.max()) if len(ages) else np.nan))
   if method!='self_only':
    d=load(B4/f'seed_{seed}'/'donor_provenance'/f'test_{method}.npz');assert np.array_equal(d['window_id'],a['window_id'])
    for j,channel in enumerate(['Deff','Jcl']+TARGETS):
     count=d['count'][:,j];stale=d['median_staleness_months'][:,j];donors.append(dict(seed=seed,method=method,channel=channel,queries=len(count),mean_visible_donor_count=float(count.mean()),zero_reference_fraction=float(np.mean(count==0)),mean_staleness_when_available=float(stale[count>0].mean()),median_staleness_when_available=float(np.median(stale[count>0])),staleness_unit='model months',mean_potential_pool=9))
 main=pd.DataFrame(mainrows);sub=pd.DataFrame(subrows);p=pairs(main);sp=pairs(sub);ag=aggregate_pairs(p);sag=aggregate_pairs(sp)
 save('main_metrics.csv',mainrows);save('subgroup_metrics.csv',subrows);p.to_csv(OUT/'paired_improvements.csv',index=False,na_rep='NA',float_format='%.17g');sp.to_csv(OUT/'subgroup_paired_improvements.csv',index=False,na_rep='NA',float_format='%.17g');ag.to_csv(OUT/'aggregate_improvements.csv',index=False,na_rep='NA');sag.to_csv(OUT/'subgroup_aggregate_improvements.csv',index=False,na_rep='NA');aggregate_arms(main).to_csv(OUT/'arm_summary.csv',index=False);aggregate_arms(sub).to_csv(OUT/'subgroup_arm_summary.csv',index=False)
 save('alignment_checks.csv',checks);save('metric_reconciliation.csv',differences);save('subgroup_support.csv',supports);save('test_object_plan_inventory.csv',object_records);save('donor_availability_summary.csv',donors)
 aggregate_checks=[]
 for r in ag[ag.metric=='RMSE'].itertuples():
  old=legacyagg[(legacyagg.target==r.target)&(legacyagg.horizon==r.horizon)&(legacyagg.contrast==('matched_basket_vs_'+('self_only' if r.contrast=='matched_vs_self' else 'wrong_basket')))].iloc[0]
  aggregate_checks.append(dict(target=r.target,horizon=r.horizon,contrast=r.contrast,mean_difference=r.mean_improvement-old.mean_improvement_percent,SD_difference=r.sample_SD-old.sample_SD,positive_count_equal=r.positive_seeds==old.positive_seeds,consistent=bool(np.isclose(r.mean_improvement,old.mean_improvement_percent,rtol=1e-12,atol=1e-12) and np.isclose(r.sample_SD,old.sample_SD,rtol=1e-12,atol=1e-12) and r.positive_seeds==old.positive_seeds)))
 save('aggregate_reconciliation.csv',aggregate_checks)
 assert all(r['consistent'] for r in differences+aggregate_checks),'Metric discrepancy: retained diagnostics, stop publication'
 sat=pd.read_csv(SOURCE/'damage_saturation_summary.csv');sat[sat.seed.isin(SEEDS)].to_csv(OUT/'existing_damage_saturation_summary.csv',index=False)
 month=pd.read_csv(SOURCE/'damage_saturation_monthly.csv');month[(month.seed.isin(SEEDS))&(month.age_months.isin([240,480,720]))].to_csv(OUT/'existing_damage_saturation_at_band_boundaries.csv',index=False)
 design=read(DESIGN/'recommended_design_config.json');save('scenario_implementation_status.csv',[dict(scenario_id=s['id'],purpose=s['purpose'],stage6_status='D00 built/trained/tested; analyzed here' if s['id']=='D00' else 'frozen design only; not built/trained/tested in Stage4B/5B/6') for s in design['scenarios']])
 after=[dict(path=r['path'],sha256_before=r['sha256'],sha256_after=sha(r['path']),unchanged=sha(r['path'])==r['sha256']) for r in before];save('protected_inputs_final.csv',after);assert all(r['unchanged'] for r in after)
 write(OUT/'analysis_status.json',dict(completed=True,metrics_rows=len(main),paired_rows=len(p),subgroup_rows=len(sub),subgroup_paired_rows=len(sp),aligned_prediction_files=15,original_metric='RMSE',reconciliation_passed=True,max_metric_difference=max(abs(r['difference']) for r in differences),all_source_files_unchanged=True,source_files=len(before),inference_performed=False,training_performed=False,subgroup_status='post-test exploratory',unresolved_issues=[]))
 print(ag[(ag.horizon=='pooled')].to_string(index=False))
if __name__=='__main__':main()

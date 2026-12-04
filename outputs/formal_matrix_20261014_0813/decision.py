"""Frozen deterministic continuation decision. Clean metrics never enter gates."""
from common import *

def stability():
 events=pd.DataFrame([json.loads(x) for x in (O/'training_log.jsonl').read_text().splitlines()]);rows=[]
 for row in read('run_manifest.json'):
  if row['status']!='complete':continue
  e=events[events.run==row['run']].drop_duplicates('updates',keep='last').sort_values('updates');end=int(e.updates.max());prior=e[e.updates<=end-500];tail=e[e.updates>=end-500]
  if prior.empty or len(tail)<6:
   improvement=None;slope=None;stable=False
  else:
   before=float(prior.validation_score.min());after=float(e.validation_score.min());improvement=max(0.,100*(before-after)/before)
   slope=float(max(0.,-np.polyfit(tail.updates,tail.validation_score,1)[0]*500/tail.validation_score.mean()*100))
   stable=improvement<=1 and slope<=1
  rows.append(dict(run=row['run'],stage=row['stage'],model=row['model'],updates=end,best_update=row['best_update'],stop_reason=row['stop_reason'],best_improvement_last500_pct=improvement,fitted_decline_last500_pct=slope,operationally_stable=stable))
 csv('convergence_checks.csv',rows);return pd.DataFrame(rows)

def attribution():
 p=pd.read_csv(O/'point_predictions.csv.gz');p=p[p.evaluation_mask];rows=[];loo=[]
 group=['scenario','training_seed','variable']
 for (scenario,ts,var),g in p.groupby(group):
  a=g[g.model=='G5'];b=g[g.model=='G5-noRef'];keys=['object_id','forecast_origin','horizon']
  if a.empty or b.empty:continue
  z=a.merge(b,on=keys,suffixes=('_m','_c'),validate='one_to_one');assert len(z)==len(a)==len(b)
  for actual in ['observed_value','clean_value']:
   assert np.array_equal(z[actual+'_m'],z[actual+'_c']);z['em2']=(z.predicted_value_m-z[actual+'_m'])**2;z['ec2']=(z.predicted_value_c-z[actual+'_c'])**2
   q=z.groupby('object_id').agg(n=('em2','size'),mse_method=('em2','mean'),mse_control=('ec2','mean'),group_id=('group_id_m','first')).reset_index()
   q['object_weight']=1/len(q);q['pooled_weight']=q.n/q.n.sum();q['mse_gain']=q.mse_control-q.mse_method
   q['contribution_object_equal']=q.mse_gain*q.object_weight;q['contribution_pooled']=q.mse_gain*q.pooled_weight
   q['weighting_difference_contribution']=(q.pooled_weight-q.object_weight)*q.mse_gain
   q['object_RMSE_gain_pct']=100*(np.sqrt(q.mse_control)-np.sqrt(q.mse_method))/np.sqrt(q.mse_control)
   for _,r in q.iterrows():rows.append(dict(scenario=scenario,training_seed=int(ts),variable=var,actual=actual,**r.to_dict()))
   for i in q.object_id:
    other=q[q.object_id!=i];cm=np.sqrt(other.mse_method.mean());cc=np.sqrt(other.mse_control.mean())
    loo.append(dict(scenario=scenario,training_seed=int(ts),variable=var,actual=actual,excluded_object=int(i),gain_pct=100*(cc-cm)/cc))
 csv('object_attribution.csv',rows);csv('leave_one_object_out.csv',loo)
 return pd.DataFrame(loo)

def main():
 cfg=read('protocol.json');manifest=read('run_manifest.json');st=stability();loo=attribution();g=pd.read_csv(O/'paired_improvements.csv',dtype={'horizon':str})
 g=g[(g.scope=='all')&(g.horizon=='all')&(g.actual=='observed_value')&(g.weighting=='object_equal')&(g.contrast=='G5_vs_G5-noRef')]
 pre={(r['scenario'],r['training_seed']) for r in manifest if r['stage']=='precheck'}
 g=g[[ (s,t) in pre for s,t in zip(g.scenario,g.training_seed) ]];assert len(g)==6
 positive=[];bad=[];details={}
 for v,a in g.groupby('variable'):
  vals=a.RMSE_gain_pct.to_list();details[v]=vals
  if len(vals)==2 and min(vals)>0:positive.append(v)
  if len(vals)==2 and max(vals)<-5:bad.append(v)
 cpass=len(positive)>=2 and not bad
 sl=st[(st.stage=='precheck')&st.model.isin(['G5','G5-noRef'])]
 bpass=len(sl)==4 and bool(sl.operationally_stable.all())
 numeric=read('independent_recompute_result.json')['passed'];dpass=bool(numeric)
 for v in positive:
  x=loo[(loo.variable==v)&(loo.actual=='observed_value')]
  x=x[[(s,t) in pre for s,t in zip(x.scenario,x.training_seed)]]
  dpass=dpass and len(x)>0 and bool((x.gain_pct>0).all())
 # Use conservative maximum of current per-run measured average and frozen benchmark.
 unit=max([read('timing_plan.json')['seconds_per_update_including_validation']]+[r['task_training_seconds']/(r['updates']-r.get('resume_from_update',0)) for r in manifest if r['status']=='complete'])
 remaining=sum(3000 for r in manifest if r['status']=='pending');elapsed=time.time()-cfg['started_epoch'];estimated=elapsed+remaining*unit*cfg['runtime_margin']+cfg['reserve_evaluation_report_seconds']+cfg['reserve_new_cache_seconds']
 gates={
 'A':dict(passed=bool(pd.read_csv(O/'preflight_checks.csv').passed.all() and pd.read_csv(O/'checkpoint_validation.csv').passed.all()),reason='All frozen local data, time, label, reference ablation and resume checks passed; restricted age-aligned network simulation; final test validity remains uncertified and test is sealed.'),
 'B':dict(passed=bpass,stable=int(sl.operationally_stable.sum()),total=4,reason='All four key runs must satisfy the frozen final-500-update stability diagnostic; this is not a convergence proof.'),
 'C':dict(passed=cpass,positive_both_targets=positive,worse_over5_both_targets=bad,gains_pct=details,reason='Exploratory predeclared object-equal noisy validation continuation rule; no significance claim.'),
 'D':dict(passed=dpass,reason='Point identity/mask/truth pairing and independent recomputation passed; every target credited by C checked positive after deletion of each single object in both repeats.'),
 'E':dict(passed=estimated<=36000,elapsed_seconds=elapsed,remaining_max_updates=remaining,conservative_unit_seconds=unit,estimated_total_seconds=estimated,budget_gap_seconds=max(0.,estimated-36000),reason='Remaining complete matrix at full 3000 caps, 15% runtime margin, plus 600s cache and 1800s evaluation/report reserve.')}
 decision=dict(time=now(),continue_formal=all(x['passed'] for x in gates.values()),gates=gates,failed=[k for k,v in gates.items() if not v['passed']],thresholds_changed=False)
 write('continuation_decision.json',decision);print('PRECHECK_DECISION',json.dumps(decision,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

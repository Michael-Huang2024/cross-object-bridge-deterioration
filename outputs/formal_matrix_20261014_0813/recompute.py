"""Independent CPU-only recalculation from portable long-form predictions."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
O=Path(__file__).resolve().parent
def main():
 p=pd.read_csv(O/'point_predictions.csv.gz');p=p[p.evaluation_mask].copy()
 m=pd.read_csv(O/'metrics.csv',dtype={'horizon':str,'scope_key':str})
 groups={key:g for key,g in p.groupby(['scenario','model','variable','training_seed'])}
 checks=[]
 for r in m.itertuples():
  g=groups[r.scenario,r.model,r.variable,r.training_seed]
  if r.scope!='all':g=g[g[r.scope].astype(str)==r.scope_key]
  if r.horizon!='all':g=g[g.horizon==int(r.horizon)]
  e=g.predicted_value.to_numpy()-g[r.actual].to_numpy();assert len(e)==r.n_pairs
  if r.weighting=='pooled':rmse=np.sqrt(np.mean(e**2));mae=np.mean(np.abs(e));mu=g[r.actual].mean()
  else:
   q=pd.DataFrame({'id':g.object_id,'e2':e**2,'ae':abs(e),'y':g[r.actual]}).groupby('id').mean()
   rmse=np.sqrt(q.e2.mean());mae=q.ae.mean();mu=q.y.mean()
  err=max(abs(rmse-r.RMSE),abs(mae-r.MAE),abs(mu-r.true_mean))
  assert err<1e-10,(r.scenario,r.model,r.scope,r.scope_key,r.variable,err)
  checks.append(dict(scenario=r.scenario,model=r.model,training_seed=r.training_seed,scope=r.scope,scope_key=r.scope_key,variable=r.variable,horizon=r.horizon,actual=r.actual,weighting=r.weighting,max_abs_difference=err,passed=True))
 pd.DataFrame(checks).to_csv(O/'independent_recompute_checks.csv',index=False)
 gains=pd.read_csv(O/'paired_improvements.csv')
 valid=gains.RMSE_control>0
 err=np.abs(100*(gains.loc[valid,'RMSE_control']-gains.loc[valid,'RMSE_method'])/gains.loc[valid,'RMSE_control']-gains.loc[valid,'RMSE_gain_pct'])
 assert (err<1e-8).all()
 baselines=pd.read_csv(O/'baseline_metrics_common_subset.csv',dtype={'horizon':str})
 for r in baselines.itertuples():
  g=groups[r.scenario,r.model,r.variable,r.training_seed]
  if r.horizon!='all':g=g[g.horizon==int(r.horizon)]
  g=g[np.isfinite(g[r.baseline])];assert len(g)==r.n_pairs
  e=g[r.baseline].to_numpy()-g[r.actual].to_numpy()
  if r.weighting=='pooled':rmse=np.sqrt(np.mean(e**2));mae=np.mean(abs(e))
  else:
   q=pd.DataFrame({'id':g.object_id,'e2':e**2,'ae':abs(e)}).groupby('id').mean();rmse=np.sqrt(q.e2.mean());mae=q.ae.mean()
  assert max(abs(rmse-r.baseline_RMSE),abs(mae-r.baseline_MAE))<1e-10
 # Validate all saved same-phase source times and time bounds without trusting metric aggregation.
 seasonal=p[np.isfinite(p.seasonal)];assert (seasonal.seasonal_source_time<=seasonal.forecast_origin).all()
 assert (seasonal.seasonal_source_time>=seasonal.forecast_origin-59).all()
 assert ((seasonal.target_time-seasonal.seasonal_source_time)%12==0).all()
 assert (p.target_time-p.forecast_origin==p.horizon).all()
 assert (p['split']=='validation').all()
 result=dict(metric_checks=len(checks),baseline_checks=len(baselines),gain_checks=int(valid.sum()),max_metric_abs_difference=float(max(x['max_abs_difference'] for x in checks)),passed=True)
 (O/'independent_recompute_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()

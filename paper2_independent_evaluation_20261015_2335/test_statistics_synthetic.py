"""Non-experimental fixture: validate fixed formulas before actual effects exist."""
from core import *
import analyze_independent as an
T=O/'qa_synthetic';T.mkdir(exist_ok=True);an.O=T
people=[]
for s,(age,iv) in enumerate((a,i) for a in ['early','late','full'] for i in [1,6,12]):
 for k in range(2):people.append(dict(object_id=s*2+k,object_index=s*2+k,group_id=s,age_type=age,interval=iv,stratum=f'{age}_{iv}'))
atomic_csv(T/'selection_manifest.csv',people);rows=[]
for noise in [7,10]:
 for rep in [1,2,3]:
  for ts in [610131,610132,610133]:
   for model,mult in [('G0',1.21),('G5-noRef',1),('G5',.5625)]:
    for p in people:
     for target in TARGETS:
      for h in ['all','6','12','24']:
       n=(p['object_index']%5+1)*(3 if h=='all' else 1);mse=(p['object_index']%4+1)**2*mult
       rows.append(dict(**p,noise_pct=noise,scenario=f'normal{noise:02d}_r{rep}',repeat=rep,training_seed=ts,model=model,run=f'normal{noise:02d}_r{rep}_{ts}_{model}',support='visible',target=target,horizon=h,n=n,SSE=n*mse,SAE=n*np.sqrt(mse),unique_target_labels=n))
d=pd.DataFrame(rows);summary=an.aggregate(d);primary=summary[(summary.contrast=='G5_vs_G5-noRef')&(summary.dimension=='overall')];assert np.allclose(primary.gain_mean_pct,25);assert np.allclose(primary.gain_sd_pct,0,atol=1e-12);an.bootstrap(d,summary)
ci=pd.read_csv(T/'bootstrap_intervals.csv');eq=ci[(ci.dimension=='overall')&(ci.weighting=='object_equal')];assert np.allclose(eq.ci_low_pct,25) and np.allclose(eq.ci_high_pct,25) and (eq.valid_replicates==1000).all();strat=ci[ci.weighting=='nine_strata_equal'];assert (strat.invalid_replicates>0).all() and strat.ci_low_pct.isna().all()
metrics=pd.read_csv(T/'run_metrics.csv');v=metrics[(metrics.model=='G5-noRef')&(metrics.horizon=='all')];assert not np.isclose(v[v.weighting=='object_equal'].RMSE.iloc[0],v[v.weighting=='pooled'].RMSE.iloc[0])
atomic_json(O/'synthetic_statistics_QA.json',dict(time=now(),synthetic_only=True,actual_predictions_opened=False,known_gain_pct=25,nine_gain_mean_and_sample_SD=True,object_equal_not_pooled=True,shared_weight_bootstrap_known_ratio=True,empty_stratum_replicates_recorded_and_CI_withheld=True,protocol_changed=False))
log('Synthetic formula QA passed. No experimental predictions or outcomes read.')

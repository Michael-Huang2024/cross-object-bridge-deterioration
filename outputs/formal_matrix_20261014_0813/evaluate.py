"""Offline diagnostics only: clean truth is joined after frozen training/predictions."""
from common import *
KEY=['scenario','split','group_id','object_id','forecast_origin','target_time','horizon','variable','noise_seed','training_seed']
def point_frame(row,z,d,values):
 ii=z['object_id'];oo=z['forecast_origin'];tt=oo[:,None]+z['horizon'];n=len(ii)
 shape=z['mask'].shape
 def broad(x):return np.broadcast_to(x,shape).ravel()
 clean=d.latent[ii[:,None],tt,2:]
 counts=cache(row['scenario'],'validation','G5')['counts']
 last=d.latest[ii,oo,2:];hist=last>=oo[:,None]-59
 pers=np.where(hist,values[ii[:,None],np.maximum(last,0),np.arange(2,5)],np.nan)
 seasonal=np.full(shape,np.nan);season_time=np.full(shape,-1,int)
 for hi,h in enumerate(z['horizon']):
  for back in range(60):
   t=oo-back;eligible=((h+back)%12==0)[:,None] if np.ndim(h+back) else np.full((n,1),(h+back)%12==0)
   valid=eligible&d.mask[ii,t,2:]&~np.isfinite(seasonal[:,hi,:])
   seasonal[:,hi,:]=np.where(valid,values[ii,t,2:],seasonal[:,hi,:]);season_time[:,hi,:]=np.where(valid,t[:,None],season_time[:,hi,:])
 plan=pd.read_csv(OLD/'object_plan.csv').set_index('object_id')
 frame=pd.DataFrame(dict(scenario=row['scenario'],split='validation',group_id=broad(z['group_id'][:,None,None]),object_id=broad(ii[:,None,None]),forecast_origin=broad(oo[:,None,None]),target_time=broad(tt[:,:,None]),horizon=broad(z['horizon'][None,:,None]),variable=broad(np.array(TGT)[None,None,:]),clean_value=clean.ravel(),observed_value=z['observed_value'].ravel(),predicted_value=z['predicted_value'].ravel(),model=row['model'],noise_seed=row['noise_seed'],training_seed=row['training_seed'],repeat=row['repeat'],evaluation_mask=z['mask'].ravel(),persistence=broad(pers[:,None,:]),seasonal=seasonal.ravel(),seasonal_source_time=season_time.ravel(),last_self_time=broad(last[:,None,:]),self_available=broad(hist[:,None,:]),reference_any=broad((counts>0).any(1)[:,None,None]),reference_target_available=broad((counts[:,2:]>0)[:,None,:]),age_band=broad(np.where(oo+1<=240,'1-240',np.where(oo+1<=480,'241-480','481-720'))[:,None,None]),interval=broad(plan.loc[ii,'interval'].to_numpy()[:,None,None]),measured_dimension=broad(plan.loc[ii,'dimension'].to_numpy()[:,None,None])))
 frame['damage_phase']=np.where(broad((clean[:,:,2]>=.99)[:,:,None]),'saturated','unsaturated')
 return frame
def metrics(g,actual,pred='predicted_value'):
 y=g[actual].to_numpy();p=g[pred].to_numpy();e=p-y
 assert np.isfinite(y).all() and np.isfinite(p).all()
 objects=g.assign(sq=e**2,ab=np.abs(e),truth=y,pred=p).groupby('object_id').agg(mse=('sq','mean'),mae=('ab','mean'),truth=('truth','mean'),pred=('pred','mean'))
 unique=g[['object_id','target_time','variable']].drop_duplicates()
 base=dict(n_pairs=len(g),n_unique_labels=len(unique),n_objects=g.object_id.nunique(),n_groups=g.group_id.nunique())
 out=[]
 for weighting,rmse,mae,mu,mp in [('pooled',np.sqrt(np.mean(e**2)),np.mean(abs(e)),np.mean(y),np.mean(p)),('object_equal',np.sqrt(objects.mse.mean()),objects.mae.mean(),objects.truth.mean(),objects.pred.mean())]:
  out.append(dict(**base,weighting=weighting,RMSE=rmse,MAE=mae,true_mean=mu,predicted_mean=mp,bias=mp-mu,relative_RMSE_pct=rmse/mu*100 if abs(mu)>1e-8 else np.nan,mean_object_RMSE=float(np.sqrt(objects.mse).mean())))
 return out
def aggregates(points):
 rows=[];v=points[points.evaluation_mask].copy()
 group=['scenario','model','noise_seed','training_seed','repeat','variable']
 for key,g in v.groupby(group):
  identity=dict(zip(group,key))
  subsets=[('all','all',g)]
  for dimension in ['group_id','object_id','age_band','interval','measured_dimension','self_available','reference_any','reference_target_available']:
   subsets.extend((dimension,str(k),b) for k,b in g.groupby(dimension))
  if identity['variable']=='Damage':subsets.extend(('damage_phase',str(k),b) for k,b in g.groupby('damage_phase'))
  for scope,scope_key,b in subsets:
   for horizon,c in [('all',b)]+[(str(h),x) for h,x in b.groupby('horizon')]:
    for actual in ['clean_value','observed_value']:
     for metric in metrics(c,actual):rows.append(dict(**identity,scope=scope,scope_key=scope_key,horizon=horizon,actual=actual,**metric))
 return pd.DataFrame(rows)
def pair_gains(m):
 dims=[c for c in m.columns if c in ['scenario','noise_seed','training_seed','repeat','variable','scope','scope_key','horizon','actual','weighting']]
 rows=[]
 for control in ['G0','G5-noRef','G5-blackout']:
  a=m[m.model=='G5'];b=m[m.model==control]
  z=a.merge(b,on=dims,suffixes=('_method','_control'),validate='one_to_one')
  if z.empty:continue
  assert (z.n_pairs_method==z.n_pairs_control).all()
  for _,r in z.iterrows():
   rows.append({**{d:r[d] for d in dims},'contrast':'G5_vs_'+control,'n_pairs':r.n_pairs_method,'n_objects':r.n_objects_method,'n_groups':r.n_groups_method,'RMSE_method':r.RMSE_method,'RMSE_control':r.RMSE_control,'RMSE_difference':r.RMSE_method-r.RMSE_control,'RMSE_gain_pct':100*(r.RMSE_control-r.RMSE_method)/r.RMSE_control if r.RMSE_control>0 else np.nan,'MAE_gain_pct':100*(r.MAE_control-r.MAE_method)/r.MAE_control if r.MAE_control>0 else np.nan})
 return pd.DataFrame(rows)
def baselines(points):
 v=points[points.evaluation_mask];rows=[];coverage=[]
 for key,g in v.groupby(['scenario','model','variable','noise_seed','training_seed','repeat']):
  for horizon,b in [('all',g)]+[(str(k),x) for k,x in g.groupby('horizon')]:
   for baseline in ['persistence','seasonal']:
    common=b[np.isfinite(b[baseline])];coverage.append(dict(scenario=key[0],model=key[1],variable=key[2],noise_seed=key[3],training_seed=key[4],repeat=key[5],horizon=horizon,baseline=baseline,n_all=len(b),n_common=len(common),coverage=len(common)/len(b)))
    if common.empty:continue
    for actual in ['clean_value','observed_value']:
     for mm,bm in zip(metrics(common,actual),metrics(common,actual,baseline)):
      rows.append(dict(scenario=key[0],model=key[1],variable=key[2],noise_seed=key[3],training_seed=key[4],repeat=key[5],horizon=horizon,baseline=baseline,actual=actual,**mm,baseline_RMSE=bm['RMSE'],baseline_MAE=bm['MAE'],model_gain_pct=100*(bm['RMSE']-mm['RMSE'])/bm['RMSE'] if bm['RMSE']>0 else np.nan))
 return pd.DataFrame(rows),pd.DataFrame(coverage)
def main():
 from prepare import Data
 d=Data();frames=[]
 for row in read('run_manifest.json'):
  if row['status']!='complete':continue
  z=dict(np.load(O/'predictions'/(row['run']+'.npz')));values=observations(row['scenario'])
  frame=point_frame(row,z,d,values);frames.append(frame)
  if 'predicted_no_reference' in z:
   f=frame.copy();f['model']='G5-blackout';f['predicted_value']=z['predicted_no_reference'].ravel();frames.append(f)
 assert frames,'No completed runs'
 pts=pd.concat(frames,ignore_index=True);pts.to_csv(O/'point_predictions.csv.gz',index=False,float_format='%.17g',compression='gzip')
 # Pair identity and truth checks use point-level keys, not equality of row counts alone.
 checks=[]
 for (name,training_seed),g in pts.groupby(['scenario','training_seed']):
  ref=g[g.model=='G5']
  for arm in ['G0','G5-noRef','G5-blackout']:
   b=g[g.model==arm]
   if ref.empty or b.empty:continue
   x=ref.merge(b,on=KEY,suffixes=('_m','_c'),validate='one_to_one')
   assert len(x)==len(ref)==len(b)
   for col in ['clean_value','observed_value','evaluation_mask']:assert np.array_equal(x[col+'_m'],x[col+'_c'],equal_nan=True)
   checks.append(dict(scenario=name,training_seed=int(training_seed),control=arm,pairs_all_slots=len(x),passed=True))
 csv('evaluation_pair_checks.csv',checks)
 m=aggregates(pts);csv('metrics.csv',m);gains=pair_gains(m);csv('paired_improvements.csv',gains)
 bridge=m[(m.scope=='all')&(m.weighting=='pooled')&m.model.isin(['G5','G5-noRef'])]
 keys=['model','variable','horizon','actual']
 bridge=bridge[bridge.scenario=='uniform05_r1'].merge(bridge[bridge.scenario=='normal0288675_r1'],on=keys,suffixes=('_uniform','_normal'),validate='one_to_one')
 if len(bridge):
  bridge['normal_minus_uniform_RMSE']=bridge.RMSE_normal-bridge.RMSE_uniform
 csv('distribution_bridge.csv',bridge)
 b,c=baselines(pts);csv('baseline_metrics_common_subset.csv',b);csv('baseline_coverage.csv',c)
 summary=gains[(gains.scope=='all')&(gains.weighting=='pooled')].copy();summary['noise_level']=summary.scenario.str.replace(r'_r\d+$','',regex=True)
 ss=summary.groupby(['noise_level','variable','horizon','actual','contrast']).agg(repeats=('RMSE_gain_pct','count'),gain_mean=('RMSE_gain_pct','mean'),gain_sd=('RMSE_gain_pct','std'),gain_min=('RMSE_gain_pct','min'),gain_max=('RMSE_gain_pct','max'),positive=('RMSE_gain_pct',lambda x:int((x>0).sum()))).reset_index();csv('seed_summary.csv',ss)
 examples=pts[pts.evaluation_mask&(pts.model!='G5-blackout')].sort_values(KEY).groupby(['scenario','model','variable'],sort=False).head(1);csv('point_examples.csv',examples)
 # Data-only periodicity and saturation evidence, separately from model errors.
 diag=[]
 for row in read('protocol.json')['scenarios']:
  b=pts[(pts.scenario==row['scenario'])&(pts.model=='G5')&pts.evaluation_mask]
  for var,g in b.groupby('variable'):
   diag.append(dict(scenario=row['scenario'],variable=var,n_pairs=len(g),saturated_fraction=(g.damage_phase=='saturated').mean(),measurement_noise_rmse=np.sqrt(np.mean((g.observed_value-g.clean_value)**2)),self_available=g.self_available.mean(),ref_any=g.reference_any.mean(),ref_target=g.reference_target_available.mean()))
 csv('data_diagnostics.csv',diag)
 write('evaluation_complete.json',dict(time=now(),point_rows=len(pts),metric_rows=len(m),paired_rows=len(gains),runs=sum(r['status']=='complete' for r in read('run_manifest.json'))))
if __name__=='__main__':main()

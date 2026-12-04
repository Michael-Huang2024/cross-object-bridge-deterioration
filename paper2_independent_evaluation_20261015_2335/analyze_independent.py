"""Fixed prospective statistics; only runs after all 54 predictions are sealed."""
from core import *
import gc
SUPPORTS=['visible','scheduled','full_grid']
def object_summaries():
 assert valid_marker(O/'predictions_frozen.json');sel=pd.read_csv(O/'selection_manifest.csv').set_index('object_id');q=pd.read_csv(O/'query_manifest.csv');chunks=js(O/'chunks.json');manifest=pd.read_csv(O/'checkpoint_manifest.csv');out=O/'object_error_summaries.csv';tmp=out.with_suffix('.csv.tmp');first=True;checks=[]
 for ri,entry in enumerate(manifest.to_dict('records')):
  check_time();run=entry['run'];rows=[]
  for ch in chunks:
   cid=ch['chunk_id'];cache=O/f'cache/{entry["scenario"]}/chunk_{cid:03d}';p=O/'predictions'/run/f'chunk_{cid:03d}.npy';marker=js(p.with_suffix('.complete.json'));assert sha(p)==marker['files'][str(p.relative_to(O))]
   pred=np.load(p,mmap_mode='r');truth=np.load(cache/'truth.npy',mmap_mode='r');visible=np.load(cache/'visible_support.npy',mmap_mode='r');scheduled=np.load(cache/'scheduled_support.npy',mmap_mode='r');idx=q[q.chunk_id==cid];assert np.array_equal(idx.query_id,np.load(cache/'query_id.npy'));assert marker['query_ids_sha256']==sha(cache/'query_id.npy');assert np.array_equal(idx.object_id,np.load(cache/'object_id.npy'));assert np.array_equal(idx.origin,np.load(cache/'origin.npy'));assert pred.shape==truth.shape==(len(idx),3,3);assert np.isfinite(truth).all() and np.isfinite(pred).all()
   sq=(pred-truth)**2;ab=np.abs(pred-truth);tt=idx.origin.to_numpy()[:,None]+HS
   for oid in idx.object_id.unique():
    take=idx.object_id.to_numpy()==oid;s=sel.loc[oid];identity={k:entry[k] for k in ['run','scenario','model','noise_pct','repeat','training_seed']};identity.update(object_id=int(oid),object_index=int(s.object_index),group_id=int(s.group_id),block_id=int(s.block_id),age_type=s.age_type,interval=int(s.interval),stratum=s.stratum)
    for support,mask in [('visible',visible),('scheduled',scheduled),('full_grid',np.ones_like(visible))]:
     for j,target in enumerate(TARGETS):
      for hi,h in [(-1,'all'),(0,'6'),(1,'12'),(2,'24')]:
       use=mask[take,:,j] if hi<0 else mask[take,hi:hi+1,j];es=sq[take,:,j] if hi<0 else sq[take,hi:hi+1,j];ea=ab[take,:,j] if hi<0 else ab[take,hi:hi+1,j];times=tt[take] if hi<0 else tt[take,hi:hi+1]
       rows.append(dict(**identity,support=support,target=target,horizon=h,n=int(use.sum()),SSE=float(es[use].sum(dtype=np.float64)),SAE=float(ea[use].sum(dtype=np.float64)),unique_target_labels=len(np.unique(times[use]))))
   # Independent direct accumulation check against object sums for this run is below.
  frame=pd.DataFrame(rows)
  for ks,z in frame.groupby(['object_id','support','target']):
   full=z[z.horizon=='all'].iloc[0];parts=z[z.horizon!='all'];assert full.n==parts.n.sum();assert np.isclose(full.SSE,parts.SSE.sum(),rtol=1e-12,atol=1e-12);assert np.isclose(full.SAE,parts.SAE.sum(),rtol=1e-12,atol=1e-12)
  frame.to_csv(tmp,mode='w' if first else 'a',header=first,index=False,encoding='utf-8-sig' if first else 'utf8',float_format='%.17g');first=False;checks.append(dict(run=run,alignment=True,horizon_SSE_reconciles=True,rows=len(frame)));state('object_statistics',ri+1,54);log(f'OBJECT STATISTICS {ri+1}/54 complete; no design changes');gc.collect()
 os.replace(tmp,out);atomic_csv(O/'object_statistics_QA.csv',checks)
def subsets(d):
 yield 'overall','all',d
 for dim in ['age_type','interval','stratum']:
  for name,x in d.groupby(dim,sort=True):yield dim,str(name),x
def aggregate(d):
 rows=[];basekeys=['run','scenario','model','noise_pct','repeat','training_seed','support','target','horizon']
 for key,x in d.groupby(basekeys,sort=False):
  identity=dict(zip(basekeys,key))
  for dim,level,z in subsets(x):
   supported=z[z.n>0];K=len(supported);n=int(z.n.sum());base=dict(**identity,dimension=dim,level=level,objects=K,groups=supported.group_id.nunique(),prediction_records=n,unique_target_labels=int(z.unique_target_labels.sum()))
   mse=supported.SSE/supported.n;mae=supported.SAE/supported.n
   for w in ['object_equal','pooled']+(['nine_strata_equal'] if dim=='overall' else []):
    if not n:rm=ma=np.nan
    elif w=='object_equal':rm=np.sqrt(mse.mean());ma=mae.mean()
    elif w=='pooled':rm=np.sqrt(z.SSE.sum()/n);ma=z.SAE.sum()/n
    else:
     st=supported.assign(mse=mse,mae=mae).groupby('stratum')[['mse','mae']].mean();rm=np.sqrt(st.mse.mean()) if len(st)==9 else np.nan;ma=st.mae.mean() if len(st)==9 else np.nan
    rows.append(dict(**base,weighting=w,RMSE=rm,MAE=ma,defined=bool(np.isfinite(rm))))
 allmetrics=pd.DataFrame(rows);atomic_csv(O/'run_metrics.csv',allmetrics[allmetrics.dimension=='overall']);atomic_csv(O/'stratified_metrics.csv',allmetrics[allmetrics.dimension!='overall']);atomic_csv(O/'all_run_metrics.csv',allmetrics)
 key=['scenario','noise_pct','repeat','training_seed','support','target','horizon','dimension','level','weighting'];pairs=[]
 for method,control in [('G5','G5-noRef'),('G5','G0'),('G5-noRef','G0')]:
  a=allmetrics[allmetrics.model==method];b=allmetrics[allmetrics.model==control];m=a.merge(b,on=key,suffixes=('_method','_control'),validate='one_to_one');assert (m.prediction_records_method==m.prediction_records_control).all();assert (m.objects_method==m.objects_control).all()
  z=m[key].copy();z['contrast']=method+'_vs_'+control;z['RMSE_method']=m.RMSE_method;z['RMSE_control']=m.RMSE_control;z['gain_pct']=np.where(m.RMSE_control>0,100*(m.RMSE_control-m.RMSE_method)/m.RMSE_control,np.nan);z['undefined_zero_denominator']=m.RMSE_control==0;z['objects']=m.objects_method;z['groups']=m.groups_method;z['prediction_records']=m.prediction_records_method;z['unique_target_labels']=m.unique_target_labels_method;pairs.append(z)
 pairs=pd.concat(pairs,ignore_index=True);atomic_csv(O/'paired_gains.csv',pairs)
 summarykeys=['noise_pct','support','target','horizon','dimension','level','weighting','contrast']
 summary=pairs.groupby(summarykeys,sort=False).agg(gain_mean_pct=('gain_pct','mean'),gain_sd_pct=('gain_pct','std'),positive_pairs=('gain_pct',lambda v:int((v>0).sum())),defined_pairs=('gain_pct','count'),total_pairs=('gain_pct','size'),zero_denominator_pairs=('undefined_zero_denominator','sum'),RMSE_method_mean=('RMSE_method','mean'),RMSE_control_mean=('RMSE_control','mean'),objects=('objects','first'),groups=('groups','first'),prediction_records=('prediction_records','first'),unique_target_labels=('unique_target_labels','first')).reset_index();assert (summary.total_pairs==9).all()
 # A nine-pair endpoint remains undefined if any of its paired gains is undefined.
 summary.loc[summary.defined_pairs<9,['gain_mean_pct','gain_sd_pct']]=np.nan
 atomic_csv(O/'summary_metrics.csv',summary)
 modelsummary=allmetrics.groupby(['noise_pct','model','support','target','horizon','dimension','level','weighting']).agg(RMSE_mean=('RMSE','mean'),RMSE_sd=('RMSE','std'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std'),defined_runs=('RMSE','count')).reset_index();atomic_csv(O/'model_summary_metrics.csv',modelsummary)
 support=allmetrics[(allmetrics.model=='G5')&(allmetrics.noise_pct==7)&(allmetrics.repeat==1)&(allmetrics.training_seed==610131)&(allmetrics.weighting=='object_equal')][['support','target','horizon','dimension','level','objects','groups','prediction_records','unique_target_labels']];atomic_csv(O/'support_counts.csv',support)
 # Complete quota, all-horizon visible, supported objects: fixed equal strata = direct equal objects.
 quota=pd.read_csv(O/'selection_manifest.csv').groupby('stratum').size();matched=allmetrics[(allmetrics.dimension=='overall')&(allmetrics.support=='visible')&(allmetrics.horizon=='all')].pivot(index=['run','target'],columns='weighting',values='RMSE')
 if len(quota)==9 and quota.nunique()==1:assert np.allclose(matched.object_equal,matched.nine_strata_equal,rtol=1e-12,atol=1e-12)
 return summary
def bootstrap(d,summary):
 sel=pd.read_csv(O/'selection_manifest.csv').sort_values('object_index');groups=np.sort(sel.group_id.unique());G=len(groups);weight=rng(6).multinomial(G,np.full(G,1/G),size=1000).astype(np.int16);save_npy(O/'bootstrap_group_weights.npy',weight);atomic_csv(O/'bootstrap_group_index.csv',dict(group_index=np.arange(G),group_id=groups));W=weight[:,np.searchsorted(groups,sel.group_id.to_numpy())].astype(float);allstrata=['early_1','early_6','early_12','late_1','late_6','late_12','full_1','full_6','full_12'];records=[];drawrows=[]
 runids=[(rep,ts) for rep in [1,2,3] for ts in [610131,610132,610133]]
 def matrices(x,model):
  z=x[x.model==model];a=np.full((len(sel),9),np.nan)
  for j,(rep,ts) in enumerate(runids):
   v=z[(z.repeat==rep)&(z.training_seed==ts)];assert v.object_index.nunique()==len(sel);a[v.object_index.astype(int),j]=np.where(v.n>0,v.SSE/v.n,np.nan)
  return a
 for noise in [7,10]:
  for target in TARGETS:
   for horizon in ['all','6','12','24']:
    check_time();x=d[(d.support=='visible')&(d.noise_pct==noise)&(d.target==target)&(d.horizon==horizon)];A=matrices(x,'G5');B=matrices(x,'G5-noRef');assert np.array_equal(np.isfinite(A),np.isfinite(B));valid=np.isfinite(A)
    subsetlist=[('overall','all',np.ones(len(sel),bool))]
    if horizon=='all':
     for dim in ['age_type','interval','stratum']:
      for level in sel[dim].unique():subsetlist.append((dim,str(level),sel[dim].to_numpy()==level))
    for dim,level,take in subsetlist:
     for weighting in ['object_equal']+(['nine_strata_equal'] if dim=='overall' else []):
      pieces=[take] if weighting=='object_equal' else [take&(sel.stratum.to_numpy()==s) for s in allstrata]
      ma=[];mb=[]
      for sub in pieces:
       w=W[:,sub];v=valid[sub].astype(float);den=w@v
       with np.errstate(divide='ignore',invalid='ignore'):
        ma.append((w@np.nan_to_num(A[sub]))/den);mb.append((w@np.nan_to_num(B[sub]))/den)
      ea=np.sqrt(np.mean(ma,axis=0));eb=np.sqrt(np.mean(mb,axis=0))
      with np.errstate(divide='ignore',invalid='ignore'):gain=np.where(eb>0,100*(eb-ea)/eb,np.nan)
      draws=np.mean(gain,axis=1);good=np.isfinite(draws);count=int(good.sum());lo,hi=np.quantile(draws[good],[.025,.975]) if count>=950 else (np.nan,np.nan)
      point=summary[(summary.noise_pct==noise)&(summary.target==target)&(summary.horizon==horizon)&(summary.dimension==dim)&(summary.level==level)&(summary.weighting==weighting)&(summary.support=='visible')&(summary.contrast=='G5_vs_G5-noRef')];assert len(point)==1
      records.append(dict(noise_pct=noise,target=target,horizon=horizon,support='visible',contrast='G5_vs_G5-noRef',dimension=dim,level=level,weighting=weighting,estimate_gain_pct=float(point.gain_mean_pct.iloc[0]),ci_low_pct=lo,ci_high_pct=hi,replicates=1000,valid_replicates=count,invalid_replicates=1000-count,represented_groups=G,subset_groups=int(sel.loc[take,'group_id'].nunique()),interval_method='paired global-group percentile; conditional; unadjusted'))
      for k,val in enumerate(draws):drawrows.append(dict(noise_pct=noise,target=target,horizon=horizon,dimension=dim,level=level,weighting=weighting,replicate=k,gain_pct=val,defined=bool(good[k])))
   log(f'BOOTSTRAP {noise}% {target} complete; shared weights across all endpoints')
 atomic_csv(O/'bootstrap_intervals.csv',records);atomic_csv(O/'bootstrap_draw_statistics.csv',drawrows)
def main():
 install_guard();verify_protocol();assert valid_marker(O/'predictions_frozen.json');atomic_json(O/'analysis_code_frozen.json',dict(time=now(),prediction_seal=sha(O/'predictions_frozen.json'),code=sha(__file__),method_protocol_hash=sha(O/'protocol.json'),before_effects=True))
 if not (O/'object_summaries_complete.json').exists():
  t=time.perf_counter();object_summaries();mark(O/'object_summaries_complete.json',[O/'object_error_summaries.csv',O/'object_statistics_QA.csv']);timing('I_object_summaries',time.perf_counter()-t)
 else:assert valid_marker(O/'object_summaries_complete.json')
 d=pd.read_csv(O/'object_error_summaries.csv',dtype={'horizon':str});t=time.perf_counter();summary=aggregate(d);timing('J_metrics',time.perf_counter()-t);t=time.perf_counter();bootstrap(d,summary);timing('K_bootstrap',time.perf_counter()-t);mark(O/'analysis_complete.json',[O/f for f in ['run_metrics.csv','paired_gains.csv','summary_metrics.csv','stratified_metrics.csv','support_counts.csv','object_error_summaries.csv','bootstrap_intervals.csv']]);state('analysis_complete',54,54);log('FIXED ANALYSIS COMPLETE')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  import traceback
  atomic_json(O/'exception_analysis.json',dict(time=now(),error=repr(e),traceback=traceback.format_exc()));raise

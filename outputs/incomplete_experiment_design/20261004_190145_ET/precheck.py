"""Metadata/mask arithmetic only. Formal trajectory values are never loaded."""
from design_common import *
TABLES={k:[] for k in ['window_feasibility','mask_reason_summary','variable_subset_summary','label_availability','donor_availability','compute_budget','scenario_checks','query_overlap','record_type_summary']}
def pct(x):return float(np.mean(x)) if np.size(x) else None
def summary(v):
 v=np.asarray(v);v=v[np.isfinite(v)]
 return dict(n=int(len(v)),min=float(v.min()) if len(v) else None,median=float(np.median(v)) if len(v) else None,p95=float(np.quantile(v,.95)) if len(v) else None,max=float(v.max()) if len(v) else None)
def export_masks(out,seed,sc,df,m,L):
 d=out/'masks'/f'seed_{seed}';d.mkdir(parents=True,exist_ok=True);p=d/(sc['id']+'.npz');assert not p.exists()
 np.savez_compressed(p,**m,dataset_seed=np.array(seed),original_object_id=df.original_object_id.to_numpy(),cell=df.cell.to_numpy(),kind=df.kind.to_numpy(),age_months=AGES,partition=df.partition.to_numpy(dtype=str),query_eligible=queries(m,L)&(df.kind.to_numpy()[:,None]==1))
 plans=df.copy();plans['scenario']=sc['id']
 for k in ['record_start','record_end','interval','phase','point_probability','block_start']:plans[k]=m[k]
 plans['block_months']=np.where(m['block_start']>=1,60,0);plans['measured_variables']=['|'.join(np.array(CHANNELS)[v]) for v in m['variable_measured']];plans['measured_count']=m['variable_measured'].sum(axis=1)
 plans['schedule_formula']='(age_months-1)%interval==phase';plans['history_months']=L
 plans.to_csv(d/(sc['id']+'_object_plans.csv'),index=False)
 # Required concrete month list: compressed visit metadata only, no measured values.
 i,t=np.where(m['within_age_range']&m['scheduled_observation'])
 visits=pd.DataFrame(dict(dataset_seed=seed,scenario=sc['id'],original_object_id=i,cell=i//10,age_months=t+1,random_point_dropout=m['random_point_dropout'][i,t],block_dropout=m['block_dropout'][i,t]))
 for j,n in enumerate(CHANNELS):visits['measured_'+n]=m['variable_measured'][i,j];visits['final_'+n]=m['final_observed'][i,t,j]
 visits.to_csv(d/(sc['id']+'_scheduled_visits.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
 return plans
def describe_masks(seed,sc,df,m):
 f=m['final_observed'];base=m['within_age_range']&m['scheduled_observation'];eligible=base[:,:,None]&m['variable_measured'][:,None,:]
 for part in ['train','validation','test']:
  ids=np.flatnonzero(df.partition.to_numpy()==part);den=int(eligible[ids].sum());vis=int(base[ids].sum())
  TABLES['mask_reason_summary'].append(dict(seed=seed,scenario=sc['id'],partition=part,objects=len(ids),monthly_rows=len(ids)*720,scalar_grid=len(ids)*720*5,planned_measurable_visits=vis,planned_measurable_scalars=den,age_outside_rows=int((~m['within_age_range'][ids]).sum()),unscheduled_rows_including_age_outside=int((~m['scheduled_observation'][ids]).sum()),unmeasured_channel_scalars_including_other_causes=int((~m['variable_measured'][ids]).sum()*720),point_lost_visits=int((base[ids]&m['random_point_dropout'][ids]).sum()),block_lost_visits=int((base[ids]&m['block_dropout'][ids]).sum()),overlap_point_block_visits=int((base[ids]&m['random_point_dropout'][ids]&m['block_dropout'][ids]).sum()),point_conditional_rate=pct(m['random_point_dropout'][ids][base[ids]]),block_conditional_rate=pct(m['block_dropout'][ids][base[ids]]),final_visible_scalars=int(f[ids].sum()),final_missing_rate_full_scalar_grid=1-f[ids].mean(),final_missing_rate_planned_measurable=1-f[ids].sum()/den if den else None,reasons_overlap=True))
  for kind in [0,1]:
   kk=ids[df.kind.to_numpy()[ids]==kind]
   keys=['|'.join(np.array(CHANNELS)[v]) for v in m['variable_measured'][kk]]
   for key in sorted(set(keys)):TABLES['variable_subset_summary'].append(dict(seed=seed,scenario=sc['id'],partition=part,kind=kind,variable_subset=key,variable_count=len(key.split('|')),objects=keys.count(key),fraction=keys.count(key)/len(kk)))
def analyze(seed,sc,df,m,L,donors=True,phase='development'):
 f=m['final_observed'];q=queries(m,L)&(df.kind.to_numpy()[:,None]==1);count=rolling_counts(f,L);last=latest(f)
 times=np.arange(720)[None,:,None];fresh=(last>=np.maximum(times-L+1,0))&(last>=0);recency=np.where(fresh,times-last,np.nan)
 # number of actual visits with at least one measured channel, not monthly grid rows
 v=f.any(axis=2);cs=np.c_[np.zeros(500,int),v.cumsum(axis=1)];tt=np.arange(720);visits=cs[:,tt+1]-cs[:,np.maximum(tt-L+1,0)]
 lab=np.stack([np.roll(f[:,:,2:],-h,axis=1) for h in [1,2,3]],axis=2);lab[:,-3:]=False
 if donors:dc,ds=donor_stats(m,df,L)
 worst=[]
 for part in ['train','validation','test']:
  sel=q&(df.partition.to_numpy()[:,None]==part);ii,oo=np.where(sel);N=len(ii)
  label_mask=lab[ii,oo];nvalid=int(label_mask.any(axis=(1,2)).sum())
  for j,name in enumerate(CHANNELS+['ANY_VISIT']):
   a=count[ii,oo,j] if j<5 else visits[ii,oo];measured=m['variable_measured'][ii,j] if j<5 else np.ones(N,bool)
   d=recency[ii,oo,j] if j<5 else np.where(a>0,oo-np.max(last[ii,oo],axis=1),np.nan)
   row=dict(seed=seed,stage=phase,scenario=sc['id'],partition=part,history_months=L,variable=name,windows=N,zero_fraction=pct(a==0),one_fraction=pct(a==1),two_or_more_fraction=pct(a>=2),counts_min=int(a.min()) if N else None,counts_median=pct(a)*0+float(np.median(a)) if N else None,counts_p95=float(np.quantile(a,.95)) if N else None,counts_max=int(a.max()) if N else None,conditional_measured_2plus=pct(a[measured]>=2),complete_no_history_fraction=pct(visits[ii,oo]==0),latest_observation_age_gap_median=summary(d)['median'],latest_observation_age_gap_p95=summary(d)['p95'],gap_undefined_fraction=pct(~np.isfinite(d)),global_monthly_candidates=int(((df.partition==part)&(df.kind==1)).sum()*(718-L)),full_history_record_coverage=N/(int(((df.partition==part)&(df.kind==1)).sum())*(718-L)))
   TABLES['window_feasibility'].append(row)
  for j,name in enumerate(CHANNELS[2:]):
   for hi,h in enumerate([1,2,3]):
    obs=label_mask[:,hi,j];obj=ii[obs];tm=oo[obs]+h
    TABLES['label_availability'].append(dict(seed=seed,scenario=sc['id'],stage=phase,partition=part,history_months=L,target=name,horizon=h,candidate_windows=N,available_label_slots=int(obs.sum()),available_fraction=pct(obs),unique_object_month_labels=int(len(np.unique(obj*720+tm))),objects_with_labels=int(len(np.unique(obj))),cells_with_labels=int(len(np.unique(obj//10))),windows_any_valid_label=nvalid,windows_no_valid_label=N-nvalid,evaluation_label_slots=N,training_labels_from_final_observed_only=True))
  if donors:
   wrong=m['wrong_cell'][ii//10]*10+ii%10
   for j,name in enumerate(CHANNELS):
    a=dc[ii,oo,j];b=dc[wrong,oo,j];sa=ds[ii,oo,j];sb=ds[wrong,oo,j];both=np.isfinite(sa)&np.isfinite(sb)
    TABLES['donor_availability'].append(dict(seed=seed,scenario=sc['id'],partition=part,history_months=L,variable=name,windows=N,matched_zero_fraction=pct(a==0),wrong_zero_fraction=pct(b==0),matched_count_mean=pct(a),wrong_count_mean=pct(b),count_exact_match_fraction=pct(a==b),count_absolute_gap_mean=pct(abs(a-b)),matched_staleness_median=summary(sa)['median'],wrong_staleness_median=summary(sb)['median'],paired_staleness_absolute_gap_mean=pct(abs(sa[both]-sb[both])),matched_all_channels_empty_fraction=pct((dc[ii,oo]==0).all(axis=1)),wrong_all_channels_empty_fraction=pct((dc[wrong,oo]==0).all(axis=1)),potential_donors=9,strict_availability_matching=False))
  bytes_per_window=(22*L+23+6+18)*4
  TABLES['compute_budget'].append(dict(seed=seed,scenario=sc['id'],stage=phase,partition=part,history_months=L,all_monthly_record_windows=N,windows_with_loss=nvalid,zero_loss_windows=N-nvalid,encoder_float32_features=22,origin_context_float32_features=23,estimated_materialized_input_label_bytes=N*bytes_per_window,estimated_bytes_per_batch128=128*bytes_per_window,attention_scores_only_batch128_heads4_bytes=128*4*(L+3)**2*4,estimate_excludes='gradients; activations; optimizer; framework copies; dataframe overhead',gpu_hours='NOT AVAILABLE - no benchmark',sampling='all eligible monthly origins; none sampled in primary recommendation'))
 if phase=='development' and sc['id']=='D00':
  # Coverage-based choice only. No y-values, correlations, or model errors.
  for iv in [1,6,12]:
   for p in [0,.2,.5]:
    sel=q&(m['interval'][:,None]==iv)&(m['point_probability'][:,None]==p);ii,oo=np.where(sel)
    measured=m['variable_measured'][ii];a=count[ii,oo];good=pct((a>=2)[measured]);gap=recency[ii,oo][measured]
    item=dict(history_months=L,interval=iv,point_probability=p,windows=len(ii),two_plus_fraction_measured_channels=good,zero_fraction_measured_channels=pct((a==0)[measured]),one_fraction_measured_channels=pct((a==1)[measured]),observation_count_median=float(np.median(a[measured])) if len(ii) else None,no_history_window_fraction=pct(visits[ii,oo]==0),recency_median=summary(gap)['median'],recency_p95=summary(gap)['p95'],no_valid_label_window_fraction=pct(~lab[ii,oo].any(axis=(1,2))))
    for j,name in enumerate(CHANNELS[2:]):
     for h in [1,2,3]:item[f'{name}_H{h}_visible_labels']=int(lab[ii,oo,h-1,j].sum())
    worst.append(item)
 return worst,q
def validate(seed,sc,df,m):
 checks=[]
 def ck(name,x):checks.append(dict(seed=seed,scenario=sc['id'],check=name,passed=bool(x)))
 ck('all500_original_IDs_and50_cells',len(df)==500 and df.cell.nunique()==50)
 ck('formula_composition',np.array_equal(m['final_observed'],m['within_age_range'][:,:,None]&m['scheduled_observation'][:,:,None]&m['variable_measured'][:,None,:]&~m['random_point_dropout'][:,:,None]&~m['block_dropout'][:,:,None]))
 ck('no_extra_measured_channels',(m['variable_measured'].sum(axis=1)>=2).all() and (m['variable_measured'].sum(axis=1)<=3).all())
 ck('fixed_object_channel_mask',m['variable_measured'].shape==(500,5))
 ck('phase_valid_and_dispersed',((m['phase']>=0)&(m['phase']<m['interval'])).all() and all(len(np.unique(m['phase'][m['interval']==k]))>1 for k in [6,12] if (m['interval']==k).any()))
 ck('blocks_exactly_zero_or60',np.isin(m['block_dropout'].sum(axis=1),[0,60]).all())
 pc=df.groupby('cell').partition.first();mp=m['wrong_cell'];ck('wrong_cell_same_partition_no_fixed_point',np.all(mp!=np.arange(50)) and all(pc[c]==pc[int(mp[c])] for c in range(50)) and len(np.unique(mp))==50)
 TABLES['scenario_checks'].extend(checks)
def flush(out):
 for name,rows in TABLES.items():csvwrite(out/(name+'.csv'),rows)

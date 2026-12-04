"""Input and visible-supervision readers. No source/evaluation importer or source path."""
from pathlib import Path
import numpy as np
from common import load,read,METHODS,PARTS
KEYS={'package_role','dataset_seed','values','observed_mask','configuration','original_object_id','cell','kind','partition','age_months','simulation_step_index','original_time_index','scheduled_observation','wrong_cell'}
class VisibleStore:
 def __init__(self,path):
  path=Path(path)
  if 'isolated_evaluation' in path.parts:raise ValueError('Evaluation package forbidden in visible readers')
  a=load(path)
  if set(a)!=KEYS or str(a['package_role'])!='D00_VISIBLE_ONLY':raise ValueError('Not an approved masked visible package; hidden/extra fields forbidden')
  self.a=a
  if a['values'].shape!=(500,720,5) or not np.array_equal(np.isfinite(a['values']),a['observed_mask']):raise ValueError('All and only observed entries must be finite')
 def queries(self,path,partition):
  q=load(path)
  if str(q.get('package_role'))!='D00_QUERY_ONLY' or str(q.get('partition'))!=partition:raise ValueError('Query role/partition mismatch')
  ids=q['object_id'];o=q['forecast_origin']
  if not np.all(self.a['partition'][ids]==partition) or not np.all(self.a['kind'][ids]==1) or not np.all((o>=59)&(o<=716)):raise ValueError('Invalid query identity or time')
  return q
def fit_statistics(a,train_query):
 """Fit unique visible train rows, never filled/placeholder/held-out values."""
 train=a['partition']=='train';v=a['values'];m=a['observed_mask'];rows=[]
 def fit(x,name,scope,fatal=False):
  x=np.asarray(x);n=len(x)
  if not n:
   if fatal:raise ValueError('No visible training labels for '+name)
   mean,sd,scale,mode=0.,0.,1.,'unsupported_input: zero standardized placeholder and observed/never flags'
  else:
   mean=float(x.mean());sd=float(x.std(ddof=0));scale=sd if sd>0 else 1.;mode='standard' if sd>0 else 'constant: scale1'
  rows.append(dict(feature=name,scope=scope,count=n,center=mean,population_sd=sd,scale=scale,fallback=mode));return [mean,scale]
 inp=np.array([fit(v[train,:,j][m[train,:,j]],f'input_{j}','unique visible train object-month; all original A/B') for j in range(5)])
 static=np.array([fit(a['configuration'][train,j],f'static_{j}','unique train objects') for j in range(3)])
 reach=np.zeros((500,720),bool);i=train_query['object_id'];o=train_query['forecast_origin']
 for h in [1,2,3]:reach[i,o+h]=True
 target=np.array([fit(v[:,:,j+2][reach&m[:,:,j+2]&train[:,None]],f'target_{j}','unique reachable visible train B object-month labels',True) for j in range(3)])
 return dict(input=inp.tolist(),static=static.tolist(),target=target.tolist(),target_fallback_means=target[:,0].tolist(),records=rows,ddof=0,fit_partition='train')
class InputReader:
 def __init__(self,store,statistics,partition):
  if partition not in PARTS:raise ValueError(partition)
  self.store=store;self.a=store.a;self.partition=partition;self.s=statistics
 def donor_sources(self,i,o,method):
  a=self.a
  if method not in METHODS:raise ValueError(method)
  if a['partition'][i]!=self.partition or a['kind'][i]!=1:raise ValueError('Query outside assigned B partition')
  if method=='self_only':return np.full(9,-1,np.int16),np.full((9,5),-1,np.int16)
  c=int(a['cell'][i]) if method=='matched_basket' else int(a['wrong_cell'][int(a['cell'][i])])
  excluded=i if method=='matched_basket' else c*10+i%10
  ids=np.array([j for j in range(c*10,c*10+10) if j!=excluded],np.int16)
  if i in ids or not np.all(a['partition'][ids]==self.partition):raise ValueError('Donor self/cross-partition reference')
  times=np.full((9,5),-1,np.int16)
  for k,d in enumerate(ids):
   f=a['observed_mask'][d,o-59:o+1]
   for j in range(5):
    ix=np.flatnonzero(f[:,j])
    if len(ix):times[k,j]=o-59+int(ix[-1])
  return ids,times
 def get(self,i,o,method='self_only'):
  if o<59 or o>716:raise ValueError('60-month/3-step bounds')
  a=self.a
  if a['partition'][i]!=self.partition or a['kind'][i]!=1:raise ValueError('B query partition mismatch')
  m=a['observed_mask'][i,o-59:o+1];values=a['values'][i,o-59:o+1];ix=np.maximum.accumulate(np.where(m,np.arange(60)[:,None],-1),axis=0)
  seen=ix>=0;columns=np.broadcast_to(np.arange(5),(60,5));gather=values[np.maximum(ix,0),columns]
  scale=np.array(self.s['input']);val=np.where(seen,(gather-scale[:,0])/scale[:,1],0.)
  agegap=np.where(seen,np.arange(60)[:,None]-ix,60)
  encoder=np.c_[val,m.astype(float),agegap/60,(~seen).astype(float),a['age_months'][o-59:o+1]/720,a['scheduled_observation'][i,o-59:o+1].astype(float)]
  decoder=np.c_[a['age_months'][o+1:o+4]/720,a['scheduled_observation'][i,o+1:o+4].astype(float)]
  ids,times=self.donor_sources(i,o,method);valid=times>=0;ref=np.r_[np.zeros(10),np.ones(10)];count=valid.sum(axis=0)
  for j in range(5):
   take=valid[:,j]
   if take.any():
    vv=a['values'][ids[take],times[take,j],j]
    ref[j]=np.median((vv-scale[j,0])/scale[j,1]);ref[j+5]=count[j]/9;ref[j+10]=np.median(o-times[take,j])/60;ref[j+15]=0
  st=np.array(self.s['static']);static=(a['configuration'][i]-st[:,0])/st[:,1]
  return dict(encoder_cont=encoder,decoder_known=decoder,static_configuration=static,basket_context=ref,basket_observed_mask=count>0,basket_count=count,source_object_ids=ids,source_step_indices=times,own_observed_mask=m.copy(),own_recency_months=agegap,own_never_in_window=~seen)
class SupervisionReader:
 def __init__(self,path,statistics,partition):
  if partition not in ['train','validation']:raise ValueError('Supervision loader only accepts train/validation')
  if 'isolated_evaluation' in Path(path).parts:raise ValueError('Evaluation package forbidden')
  a=load(path)
  allowed={'package_role','partition','dataset_seed','object_id','forecast_origin','window_id','horizons','target_channels','target_values','target_observed_mask','supervised_indices'}
  if set(a)!=allowed or str(a['package_role'])!='D00_VISIBLE_LABELS' or str(a['partition'])!=partition:raise ValueError('Not visible-only labels')
  self.a=a;self.scale=np.array(statistics['target'])
 def get(self,rows):
  m=self.a['target_observed_mask'][rows];y=self.a['target_values'][rows]
  return np.where(m,(y-self.scale[:,0])/self.scale[:,1],0.),m.copy()
 def indices(self):return self.a['supervised_indices'].copy()
class QueryDataset:
 """Shared on-demand indices; no materialized60-month windows or evaluation imports."""
 def __init__(self,seed_dir,partition,method,active_only=None):
  root=Path(seed_dir)
  if partition not in PARTS or method not in METHODS:raise ValueError('Invalid partition/method')
  self.store=VisibleStore(root/'visible/common_visible.npz');self.statistics=read(root/'training_statistics.json')
  self.q=self.store.queries(root/'queries'/f'{partition}.npz',partition);self.input=InputReader(self.store,self.statistics,partition);self.method=method
  self.labels=SupervisionReader(root/'supervision'/f'{partition}.npz',self.statistics,partition) if partition!='test' else None
  if active_only is None:active_only=partition!='test'
  if partition=='test' and active_only:raise ValueError('Test filtering forbidden')
  self.rows=self.labels.indices() if active_only else np.arange(len(self.q['object_id']))
 def __len__(self):return len(self.rows)
 def __getitem__(self,k):
  r=int(self.rows[k]);features=self.input.get(int(self.q['object_id'][r]),int(self.q['forecast_origin'][r]),self.method)
  labels=self.labels.get(r) if self.labels is not None else None
  return features,labels,dict(window_id=int(self.q['window_id'][r]),object_id=int(self.q['object_id'][r]),forecast_origin=int(self.q['forecast_origin'][r]))

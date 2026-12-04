"""Generate exactly thirteen original-size populations; metadata-only selection."""
from core import *
import types,warnings,gc
def design(block,source):
 r=rng(2,block);typ=r.integers(0,3,500);cut=r.integers(60,661,500);start=np.where(typ==1,cut,1);end=np.where(typ==0,cut,720);interval=r.choice([1,6,12],500);phase=np.array([r.integers(k) for k in interval]);ages=np.arange(1,721);inage=(ages>=start[:,None])&(ages<=end[:,None]);scheduled=((ages[None,:]-1-phase[:,None])%interval[:,None]==0);pointp=r.choice([0.,.2,.5],500);point=np.zeros((500,720),bool)
 for i in range(500):
  ids=np.flatnonzero(inage[i]&scheduled[i]);point[i,ids]=r.random(len(ids))<pointp[i]
 hasblock=r.random(500)<.5;blockstart=np.full(500,-1,int);missingblock=np.zeros((500,720),bool)
 for i in np.flatnonzero(hasblock):blockstart[i]=r.integers(start[i],end[i]-60+2);missingblock[i]=(ages>=blockstart[i])&(ages<blockstart[i]+60)
 measured=r.random((500,5))<.5;mask=inage[:,:,None]&scheduled[:,:,None]&~point[:,:,None]&~missingblock[:,:,None]&measured[:,None,:]
 conf=np.c_[np.zeros(500),source['static'][:,0],np.searchsorted([.94,1.06],source['static'][:,1],side='right')]
 meta=pd.DataFrame(dict(block_id=block,local_id=np.arange(500),object_id=2000000+block*500+np.arange(500),group_id=200000+block*50+source['cell'],age_type=np.array(['early','late','full'])[typ],start=start,end=end,cutoff=cut,interval=interval,phase=phase,point_probability=pointp,block_start=blockstart,E3=measured[:,2:].all(1),measured_count=measured.sum(1)))
 for j in range(5):meta['measured_'+str(j)]=measured[:,j]
 for i in range(500):
  oo=np.arange(max(59,int(start[i])-1),int(end[i])-24);support=mask[i,oo[:,None]+HS,2:];last=np.maximum.accumulate(np.where(mask[i],np.arange(720)[:,None],-9999),axis=0);own=(last[oo]>=oo[:,None]-59).any(1)
  eligible=bool(measured[i,2:].all() and len(oo) and support.any((0,1)).all() and (own&support.any((1,2))).any())
  meta.loc[i,'eligible']=eligible;meta.loc[i,'protocol_queries']=len(oo);meta.loc[i,'joint_supported_queries']=int((own&support.any((1,2))).sum())
 return dict(mask=mask,scheduled=scheduled,inage=inage,measured=measured,configuration=conf,cell=source['cell'],start=start,end=end),meta
def main():
 install_guard();verify_protocol();check_time();scope=dict(np=np,SEED=0,N_CELL=50,N_PER=10,T=720);exec(extract(OLD/'snapshots/source_simulator.py','simulate'),scope)
 allmeta=[];sourcerows=[]
 for block in range(13):
  check_time();d=O/f'source/block_{block:02d}';marker=d/'complete.json'
  if not valid_marker(marker):
   t=time.perf_counter();source=scope['simulate'](seed(1,block));timing('A_source_generation',time.perf_counter()-t,block=block)
   t=time.perf_counter();arrays,meta=design(block,source);timing('B_observation_metadata',time.perf_counter()-t,block=block)
   files=[]
   for k,x in dict(latent=source['latent'],**arrays).items():p=d/(k+'.npy');save_npy(p,x);files.append(p)
   atomic_csv(d/'object_metadata.csv',meta);files.append(d/'object_metadata.csv');mark(marker,files,source_seed_entropy=ROOT_ENTROPY,source_spawn_key=[1,block],design_spawn_key=[2,block],objects=500,groups=50,months=720)
   del source,arrays;gc.collect()
  allmeta.append(pd.read_csv(d/'object_metadata.csv'));sourcerows.append(dict(block_id=block,source_seed_entropy=str(ROOT_ENTROPY),source_spawn_key=f'1/{block}',design_spawn_key=f'2/{block}',objects=500,groups=50,source_latent_sha256=sha(d/'latent.npy'),metadata_sha256=sha(d/'object_metadata.csv'),marker=str(marker)))
  state('source',block+1,13);log(f'SOURCE {block+1}/13 complete; no outcomes scored')
 atomic_csv(O/'source_manifest.csv',sourcerows);meta=pd.concat(allmeta,ignore_index=True);atomic_csv(O/'candidate_manifest.csv',meta)
 if not valid_marker(O/'selection_frozen.json'):
  picks=[];cover=[]
  for a,age in enumerate(['early','late','full']):
   for b,iv in enumerate([1,6,12]):
    candidates=meta[(meta.age_type==age)&(meta.interval==iv)&meta.eligible].sort_values('object_id');chosen=rng(5,a,b).choice(candidates.object_id.to_numpy(),min(30,len(candidates)),replace=False);picks.extend(chosen.tolist());cover.append(dict(age_type=age,interval=iv,eligible=len(candidates),selected=len(chosen),shortfall=30-len(chosen),candidate_groups=candidates.group_id.nunique()))
  sel=meta[meta.object_id.isin(picks)].sort_values('object_id').reset_index(drop=True);sel['stratum']=sel.age_type+'_'+sel.interval.astype(str);sel['object_index']=np.arange(len(sel));atomic_csv(O/'selection_manifest.csv',sel);atomic_csv(O/'selection_coverage.csv',cover)
  qr=[];chunks=[];chunkid=0;qid=0
  for block,ss in sel.groupby('block_id',sort=True):
   chunk=[];count=0
   for row in ss.itertuples():
    oo=np.arange(max(59,row.start-1),row.end-24)
    if chunk and count+len(oo)>8000:chunks.append(dict(chunk_id=chunkid,block_id=int(block),queries=count,object_ids=chunk));chunkid+=1;chunk=[];count=0
    chunk.append(int(row.object_id));count+=len(oo)
    for origin in oo:qr.append(dict(query_id=qid,chunk_id=chunkid,block_id=block,object_id=row.object_id,object_index=row.object_index,local_id=row.local_id,group_id=row.group_id,origin=int(origin),origin_age_month=int(origin+1),age_type=row.age_type,interval=row.interval,stratum=row.stratum));qid+=1
   if chunk:chunks.append(dict(chunk_id=chunkid,block_id=int(block),queries=count,object_ids=chunk));chunkid+=1
  atomic_csv(O/'query_manifest.csv',qr);atomic_json(O/'chunks.json',chunks);mark(O/'selection_frozen.json',[O/'selection_manifest.csv',O/'query_manifest.csv',O/'selection_coverage.csv',O/'source_manifest.csv',O/'candidate_manifest.csv',O/'chunks.json'],selection_before_inference=True,no_effects_viewed=True)
 sel=pd.read_csv(O/'selection_manifest.csv');q=pd.read_csv(O/'query_manifest.csv');chunks=js(O/'chunks.json');stats={s:js(F/f'statistics/{s}.json') for s in pd.read_csv(O/'checkpoint_manifest.csv').scenario.unique()};scope=dict(np=np,warnings=warnings);exec(extract(F/'legacy_data_snapshot.py','features',True),scope)
 descriptors=[]
 for block in range(13):
  check_time();d=O/f'source/block_{block:02d}';a={p.stem:np.load(p,mmap_mode='r') for p in d.glob('*.npy')};mask=a['mask'];latest=np.maximum.accumulate(np.where(mask,np.arange(720)[None,:,None],-9999),axis=1)
  v=dict(a,partition=np.full(500,'independent'),object_id=np.arange(500));ctx=types.SimpleNamespace(v=v,mask=mask,latest=latest,active=np.ones(500,bool));uniform=np.stack([rng(3,block,i).uniform(-1,1,(720,5)) for i in range(500)]);fixed=a['latent']*(1+.05*uniform);del uniform
  for rep in [1,2,3]:
   z=np.stack([rng(4,rep,block,i).normal(size=(720,2)) for i in range(500)])
   for noise in [7,10]:
    scenario=f'normal{noise:02d}_r{rep}';values=fixed.copy();values[:,:,2:4]=np.maximum(a['latent'][:,:,2:4]*(1+noise/100*z),0);visible=np.where(mask,values,np.nan)
    for ch in [c for c in chunks if c['block_id']==block]:
     check_time();idx=q[q.chunk_id==ch['chunk_id']];ii=idx.local_id.to_numpy(dtype=np.int16);oo=idx.origin.to_numpy(dtype=np.int16);cache=O/f'cache/{scenario}/chunk_{ch["chunk_id"]:03d}';marker=cache/'complete.json'
     if valid_marker(marker):continue
     t=time.perf_counter();files=[]
     for arm in ['G0','G5']:
      f=scope['features'](ctx,ii,oo,arm,HS,visible,stats[scenario]);valid=f['source_object']>=0;so=f['source_object'];tm=f['source_time']
      assert np.all(~valid|((so!=ii[:,None,None])&(a['cell'][np.maximum(so,0)]==a['cell'][ii,None,None])&(tm<=oo[:,None,None])&(tm>=oo[:,None,None]-59)))
      assert np.all(~valid|mask[np.maximum(so,0),np.maximum(tm,0),np.arange(5)[None,None,:]])
      for key in ['encoder','decoder','static','reference']:
       assert np.isfinite(f[key]).all();p=cache/arm/(key+'.npy');save_npy(p,f[key]);files.append(p)
      if arm=='G5' and rep==1 and noise==7:
       for oid in idx.object_id.unique():
        take=idx.object_id.to_numpy()==oid;own=f['encoder'][take,:,5:10];refs=f['counts'][take]
        descriptors.append(dict(object_id=int(oid),group_id=int(idx.loc[take,'group_id'].iloc[0]),age_type=idx.loc[take,'age_type'].iloc[0],interval=int(idx.loc[take,'interval'].iloc[0]),queries=int(take.sum()),own_visible_scalar_density=float(own.mean()),own_target_scalar_density=float(own[:,:,2:].mean()),own_visit_density=float(own.any(2).mean()),donor_channel_coverage=float((refs>0).mean()),donor_target_coverage=float((refs[:,2:]>0).mean()),mean_donor_count=float(refs.mean())))
      del f
     tt=oo[:,None]+HS;truth=values[ii[:,None],tt,2:];vis=mask[ii[:,None],tt,2:];scheduled=np.broadcast_to((a['inage'][ii[:,None],tt]&a['scheduled'][ii[:,None],tt])[:,:,None],truth.shape).copy()
     for key,x in dict(truth=truth,visible_support=vis,scheduled_support=scheduled,query_id=idx.query_id.to_numpy(),object_id=idx.object_id.to_numpy(),origin=oo).items():p=cache/(key+'.npy');save_npy(p,x);files.append(p)
     mark(marker,files,scenario=scenario,chunk_id=ch['chunk_id'],queries=len(idx),truth_not_passed_to_model=True);timing('C_D_cache_and_scoring_targets',time.perf_counter()-t,scenario=scenario,chunk_id=ch['chunk_id'],queries=len(idx));log(f'CACHE {scenario} chunk {ch["chunk_id"]} complete')
    del visible,values
   del z
  del a,ctx,v,latest,fixed;gc.collect();state('cache_blocks',block+1,13)
 if descriptors:atomic_csv(O/'input_descriptors.csv',descriptors)
 groups=sel.groupby('group_id').agg(selected_targets=('object_id','size'),block_id=('block_id','first')).reset_index();groups['target_target_directed_donor_links']=groups.selected_targets*(groups.selected_targets-1);atomic_csv(O/'group_coverage.csv',groups)
 mark(O/'preparation_complete.json',[O/'selection_frozen.json',O/'input_descriptors.csv',O/'group_coverage.csv'],source_objects=6500,selected_targets=len(sel),queries=len(q),chunks=len(chunks),cache_conditions=6);state('prepared',6*len(chunks),6*len(chunks));log('PREPARATION COMPLETE: prediction phase may start; no effects computed')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  import traceback
  atomic_json(O/'exception_prepare.json',dict(time=now(),error=repr(e),traceback=traceback.format_exc()));raise

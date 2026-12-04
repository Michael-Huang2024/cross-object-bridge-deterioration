"""Frozen observation preparation. Only pre-redacted train/validation artifacts are read."""
from common import *
from legacy_data_snapshot import Data as LegacyData
class Data(LegacyData):
 def __init__(self):
  with np.load(PRIOR/'review_data/visible.npz') as z:self.v={k:z[k] for k in z.files}
  with np.load(PRIOR/'review_data/latent.npz') as z:self.latent=z['latent']
  v=self.v; self.active=v['partition']!='test';self.e3=v['measured'][:,2:].all(1)
  self.mask=v['mask'].copy()
  assert not self.mask[~self.active].any()
  assert np.isnan(v['values'][~self.active]).all() and np.isnan(self.latent[~self.active]).all()
  for c in np.unique(v['cell']): assert len(np.unique(v['partition'][v['cell']==c]))==1
  self.latest=np.maximum.accumulate(np.where(self.mask,np.arange(720)[None,:,None],-9999),axis=1)
  self.U=np.full((500,720,5),np.nan)
  for i in np.flatnonzero(self.active): self.U[i]=np.random.default_rng(np.random.SeedSequence([20261012,319,int(i)])).uniform(-1,1,(720,5))
  self.fixed=np.where(self.mask,self.latent*(1+.05*self.U),np.nan)
 def observation(self,sd,seed):
  if sd is None:return self.fixed.copy()
  result=self.fixed.copy()
  for i in np.flatnonzero(self.active):
   z=np.random.default_rng(np.random.SeedSequence([seed,int(i)])).normal(size=(720,2))
   result[i,:,2:4]=np.where(self.mask[i,:,2:4],np.maximum(self.latent[i,:,2:4]*(1+sd*z),0),np.nan)
  return result
 def make(self,values,part,arm):
  stats=self.stats(values);ii,oo,lm=self.queries(part,arm,HS);tt=oo[:,None]+HS
  raw=values[ii[:,None],tt,2:];sc=np.array(stats['target']);a=self.features(ii,oo,arm,HS,values,stats)
  a.update(target=np.where(lm,(raw-sc[:,0])/sc[:,1],0).astype('float32'),raw_target=np.where(lm,raw,np.nan),mask=lm,object_id=ii,forecast_origin=oo,window_id=ii.astype(np.int64)*720+oo,cell=self.v['cell'][ii])
  return a,stats
def main():
 assert not (O/'protocol.json').exists(), 'Preparation is immutable; use existing frozen caches to resume.'
 d=Data(); seeds=[202610131,202610132];trseeds=[610131,610132]
 scenarios=[dict(scenario='uniform05_r1',sd=None,noise_seed=20261012,training_seed=trseeds[0],repeat=1)]
 scenarios += [dict(scenario=f'normal{int(s*100):02d}_r{r+1}',sd=s,noise_seed=seeds[r],training_seed=trseeds[r],repeat=r+1) for s in [.07,.10] for r in range(2)]
 scenarios += [dict(scenario='normal0288675_r1',sd=.05/np.sqrt(3),noise_seed=seeds[0],training_seed=trseeds[0],repeat=1)]
 runs=[dict(**s,model=m,run=s['scenario']+'_'+m,status='pending') for s in scenarios for m in (['G5-noRef','G5'] if s['scenario'].startswith('normal028') else ['G0','G5-noRef','G5'])]
 protocol=dict(frozen_at=now(),data_source=str(PRIOR/'review_data'),source_seed=20261008,split_seed=610081,observation_mask_seed=610082,scenarios=scenarios,runs=runs,horizons=HS.tolist(),history=60,max_updates=600,validate_every=100,min_updates=400,patience=4,batch_size=128,lr=.001,clip=.5,selection='equal mean standardized observed validation RMSE across three variables pooled over horizons',damage_threshold=.99,damage_basis='latent >= .99 only offline; fixed historical near-saturation threshold',negative_policy='lower clip at zero; count raw negative observations before clipping; never clip predictions',fixed_other_channels=[0,1,4],uniform_seed_namespace=[20261012,319,'object_id'],normal_seed_namespace=['noise_seed','object_id'],noise_refresh='once per object/time/channel; shared across all arms; same Z scales normal levels',test='pre-redacted source only; no test training/evaluation',pilot_budget_reason='600 updates is a fixed small pilot cap, below prior 3000; cannot establish convergence; no old model reuse',reference_ablation='all 20 reference slots zero incl count, recency, missing; no reference metadata in input',pooled_summary='merge h6,h12,h24 residuals separately by variable; no cross-variable raw RMSE',object_equal='sqrt(mean(object MSE)); mean(object MAE); also report mean(object RMSE)',near_zero_mean=1e-8,seasonal='most recent actually observed same phase modulo12 within origin-59..origin; no interpolation or fallback')
 write('protocol.json',protocol);write('run_manifest.json',runs)
 noise_rows=[];checks=[];support=[]
 for s in scenarios:
  name=s['scenario'];values=d.observation(s['sd'],s['noise_seed']);save(f'observations/{name}',dict(values=values))
  assert np.array_equal(values[:,:,[0,1,4]],d.fixed[:,:,[0,1,4]],equal_nan=True)
  assert np.array_equal(np.isfinite(values),d.mask)
  for part in ['train','validation']:
   mask=d.mask&(d.v['partition']==part)[:,None,None]
   for j,ch in enumerate(CH):
    cl=d.latent[:,:,j][mask[:,:,j]];ob=values[:,:,j][mask[:,:,j]];rel=(ob[cl>0]/cl[cl>0]-1)
    # Reconstruct uncensored normal draws solely to audit boundary triggers.
    neg=0
    if s['sd'] is not None and j in [2,3]:
     for i in np.flatnonzero(d.v['partition']==part):
      z=np.random.default_rng(np.random.SeedSequence([s['noise_seed'],int(i)])).normal(size=(720,2))
      neg+=int(((d.latent[i,:,j]*(1+s['sd']*z[:,j-2])<0)&mask[i,:,j]).sum())
    noise_rows.append(dict(scenario=name,split=part,variable=ch,n=len(cl),relative_mean=float(rel.mean()),relative_sd=float(rel.std()),relative_min=float(rel.min()),relative_max=float(rel.max()),negative_before_clip=neg,zero_clean=int((cl==0).sum()),negative_after=int((ob<0).sum()),above_one=int((ob>1).sum()),noise_rmse=float(np.sqrt(np.mean((ob-cl)**2)))))
   for arm in ['G0','G5']:
    a,stats=d.make(values,part,arm);save(f'cache/{name}_{part}_{arm}',a);write(f'statistics/{name}.json',stats)
    ii=a['object_id'];oo=a['forecast_origin'];valid=a['source_object']>=0;so=a['source_object'];tm=a['source_time']
    assert np.isfinite(a['encoder']).all() and np.isfinite(a['reference']).all() and np.isfinite(a['target']).all()
    assert np.all(~valid|((tm<=oo[:,None,None])&(tm>=oo[:,None,None]-59)))
    assert np.all(~valid|((so!=ii[:,None,None])&(d.v['partition'][np.maximum(so,0)]==part)))
    assert np.array_equal(a['decoder'][:,:,0],((oo[:,None]+HS+1)/720).astype('float32'))
    if name=='uniform05_r1':
     old={p.stem:np.load(p,mmap_mode='r') for p in (PRIOR/f'cache/p05_long_{part}_{arm}').glob('*.npy')}
     for k in old:
      assert np.array_equal(a[k],old[k],equal_nan=True),k
     checks.append(dict(check=f'exact_uniform_legacy_cache_{part}_{arm}',passed=True,evidence=str(PRIOR/f'cache/p05_long_{part}_{arm}')))
    checks.append(dict(check=f'causal_finite_same_partition_{name}_{part}_{arm}',passed=True,evidence='prepare.py assertions + source_object/source_time.npy'))
    for j,ch in enumerate(TGT):
     for hi,h in enumerate(HS):
      m=a['mask'][:,hi,j];support.append(dict(scenario=name,split=part,model=arm,variable=ch,horizon=int(h),windows=len(ii),objects=len(np.unique(ii)),groups=len(np.unique(a['cell'])),label_pairs=int(m.sum()),label_objects=len(np.unique(ii[m])),label_groups=len(np.unique(a['cell'][m])),unique_labels=len(np.unique((ii.astype(int)*720+oo+h)[m]))))
    print('PREPARED',name,part,arm,len(ii),flush=True)
  g0=cache(name,'validation','G0');g5=cache(name,'validation','G5')
  for k in ['object_id','forecast_origin','mask','target','raw_target']:assert np.array_equal(g0[k],g5[k],equal_nan=True)
  nr=cache(name,'train','G5-noRef');assert not nr['reference'].any()
  for k in ['encoder','target','mask','static','decoder','window_id']:assert np.array_equal(nr[k],cache(name,'train','G5')[k])
 csv('noise_statistics.csv',noise_rows);csv('preflight_checks.csv',checks);csv('support.csv',support)
 write('input_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in [PRIOR/'review_data/visible.npz',PRIOR/'review_data/latent.npz',PRIOR/'data.py',PRIOR/'adapter.py',OLD/'snapshots/source_simulator.py',ROOT/'recording/会议录音_新录音8_转写.txt']})
 write('data_hashes.json',{str(p.relative_to(O)):sha(p) for p in (O/'cache').glob('*/*.npy')})
 write('preparation_complete.json',dict(time=now(),checks=len(checks),runs=len(runs)))
if __name__=='__main__': main()

"""Generalized Stage5A visible-input cache; no privileged truth importer."""
from common_run import *
import warnings
def prepare(seed,parts=('train','validation')):
 assert seed in SEEDS and set(parts)<= {'train','validation','test'}
 folder=DATA/f'seed_{seed}';stats=read(folder/'training_statistics.json');schema=read(DATA/'feature_schema.json')
 store=VisibleStore(folder/'visible/common_visible.npz');cache={};checks=[];start=time.perf_counter()
 for part in parts:
  q=store.queries(folder/'queries'/f'{part}.npz',part)
  if part!='test':
   sup=SupervisionReader(folder/'supervision'/f'{part}.npz',stats,part);rows=sup.indices() if part=='train' else np.arange(len(q['object_id']));y,mask=sup.get(rows)
   for key in ['object_id','forecast_origin','window_id']:assert np.array_equal(q[key],sup.a[key])
  else:
   assert (OUT/'fixed_checkpoint_manifest.csv').exists(),'Test inputs only after checkpoint freeze'
   rows=np.arange(len(q['object_id']));y=np.zeros((len(rows),3,3));mask=np.zeros_like(y,dtype=bool)
  reader=InputReader(store,stats,part);enc=np.empty((len(rows),60,22),np.float32);dec=np.empty((len(rows),3,2),np.float32);static=np.empty((len(rows),3),np.float32)
  for k,r in enumerate(rows):
   f=reader.get(int(q['object_id'][r]),int(q['forecast_origin'][r]),'self_only');enc[k]=f['encoder_cont'];dec[k]=f['decoder_known'];static[k]=f['static_configuration']
  refs={'self_only':np.tile(np.r_[np.zeros(10),np.ones(10)].astype(np.float32),(len(rows),1))}
  for method in METHODS[1:]:
   p=load(folder/'donor_provenance'/f'{part}_{method}.npz')
   assert np.array_equal(p['window_id'],q['window_id'])
   ids=p['source_object_ids'][rows];times=p['source_step_indices'][rows];valid=p['valid'][rows];orig=q['forecast_origin'][rows]
   assert np.all(ids!=q['object_id'][rows,None]) and np.all(store.a['partition'][ids]==part)
   assert np.all((times[valid]>=np.broadcast_to(orig[:,None,None]-59,times.shape)[valid])&(times[valid]<=np.broadcast_to(orig[:,None,None],times.shape)[valid]))
   assert np.all(store.a['observed_mask'][ids[:,:,None],np.maximum(times,0),np.arange(5)[None,None,:]][valid])
   scale=np.array(stats['input']);ref=np.tile(np.r_[np.zeros(10),np.ones(10)],(len(rows),1))
   for j in range(5):
    values=store.a['values'][ids,np.maximum(times[:,:,j],0),j];normalized=np.where(valid[:,:,j],(values-scale[j,0])/scale[j,1],np.nan)
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(normalized,axis=1)
    has=p['count'][rows,j]>0;ref[:,j]=np.where(has,median,0);ref[:,j+5]=p['count'][rows,j]/9;ref[:,j+10]=np.where(has,p['median_staleness_months'][rows,j]/60,1);ref[:,j+15]=~has
   refs[method]=ref.astype(np.float32)
  for k in np.unique(np.linspace(0,len(rows)-1,96,dtype=int)):
   r=rows[k]
   for method in METHODS:
    f=reader.get(int(q['object_id'][r]),int(q['forecast_origin'][r]),method)
    ok=all(np.array_equal(v,np.asarray(f[key],np.float32)) for v,key in [(enc[k],'encoder_cont'),(dec[k],'decoder_known'),(static[k],'static_configuration'),(refs[method][k],'basket_context')]);assert ok
    checks.append(dict(seed=seed,partition=part,row=int(r),method=method,exact_float32=True))
  cache[part]=dict(encoder=enc,decoder=dec,static=static,target=y.astype(np.float32),mask=mask,window_id=q['window_id'][rows],object_id=q['object_id'][rows],forecast_origin=q['forecast_origin'][rows],cell=store.a['cell'][q['object_id'][rows]],raw_query_rows=rows,**refs)
  for key in ['encoder','decoder','static','target']+METHODS:assert np.isfinite(cache[part][key]).all()
  dest=OUT/'cache'/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=True)
  path=dest/(part+'.npz')
  if path.exists():
   old=load(path);assert old.keys()==cache[part].keys() and all(np.array_equal(old[k],v) for k,v in cache[part].items()),'Cache mismatch on recovery'
  else:np.savez_compressed(path,**cache[part])
 csvwrite(OUT/f'cache_checks_{seed}_{"_".join(parts)}.csv',checks)
 return cache,stats,schema,time.perf_counter()-start

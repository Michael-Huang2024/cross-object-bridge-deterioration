from build import *
import warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
cfg=json.loads((O/'frozen_config.json').read_text());assert json.loads((O/'feasibility_status.json').read_text())['passed']
assert not (O/'cache').exists();(O/'cache').mkdir()
with np.load(O/'visible/database.npz') as a:v={k:a[k] for k in a.files}
values=v['values'];mask=v['mask'];E3=v['measured'][:,2:].all(1);E2=v['measured'][:,:2].all(1);tr=v['partition']=='train'
sc=[];records=[]
for j,ch in enumerate(cfg['channels']):
 ids=tr&(E3 if j>=2 else True);x=values[ids,:,j][mask[ids,:,j]];mu=float(x.mean()) if len(x) else 0.;sd=float(x.std()) if len(x) else 0.
 sc.append([mu,sd if sd>0 else 1.]);records.append(dict(channel=ch,fit='train E3' if j>=2 else 'all train',count=len(x),center=mu,scale=sc[-1][1],fallback=sd==0))
st=[]
for j in range(3):
 x=v['configuration'][tr&E3,j];st.append([float(x.mean()),float(x.std()) or 1.])
sc=np.array(sc);st=np.array(st);write('training_statistics.json',dict(channels=sc.tolist(),static=st.tolist(),target=sc[2:].tolist()));csv('scaler_provenance.csv',records)
schema=json.loads((R/'outputs/tft_gpu_development/20261004_194320_ET/model_feature_mapping.json').read_text()) if False else json.loads((R/'outputs/incomplete_dataset_build/20261004_192231_ET/feature_schema.json').read_text())
write('feature_schema.json',schema)
latest=np.maximum.accumulate(np.where(mask,np.arange(720)[None,:,None],-9999),axis=1)
def queries(ids):
 ii=[];oo=[]
 for i in ids:
  x=np.arange(max(59,v['start'][i]-1),v['end'][i]-3);ii.extend([i]*len(x));oo.extend(x)
 return np.array(ii,np.int16),np.array(oo,np.int16)
def features(ii,oo,arm,vals=values):
 hh=oo[:,None]+np.arange(-59,1);lt=latest[ii[:,None],hh];seen=lt>=hh[:,0,None,None]
 # latest must be inside this query's history, not just before current row.
 seen=lt>=oo[:,None,None]-59
 allowed=np.array([arm in ['G5','G55']]*2+[True]*3);seen&=allowed
 gathered=vals[ii[:,None,None],np.maximum(lt,0),np.arange(5)[None,None,:]]
 own=np.where(seen,(gathered-sc[:,0])/sc[:,1],0);m=mask[ii[:,None],hh]&allowed
 rec=np.where(seen,hh[:,:,None]-lt,60)/60
 enc=np.concatenate([own,m,rec,~seen,np.broadcast_to((hh+1)[:,:,None]/720,(len(ii),60,1)),v['scheduled'][ii[:,None],hh][:,:,None]],axis=-1).astype(np.float32)
 future=oo[:,None]+np.arange(1,4);dec=np.stack([(future+1)/720,v['scheduled'][ii[:,None],future]],axis=-1).astype(np.float32)
 static=((v['configuration'][ii]-st[:,0])/st[:,1]).astype(np.float32)
 refs=np.tile(np.r_[np.zeros(10),np.ones(10)],(len(ii),1)).astype(np.float32);counts=np.zeros((len(ii),5),np.int16)
 sources=np.full((len(ii),9,5),-1,np.int16);times=np.full_like(sources,-1)
 if arm!='G0':
  for i in np.unique(ii):
   k=np.flatnonzero(ii==i);ds=np.flatnonzero((v['cell']==v['cell'][i])&(np.arange(500)!=i)&(E2 if arm=='G2' else True))
   assert np.all(v['partition'][ds]==v['partition'][i]);n=len(ds)
   if not n:continue
   tt=latest[ds[None,:],oo[k,None]];valid=tt>=oo[k,None,None]-59
   if arm=='G2':valid[:,:,2:]=False
   nv=vals[ds[None,:,None],np.maximum(tt,0),np.arange(5)[None,None,:]];nv=np.where(valid,(nv-sc[:,0])/sc[:,1],np.nan)
   c=valid.sum(1);med=np.nanmedian(nv,axis=1);delay=np.nanmedian(np.where(valid,oo[k,None,None]-tt,np.nan),axis=1)
   counts[k]=c;refs[k]=np.c_[np.nan_to_num(med),c/9,np.where(c>0,delay/60,1),c==0]
   sources[k,:n]=np.where(valid,ds[None,:,None],-1);times[k,:n]=np.where(valid,tt,-1)
 return dict(encoder=enc,decoder=dec,static=static,reference=refs,counts=counts,source_object=sources,source_time=times)
checks=[];countsrows=[]
for part in ['train','validation']:
 for arm in cfg['arms']:
  selected=(v['partition']==part)&(E3 if arm in ['G0','G2'] or part=='validation' else True);ii,oo=queries(np.flatnonzero(selected));chs=np.arange(5) if arm=='G55' else np.arange(2,5)
  tt=oo[:,None]+np.arange(1,4);lm=mask[ii[:,None,None],tt[:,:,None],chs[None,None,:]];yt=values[ii[:,None,None],tt[:,:,None],chs[None,None,:]]
  keep=lm.any((1,2)) if part=='train' else np.ones(len(ii),bool);ii=ii[keep];oo=oo[keep];lm=lm[keep];yt=yt[keep]
  folder=O/'cache'/f'{part}_{arm}';folder.mkdir()
  # All saved numeric model inputs are derived only from visible values.
  d=features(ii,oo,arm);d.update(target=np.where(lm,(yt-sc[chs,0])/sc[chs,1],0).astype(np.float32),mask=lm,raw_target=np.where(lm,yt,np.nan),object_id=ii,forecast_origin=oo,window_id=ii.astype(np.int64)*720+oo,cell=v['cell'][ii])
  for k,a in d.items():np.save(folder/(k+'.npy'),a)
  assert all(np.isfinite(d[k]).all() for k in ['encoder','decoder','static','reference','target'])
  assert np.all((d['source_time']==-1)|(d['source_time']<=oo[:,None,None]))
  valid=d['source_object']>=0;assert np.all(np.where(valid,d['source_object']!=ii[:,None,None],True))
  for j,ch in enumerate(cfg['channels']):
   good=d['counts'][:,j]>0;countsrows.append(dict(partition=part,arm=arm,channel=ch,query_windows=len(ii),supervised_objects=len(np.unique(ii[lm.any((1,2))])),mean_donor_count=float(d['counts'][:,j].mean()),no_reference_fraction=float((~good).mean()),median_staleness_months=float(np.median(d['reference'][good,j+10]*60)) if good.any() else None))
  checks.append(dict(check=part+'_'+arm+'_finite_causal_self_exclusion',passed=True,windows=len(ii)))
  print('CACHE',part,arm,len(ii),flush=True)
  del d
def load(part,arm,key):return np.load(O/'cache'/f'{part}_{arm}'/(key+'.npy'),mmap_mode='r')
for k in ['encoder','decoder','static','target','mask','window_id']:
 assert np.array_equal(load('train','G0',k),load('train','G2',k));checks.append(dict(check='G0_G2_train_equal_'+k,passed=True))
for arm in cfg['arms']:
 assert np.array_equal(load('validation','G0','window_id'),load('validation',arm,'window_id'))
 for k in ['mask','target']:assert np.array_equal(load('validation','G0',k),load('validation',arm,k)[:,:,-3:])
checks.append(dict(check='all_four_common_T_validation_exact',passed=True))
# Future and hidden perturbation uses independent memory only; do not mutate frozen visible arrays.
ii=np.array([int(load('validation','G0','object_id')[0])]);oo=np.array([int(load('validation','G0','forecast_origin')[0])]);base=features(ii,oo,'G5');alt=values.copy();alt[~mask]=12345;alt[:,int(oo[0])+1:]=54321;other=features(ii,oo,'G5',alt)
assert all(np.array_equal(base[k],other[k]) for k in base);checks.append(dict(check='hidden_and_future_perturbation_no_input_change',passed=True))
# G2 never exposes U own history or any donor T.
g=load('train','G2','encoder');assert not g[:,:,:2].any() and not g[:,:,5:7].any()
g=load('train','G2','counts');assert not g[:,2:].any();checks.append(dict(check='G2_only_external_U_self_T',passed=True))
csv('data_checks.csv',checks);csv('observation_and_reference_counts.csv',countsrows)
write('cache_status.json',dict(passed=True,completed=now(),hidden_source_loaded=False))

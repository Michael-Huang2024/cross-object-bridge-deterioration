"""Original G0/G5 eligibility, own-variable and reference rules; explicit label offsets."""
from common import *
import warnings
class Data:
 def __init__(self):
  with np.load(OLD/'visible/database.npz') as z:self.v={k:z[k] for k in z.files}
  with np.load(OLD/'source/complete_source.npz') as z:self.latent=z['latent'];self.noisy=z['noisy'];self.noise_sd=z['noise_sd']
  v=self.v;self.active=v['partition']!='test';self.e3=v['measured'][:,2:].all(1)
  assert np.array_equal(v['object_id'],np.arange(500))
  for c in np.unique(v['cell']):assert len(np.unique(v['partition'][v['cell']==c]))==1
  self.mask=v['mask'].copy();self.mask[~self.active]=False
  self.latent[~self.active]=np.nan;self.noisy[~self.active]=np.nan;v['values'][~self.active]=np.nan
  self.latest=np.maximum.accumulate(np.where(self.mask,np.arange(720)[None,:,None],-9999),axis=1)
  self.U=np.full((500,720,5),np.nan)
  for i in np.flatnonzero(self.active):self.U[i]=np.random.default_rng(np.random.SeedSequence([20261012,319,i])).uniform(-1,1,(720,5))
 def values(self,noise):
  if noise=='original':return self.v['values']
  p={'p02':.02,'p05':.05}[noise];return np.where(self.mask,self.latent*(1+p*self.U),np.nan)
 def stats(self,values):
  v=self.v;tr=v['partition']=='train';sc=[]
  for j in range(5):
   ids=tr&(self.e3 if j>=2 else True);x=values[ids,:,j][self.mask[ids,:,j]];sc.append([float(x.mean()),float(x.std()) or 1.])
  st=np.array([[float(v['configuration'][tr&self.e3,j].mean()),float(v['configuration'][tr&self.e3,j].std()) or 1.] for j in range(3)])
  return dict(channels=np.array(sc).tolist(),static=st.tolist(),target=np.array(sc)[2:].tolist())
 def queries(self,part,arm,offsets):
  assert part in ['train','validation'];v=self.v;ii=[];oo=[]
  eligible=(v['partition']==part)&(self.e3 if part=='validation' or arm=='G0' else True)
  for i in np.flatnonzero(eligible):
   orig=np.arange(max(59,v['start'][i]-1),v['end'][i]-max(offsets));ii.extend([i]*len(orig));oo.extend(orig)
  ii=np.array(ii,dtype=np.int16);oo=np.array(oo,dtype=np.int16);tt=oo[:,None]+offsets
  lm=self.mask[ii[:,None],tt,2:];keep=lm.any((1,2)) if part=='train' else np.ones(len(ii),bool)
  return ii[keep],oo[keep],lm[keep]
 def features(self,ii,oo,arm,offsets,values,stats):
  v=self.v;sc=np.array(stats['channels']);st=np.array(stats['static']);hh=oo[:,None]+np.arange(-59,1);lt=self.latest[ii[:,None],hh]
  allowed=np.array([arm=='G5']*2+[True]*3);seen=(lt>=oo[:,None,None]-59)&allowed
  g=values[ii[:,None,None],np.maximum(lt,0),np.arange(5)[None,None,:]]
  own=np.where(seen,(g-sc[:,0])/sc[:,1],0);obs=self.mask[ii[:,None],hh]&allowed;rec=np.where(seen,hh[:,:,None]-lt,60)/60
  enc=np.concatenate([own,obs,rec,~seen,((hh+1)/720)[:,:,None],v['scheduled'][ii[:,None],hh][:,:,None]],axis=-1).astype('float32')
  tt=oo[:,None]+offsets;dec=np.stack([(tt+1)/720,v['scheduled'][ii[:,None],tt]],axis=-1).astype('float32');static=((v['configuration'][ii]-st[:,0])/st[:,1]).astype('float32')
  refs=np.tile(np.r_[np.zeros(10),np.ones(10)],(len(ii),1)).astype('float32');counts=np.zeros((len(ii),5),np.int16);so=np.full((len(ii),9,5),-1,np.int16);stimes=so.copy()
  if arm=='G5':
   for i in np.unique(ii):
    k=np.flatnonzero(ii==i);ds=np.flatnonzero((v['cell']==v['cell'][i])&(v['object_id']!=i));assert np.all(v['partition'][ds]==v['partition'][i]) and self.active[ds].all()
    tm=self.latest[ds[None,:],oo[k,None]];valid=tm>=oo[k,None,None]-59;raw=values[ds[None,:,None],np.maximum(tm,0),np.arange(5)]
    nv=np.where(valid,(raw-sc[:,0])/sc[:,1],np.nan);count=valid.sum(1)
    with warnings.catch_warnings():
     warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(nv,1);delay=np.nanmedian(np.where(valid,oo[k,None,None]-tm,np.nan),1)
    refs[k]=np.c_[np.nan_to_num(med),count/9,np.where(count>0,delay/60,1),count==0];counts[k]=count
    so[k,:len(ds)]=np.where(valid,ds[None,:,None],-1);stimes[k,:len(ds)]=np.where(valid,tm,-1)
  return dict(encoder=enc,decoder=dec,static=static,reference=refs,counts=counts,source_object=so,source_time=stimes)
 def arrays(self,noise,span,part,arm):
  offsets=np.array([1,2,3] if span=='short' else [6,12,24]);values=self.values(noise);stats=self.stats(values);ii,oo,lm=self.queries(part,arm,offsets);tt=oo[:,None]+offsets
  raw=values[ii[:,None],tt,2:];sc=np.array(stats['target']);f=self.features(ii,oo,arm,offsets,values,stats)
  f.update(target=np.where(lm,(raw-sc[:,0])/sc[:,1],0).astype('float32'),raw_target=np.where(lm,raw,np.nan),mask=lm,object_id=ii,forecast_origin=oo,window_id=ii.astype(np.int64)*720+oo,cell=self.v['cell'][ii])
  return f,stats

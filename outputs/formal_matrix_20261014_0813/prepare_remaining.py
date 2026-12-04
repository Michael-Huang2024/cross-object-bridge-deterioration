"""Only called after all continuation gates pass. Never loads unredacted test."""
from prepare import Data
from common import *
def main():
 assert read('authorization.json')['remaining48_approved']
 hashes=read('input_hashes.json');prior_hash=read(PILOT/'data_hashes.json')
 for name,h in prior_hash.items():
  if any(s in name for s in ['normal07_r1_','normal07_r2_']):
   assert sha(PILOT/name)==h;hashes[str(PILOT/name)]=h
 for name in ['normal07_r1','normal07_r2']:
  for p in [PILOT/f'observations/{name}/values.npy',O/f'statistics/{name}.json']:hashes[str(p)]=sha(p)
 d=Data()
 for s in read('protocol.json')['scenarios']:
  if s['repeat']!=3:continue
  name=s['scenario'];values=d.observation(s['sd'],s['noise_seed']);save(f'observations/{name}',dict(values=values))
  assert np.array_equal(np.isfinite(values),d.mask)
  for part in ['train','validation']:
   for arm in ['G0','G5']:
    a,stats=d.make(values,part,arm);save(f'cache/{name}_{part}_{arm}',a);write(f'statistics/{name}.json',stats)
    valid=a['source_object']>=0;tm=a['source_time'];so=a['source_object'];ii=a['object_id'];oo=a['forecast_origin']
    assert np.all(~valid|((tm<=oo[:,None,None])&(tm>=oo[:,None,None]-59)))
    assert np.all(~valid|((so!=ii[:,None,None])&(d.v['partition'][np.maximum(so,0)]==part)))
    assert np.isfinite(a['encoder']).all() and np.isfinite(a['reference']).all() and np.isfinite(a['target']).all()
  for k in ['object_id','forecast_origin','mask','target','raw_target']:assert np.array_equal(cache(name,'validation','G0')[k],cache(name,'validation','G5')[k],equal_nan=True)
  for p in [O/f'observations/{name}/values.npy',O/f'statistics/{name}.json']+list((O/'cache').glob(name+'*/*.npy')):hashes[str(p)]=sha(p)
 write('formal_input_hashes.json',hashes);write('remaining_preparation_complete.json',dict(time=now(),passed=True))
if __name__=='__main__':main()

"""Seed101 preprocessing invariance tests only; no model or prediction calls."""
from design_common import *
def run(out,cfg,df,m,L):
 # Sole numeric source allowed by the Stage4A design. No formal arrays are loaded.
 with np.load(SOURCE/'seed_101/monthly_source.npz',allow_pickle=False) as z:x=z['noisy']
 f=m['final_observed'];train=df.partition.to_numpy()=='train';checks=[]
 def ck(n,b):checks.append(dict(check=n,passed=bool(b),dataset_seed=101,scope='preprocessing only; no prediction'))
 def scaling(data):
  return np.array([[data[train,:,j][f[train,:,j]].mean(),data[train,:,j][f[train,:,j]].std()] for j in range(5)])
 scale=scaling(x);ck('all_train_visible_scales_defined',np.isfinite(scale).all() and (scale[:,1]>0).all())
 def encode(data,i,o,visible=f):
  start=o-L+1;own=np.zeros((L,22));own[:,20]=AGES[start:o+1]/720;own[:,21]=m['scheduled_observation'][i,start:o+1]
  for j in range(5):
   last=-1
   for k,t in enumerate(range(start,o+1)):
    observed=visible[i,t,j]
    if observed:last=t
    own[k,j]=(data[i,last,j]-scale[j,0])/scale[j,1] if last>=0 else 0
    own[k,5+j]=observed;own[k,10+j]=(t-last)/L if last>=0 else 1;own[k,15+j]=last<0
  refs=np.zeros(20);refs[15:]=1;refs[10:15]=1;ids=np.arange((i//10)*10,(i//10)*10+10);ids=ids[ids!=i]
  sources=[]
  for j in range(5):
   values=[];staleness=[]
   for donor in ids:
    ts=np.flatnonzero(visible[donor,start:o+1,j])+start
    if len(ts):
     t=int(ts[-1]);values.append((data[donor,t,j]-scale[j,0])/scale[j,1]);staleness.append(o-t);sources.append((int(donor),t,j))
   if values:refs[j]=np.median(values);refs[5+j]=len(values)/9;refs[10+j]=np.median(staleness)/L;refs[15+j]=0
  return own,refs,sources
 q=queries(m,L);ids=np.flatnonzero((df.kind==1)&(df.partition=='test'))
 # First, middle, last test object IDs and midpoint of each fixed eligible range.
 for i in ids[[0,len(ids)//2,-1]]:
  origins=np.flatnonzero(q[i]);o=int(origins[len(origins)//2]);a,b,sources=encode(x,int(i),o)
  changed=x.copy();changed[:,o+1:]=987654321.;a2,b2,_=encode(changed,int(i),o)
  ck(f'future_values_do_not_change_features_{i}_{o}',np.array_equal(a,a2) and np.array_equal(b,b2))
  changed=x.copy();changed[~f]=-987654321.;a2,b2,_=encode(changed,int(i),o)
  ck(f'hidden_values_do_not_change_features_{i}_{o}',np.array_equal(a,a2) and np.array_equal(b,b2))
  vf=f.copy();vf[:,o+1:]=~vf[:,o+1:];a2,b2,_=encode(x,int(i),o,vf)
  ck(f'future_realized_masks_do_not_change_features_{i}_{o}',np.array_equal(a,a2) and np.array_equal(b,b2))
  ck(f'donor_cutoff_identity_partition_{i}_{o}',all(d!=i and d//10==i//10 and t<=o and t>=o-L+1 and f[d,t,j] for d,t,j in sources))
  ck(f'finite_features_age_is_actual_input_{i}_{o}',np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a[:,20],AGES[o-L+1:o+1]/720))
 changed=x.copy();changed[~train]=123456789.;ck('validation_test_values_do_not_change_training_scalers',np.array_equal(scale,scaling(changed)))
 changed=x.copy();changed[~f]=123456789.;ck('hidden_training_values_do_not_change_scalers',np.array_equal(scale,scaling(changed)))
 # Deliberate empty-input fixture verifies fallback without accessing complete noisy.
 i=int(ids[0]);o=int(np.flatnonzero(q[i])[L//2]);a,b,_=encode(x,i,o,np.zeros_like(f))
 ck('no_history_no_donor_zero_after_scaling_plus_flags',np.all(a[:,:5]==0) and np.all(a[:,15:20]==1) and np.all(b[:10]==0) and np.all(b[15:]==1))
 # Demonstrate arbitrary target/horizon mask accounting, not an implemented Torch loss.
 fixture=np.array([[[1,0,1],[0,1,0],[1,0,0]],[[0,0,0],[1,0,0],[0,1,1]]],bool)
 ck('nine_target_horizon_denominators_can_differ',np.unique(fixture.sum(axis=0)).size>1)
 csvwrite(out/'seed101_causal_interface_checks.csv',checks)
 return checks

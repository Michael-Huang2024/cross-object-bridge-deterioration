from pathlib import Path
import numpy as np, pandas as pd, json, hashlib, ast, time, shutil
from datetime import datetime
from zoneinfo import ZoneInfo
O=Path(__file__).resolve().parent; R=O.parents[2]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(n,x): (O/n).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def csv(n,x):pd.DataFrame(x).to_csv(O/n,index=False)
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
if __name__=='__main__':
 assert not (O/'frozen_config.json').exists()
 cfg=dict(created=now(),source_seed=20261008,split_seed=610081,observation_seed=610082,initialization_seeds=[610083,610084],
  population=500,cells=50,months=720,history=60,horizons=[1,2,3],channels=['Deff','Jcl','Csurf','Crebar','Damage'],
  arms=['G0','G2','G5','G55'],age_mapping='age_months=simulation_step_index+1; newly adopted uncalibrated model months',
  observation_order=['age category and uniform inclusive cutoff60..660','interval and random phase','point deletion at scheduled visits','Bernoulli0.5 block of60 within age range','independent Bernoulli0.5 variable retention'],
  query_rule='origin indices59..716 within assigned age range, all three labels also within range; history may contain structural age-outside gaps explicitly masked',
  age_groups='fixed origin ages1..240,241..480,481..720; target may cross group boundary; no outcome-based cutoffs',
  U_subgroup='G2 has at least one visible donor for BOTH U channels in causal history; fixed before training',
  reference='same-cell other objects; latest per donor/channel within origin-59..origin then median,count/9,median recency/60,missing',
  loss='per-variable visible-label MSE across all horizons then square root; equal mean across supported variables; empty components excluded, entire empty batch skips step',
  validation='equal mean of three T normalized RMSE pooled over visible labels/all horizons on common validation E3; strict decrease; G55 same T selection',
  max_budget_seconds=3600,selection_note='No-reference 3D baseline is this development implementation choice, not a quoted advisor requirement',
  optimizer='Adam',lr=.001,weight_decay=0.,clip=.5,batch_size=128,dtype='float32',dropout=.1,
  hidden_size=32,hidden_continuous_size=16,attention_head_size=4,lstm_layers=1,AMP=False,TF32=False,compile=False,
  training_budget='PENDING GPU timing; no comparison training before separate signed budget freeze')
 write('frozen_config.json',cfg);(O/'frozen_config.sha256').write_text(sha(O/'frozen_config.json'))
 # Hash all preexisting project evidence, excluding new experiment, reinstallable caches and VCS internals.
 rows=[]
 for p in R.rglob('*'):
  if not p.is_file() or O in p.parents or any(x in p.parts for x in ['.git','__pycache__','.venv','node_modules']):continue
  rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
 csv('old_files_sha256.csv',rows);print('FROZEN',len(rows),sum(x['bytes'] for x in rows),flush=True)
 (O/'source').mkdir();(O/'visible').mkdir();(O/'snapshots').mkdir()
 src=R/'src/run_experiment.py';text=src.read_text(encoding='utf-8');tree=ast.parse(text)
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='simulate')
 original=ast.get_source_segment(text,fn)
 # Capture already-drawn quantities; no additional random calls. Full new source uses original formula at T720.
 instrumented=original.replace('static = np.zeros((n, 2))','static = np.zeros((n, 2))\n    multipliers = np.zeros((n,2))')
 instrumented=instrumented.replace('obj_exp, obj_trans = rng.lognormal(0, 0.075, 2)','obj_exp, obj_trans = rng.lognormal(0, 0.075, 2)\n        multipliers[i] = [obj_exp,obj_trans]')
 instrumented=instrumented.replace('return latent, observed, cell, kind, static, reference','return dict(latent=latent,noisy=noisy,cell=cell,kind=kind,static=static,exposure=exposure,transport=transport,wet=wet,multipliers=multipliers,noise_sd=noise_sd)')
 mod='import numpy as np\nSEED=20261008\nN_CELL,N_PER,T=50,10,720\n'+instrumented+'\n'
 (O/'snapshots/source_simulator.py').write_text(mod,encoding='utf-8')
 scope={};exec(compile(mod,'source_simulator.py','exec'),scope);z=scope['simulate'](cfg['source_seed'])
 assert z['noisy'].shape==(500,720,5) and np.isfinite(z['noisy']).all()
 np.savez_compressed(O/'source/complete_source.npz',**z,age_months=np.arange(1,721),object_id=np.arange(500))
 write('source/provenance.json',dict(original_path=str(src),sha256=sha(src),function='simulate',lines=[fn.lineno,fn.end_lineno],
  changes='New independent source T=720; retain formulas/distributions and original RNG/call structure. Capture parameters only. No old arrays/masks/weights loaded.',
  initial_state={'Crebar':.015,'Damage':0,'Deff':None,'Jcl':None,'Csurf':None},units='simulation units; months uncalibrated'))
 rng=np.random.Generator(np.random.PCG64(cfg['split_seed']));perm=rng.permutation(50);pc=np.full(50,'test',dtype='<U10');pc[perm[:30]]='train';pc[perm[30:40]]='validation';part=pc[z['cell']]
 rng=np.random.Generator(np.random.PCG64(cfg['observation_seed']));initial=rng.bit_generator.state
 typ=rng.integers(0,3,500);cut=rng.integers(60,661,500);start=np.where(typ==1,cut,1);end=np.where(typ==0,cut,720)
 interval=rng.choice([1,6,12],500);phase=np.array([rng.integers(k) for k in interval]);ages=np.arange(1,721)
 inage=(ages>=start[:,None])&(ages<=end[:,None]);scheduled=((ages[None,:]-1-phase[:,None])%interval[:,None]==0)
 pointp=rng.choice([0.,.2,.5],500);point=np.zeros((500,720),bool)
 for i in range(500):
  ids=np.flatnonzero(inage[i]&scheduled[i]);point[i,ids]=rng.random(len(ids))<pointp[i]
 hasblock=rng.random(500)<.5;blockstart=np.full(500,-1,int);block=np.zeros((500,720),bool)
 for i in np.flatnonzero(hasblock):
  blockstart[i]=rng.integers(start[i],end[i]-60+2);block[i]=(ages>=blockstart[i])&(ages<blockstart[i]+60)
 measured=rng.random((500,5))<.5
 mask=inage[:,:,None]&scheduled[:,:,None]&~point[:,:,None]&~block[:,:,None]&measured[:,None,:]
 values=np.where(mask,z['noisy'],np.nan);assert np.array_equal(values[mask],z['noisy'][mask]) and np.isnan(values[~mask]).all()
 config=np.c_[np.zeros(500),z['static'][:,0],np.searchsorted([.94,1.06],z['static'][:,1],side='right')]
 np.savez_compressed(O/'visible/database.npz',values=values,mask=mask,configuration=config,cell=z['cell'],kind=z['kind'],partition=part,object_id=np.arange(500),age_months=ages,scheduled=scheduled,in_age=inage,point_deleted=point,block_deleted=block,measured=measured,start=start,end=end)
 E3=measured[:,2:].all(1);E2=measured[:,:2].all(1)
 inventory=[]
 for i in range(500):inventory.append(dict(object_id=i,cell=int(z['cell'][i]),partition=part[i],kind=int(z['kind'][i]),age_type=['early','late','full'][typ[i]],start=int(start[i]),end=int(end[i]),cutoff=int(cut[i]),interval=int(interval[i]),phase=int(phase[i]),point_probability=pointp[i],block_start=int(blockstart[i]),variables='|'.join(np.array(cfg['channels'])[measured[i]]),dimension=int(measured[i].sum()),E3=bool(E3[i]),E2=bool(E2[i])))
 csv('object_plan.csv',inventory);write('observation_rng_states.json',dict(initial=initial,final=rng.bit_generator.state))
 counts=[]
 for p in ['train','validation','test']:
  ids=part==p
  for name,m in [('all',np.ones(500,bool)),('E3',E3),('E2',E2),('E3_overlap_E2',E3&E2)]:
   b=ids&m;counts.append(dict(partition=p,category=name,objects=int(b.sum()),cells=int(len(np.unique(z['cell'][b])))))
 csv('eligibility_counts.csv',counts)
 csv('variable_combination_counts.csv',[dict(pattern=format(k,'05b'),variables='|'.join(np.array(cfg['channels'])[[bool(k&(1<<j)) for j in range(5)]]),objects=int(((measured*(2**np.arange(5))).sum(1)==k).sum())) for k in range(32)])
 pd.DataFrame(inventory).groupby(['partition','dimension']).size().reset_index(name='objects').to_csv(O/'dimension_counts.csv',index=False)
 def query(ids):
  ii=[];oo=[]
  for i in ids:
   origins=np.arange(max(59,start[i]-1),end[i]-3);ii.extend([i]*len(origins));oo.extend(origins)
  return np.array(ii,int),np.array(oo,int)
 gates=[];querycounts=[];refrows=[]
 for p in ['train','validation']:
  ids=np.flatnonzero((part==p)&E3);ii,oo=query(ids)
  lm=mask[ii[:,None],oo[:,None]+np.arange(1,4),2:]
  gates.extend([dict(check=p+'_E3_objects',value=len(ids),minimum=10 if p=='train' else 5,passed=bool(len(ids)>=(10 if p=='train' else 5))),dict(check=p+'_E3_cells',value=len(np.unique(z['cell'][ids])),minimum=5 if p=='train' else 3,passed=bool(len(np.unique(z['cell'][ids]))>=(5 if p=='train' else 3)))])
  for j,ch in enumerate(cfg['channels'][2:]):gates.append(dict(check=p+'_labels_'+ch,value=int(lm[:,:,j].sum()),minimum=1,passed=bool(lm[:,:,j].any())))
  rc=np.zeros((len(ii),5),np.int16);stale=np.full((len(ii),5),np.nan)
  latest=np.maximum.accumulate(np.where(mask,np.arange(720)[None,:,None],-9999),axis=1)
  for k,(i,o) in enumerate(zip(ii,oo)):
   ds=np.flatnonzero((z['cell']==z['cell'][i])&E2&(np.arange(500)!=i));tt=latest[ds,o];valid=tt>=o-59;rc[k]=valid.sum(0)
   for j in range(5):
    if valid[:,j].any():stale[k,j]=np.median(o-tt[valid[:,j],j])
  for j,ch in enumerate(cfg['channels'][:2]):gates.append(dict(check=p+'_actual_U_reference_'+ch,value=int((rc[:,j]>0).sum()),minimum=1,passed=bool((rc[:,j]>0).any())))
  np.savez_compressed(O/f'visible/{p}_E3_queries.npz',object_id=ii,origin=oo,label_mask=lm,G2_potential_counts=rc[:,:2],G2_staleness=stale[:,:2],has_U=(rc[:,:2]>0).all(1))
  for j,ch in enumerate(cfg['channels']):refrows.append(dict(partition=p,query_set='E3',eligible_pool='other E2',channel=ch,windows=len(ii),mean_donors=float(rc[:,j].mean()),no_reference_fraction=float((rc[:,j]==0).mean()),median_staleness=float(np.nanmedian(stale[:,j])) if np.isfinite(stale[:,j]).any() else None,input_allowed_G2=j<2))
  for arm in cfg['arms']:
   qi,qo=query(np.flatnonzero((part==p)&(E3 if arm in ['G0','G2'] or p=='validation' else True)));channels=np.arange(5) if arm=='G55' else np.arange(2,5)
   labels=mask[qi[:,None,None],(qo[:,None]+np.arange(1,4))[:,:,None],channels[None,None,:]]
   querycounts.append(dict(partition=p,arm=arm,eligible_objects=len(np.unique(qi)),candidate_windows=len(qi),supported_windows=int(labels.any((1,2)).sum()),label_values=int(labels.sum())))
 csv('feasibility_gates.csv',gates);csv('observation_and_reference_counts.csv',refrows);csv('window_counts.csv',querycounts)
 write('feasibility_status.json',dict(passed=all(x['passed'] for x in gates),checks=gates,created=now()))
 print(json.dumps(dict(gates=gates,counts=counts,windows=querycounts)),flush=True)

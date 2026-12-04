from pathlib import Path
import csv,json,hashlib,argparse
import numpy as np
import pandas as pd
ROOT=Path(r'D:\P2_0927_01');SOURCE=ROOT/'outputs/extended_monthly_source/20261004_184616_ET'
SEEDS=[101,613,827,1031,1217,1459];CHANNELS=['Deff','Jcl','Csurf','Crebar','Damage'];AGES=np.arange(1,721)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rows):
 if rows:pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def output_arg():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).parent);out=p.parse_args().output.resolve()
 assert out.is_relative_to(ROOT/'outputs/incomplete_experiment_design');return out
def scenarios():
 # All choices are identity/time-based synthetic stress tests, not field inspection regimes.
 rows=[
 ('D00','CORE: one heterogeneous common database','within D00: Self/Matched/Wrong/Persistence','primary database','bands240','mixed','mixed','mixed','mixed23','all five heterogeneity mechanisms coexist among the same 500 objects'),
 ('E01','Align record age, same length','D00','explanatory age composition','early240','mixed','mixed','mixed','mixed23','all records1..240; does not isolate age from state composition'),
 ('E02','Monthly schedule','D00','explanatory frequency','bands240',1,'mixed','mixed','mixed23','all other per-object assignments identical to D00'),
 ('E03','Remove random point loss','D00','explanatory point loss','bands240','mixed',0,'mixed','mixed23','same underlying uniform draws retained'),
 ('E04','Remove contiguous block loss','D00','explanatory block loss','bands240','mixed','mixed',0,'mixed23','same underlying block starts retained'),
 ('E05','Original AB/XYZ visibility','D00','explanatory measurement protocol','bands240','mixed','mixed','mixed','original','count and composition change together; not a pure equal-budget test'),
 ('R00','Long trajectory reference','within R00 only','reference, not old A1','full',1,0,0,'original','new common interface; old32-month models/results remain untouched')]
 return [dict(id=i,purpose=p,control=c,comparison_type=typ,age_rule=age,interval=iv,point_probability=pr,block_length=bl,variable_rule=vr,description=d,phase_rule='(age_months-1) % interval == floor(U_phase*object_interval)',block_count='half objects one block; others zero' if bl=='mixed' else 0,block_start_rule='uniform integer in [record_start,record_end-59], 60-month blocks; shared object U',point_denominator='scheduled visits within age range, deleting all measured variables together; conditional scalar counts also reported',allocation='balanced within partition and original kind for age/interval/point severity/block presence/channel count; arbitrary channel permutations independent per object',rng='PCG64 SeedSequence([namespace,dataset_seed,stream_id]); common uniforms across scenarios',record_months=240 if age!='full' else 720) for i,p,c,typ,age,iv,pr,bl,vr,d in rows]
def metadata(seed):
 # Deliberately do not open formal trajectory NPZ/CSV values.
 df=pd.read_csv(SOURCE/f'seed_{seed}/object_inventory.csv',usecols=['dataset_seed','original_object_id','cell','kind','partition','EnvironmentClass','CoverThickness','MaterialClass'])
 assert np.array_equal(df.original_object_id,np.arange(500)) and df.dataset_seed.eq(seed).all()
 assert np.array_equal(df.cell,np.arange(500)//10) and np.array_equal(df.kind,np.tile([0]*4+[1]*6,50))
 assert df.groupby('partition').cell.nunique().to_dict()=={'test':10,'train':30,'validation':10}
 return df
def base_random(seed,df,cfg):
 ns=cfg['rng']['development_namespace'] if seed==101 else cfg['rng']['formal_namespace']
 def rng(i):return np.random.Generator(np.random.PCG64(np.random.SeedSequence([ns,seed,i])))
 def balanced(n,stream):
  a=np.empty(500,dtype=np.int16);r=rng(stream)
  for part in ['train','validation','test']:
   for kind in [0,1]:
    ids=df.index[(df.partition==part)&(df.kind==kind)].to_numpy();perm=r.permutation(ids);a[perm]=np.arange(len(ids))%n
  return a
 order=np.array([rng(1000+i).permutation(5) for i in range(500)])
 mapping=np.empty(50,dtype=np.int16);r=rng(31)
 for part in ['train','validation','test']:
  cells=np.unique(df.loc[df.partition==part,'cell']);p=r.permutation(cells);mapping[p]=np.roll(p,1)
 return dict(age_band=balanced(3,11),interval_group=balanced(3,12),restricted_pair=balanced(3,13),channel_count=balanced(2,14)+2,phase_u=rng(15).random(500),point_u=rng(16).random((500,720)),block_u=rng(17).random(500),point_group=balanced(3,18),block_present=balanced(2,19).astype(bool),channel_order=order,wrong_cell=mapping)
def build_masks(sc,df,r):
 ageband=r['age_band'] if sc['age_rule']=='bands240' else np.zeros(500,dtype=int)
 start=1+ageband*240 if sc['age_rule']!='full' else np.ones(500,dtype=int)
 end=start+(240 if sc['age_rule']!='full' else 720)-1
 interval=np.array([1,6,12])[r['interval_group']] if sc['interval']=='mixed' else np.full(500,sc['interval'])
 phase=np.floor(r['phase_u']*interval).astype(int)
 within=(AGES[None,:]>=start[:,None])&(AGES[None,:]<=end[:,None])
 scheduled=(AGES[None,:]-1)%interval[:,None]==phase[:,None]
 var=np.zeros((500,5),bool)
 for i,k in enumerate(df.kind):
  rule=sc['variable_rule']
  ids=([0,1] if k==0 else [2,3,4]) if rule=='original' else ([0,1] if k==0 else [[2,3],[2,4],[3,4]][r['restricted_pair'][i]]) if rule=='restricted2' else r['channel_order'][i,:(2 if rule=='any2' else r['channel_count'][i])]
  var[i,ids]=True
 p=np.array([0,.2,.5])[r['point_group']] if sc['point_probability']=='mixed' else np.full(500,sc['point_probability'])
 point=r['point_u']<p[:,None];block=np.zeros((500,720),bool);bs=np.full(500,-1,int)
 block_present=r['block_present'] if sc['block_length']=='mixed' else np.zeros(500,bool)
 if block_present.any():
  bs=start+np.floor(r['block_u']*(end-start-60+2)).astype(int)
  block=(AGES[None,:]>=bs[:,None])&(AGES[None,:]<bs[:,None]+60)&block_present[:,None]
  bs[~block_present]=-1
 final=within[:,:,None]&scheduled[:,:,None]&var[:,None,:]&~point[:,:,None]&~block[:,:,None]
 return dict(within_age_range=within,scheduled_observation=scheduled,variable_measured=var,random_point_dropout=point,block_dropout=block,final_observed=final,record_start=start,record_end=end,interval=interval,phase=phase,point_probability=p,block_start=bs,wrong_cell=r['wrong_cell'])
def queries(m,L):
 # Full monthly history grid inside the record; zero observed values never causes exclusion.
 t=np.arange(720)[None,:];return (t-L+2>=m['record_start'][:,None])&(t+4<=m['record_end'][:,None])&(t>=L-1)&(t<=716)
def rolling_counts(f,L):
 cs=np.concatenate([np.zeros((500,1,5),int),np.cumsum(f,axis=1)],axis=1);t=np.arange(720);return cs[:,t+1]-cs[:,np.maximum(t-L+1,0)]
def latest(f):return np.maximum.accumulate(np.where(f,np.arange(720)[None,:,None],-1),axis=1)
def donor_stats(m,df,L):
 f=m['final_observed'];last=latest(f);t=np.arange(720)[None,:,None]
 usable=(last>=np.maximum(t-L+1,0))&(last>=0);age=np.where(usable,t-last,np.nan)
 count=np.zeros((500,720,5),np.int16);stale=np.full((500,720,5),np.nan)
 # Pools keyed by cell and excluded slot. Wrong-cell queries exclude same B slot,
 # giving exactly nine potential donors (4A+5B), without using target similarity.
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  for i in np.flatnonzero(df.kind.to_numpy()==1):
   c=i//10;ids=np.arange(c*10,c*10+10);ids=ids[ids!=i]
   count[i]=usable[ids].sum(axis=0);stale[i]=np.nanmedian(age[ids],axis=0)
 return count,stale

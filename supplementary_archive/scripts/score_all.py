import numpy as np, pandas as pd, json, sys
from pathlib import Path
U=Path(sys.argv[1]); R=Path(sys.argv[2]); P=Path(sys.argv[3]); out=Path(sys.argv[4]); only=sys.argv[5:] 
D=U/'paper2_independent_evaluation_20261015_2335'
man=pd.read_csv(D/'checkpoint_manifest.csv',encoding='utf-8-sig'); chunks=json.load(open(D/'chunks.json',encoding='utf-8-sig'))
T=['Csurf','Crebar','Damage']; cache={}
def truth(sc):
    if sc not in cache:
        L={k:[] for k in ['truth_noisy','truth_latent','visible_support','scheduled_support','object_id','query_id']}
        for ch in chunks:
            c=R/sc/f"chunk_{ch['chunk_id']:03d}"
            for k in L: L[k].append(np.load(c/f'{k}.npy'))
        cache[sc]={k:np.concatenate(v) for k,v in L.items()}
    return cache[sc]
rows=[]
for f in sorted(P.glob('*.npy')):
    run_,refv=f.stem.split('__')
    if only and run_ not in only: continue
    e=man[man.run==run_].iloc[0]; t=truth(e.scenario); p=np.load(f)
    oid=np.repeat(t['object_id'][:,None],3,1)
    latD=t['truth_latent'][:,:,2]
    regime=np.where(latD>=.99,'saturated',np.where(latD>1e-12,'active','pre_initiation'))
    for j,tg in enumerate(T):
        for ytype,Y in [('noisy',t['truth_noisy'][:,:,j]),('clean',t['truth_latent'][:,:,j])]:
            e2=(p[:,:,j]-Y)**2
            for sup,M in [('visible',t['visible_support'][:,:,j]),('scheduled',t['scheduled_support'][:,:,j]),('full_grid',np.ones_like(e2,bool))]:
                for reg in (['all','pre_initiation','active','saturated'] if tg=='Damage' else ['all']):
                    MM=M if reg=='all' else (M&(regime==reg))
                    if not MM.any(): continue
                    df=pd.DataFrame(dict(o=oid[MM],e=e2[MM])).groupby('o').e.agg(['sum','size']).reset_index()
                    df.columns=['object_id','SSE','n']; df['run']=run_; df['ref_input']=refv; df['model']=e.model; df['scenario']=e.scenario; df['noise_pct']=e.noise_pct; df['training_seed']=e.training_seed
                    df['target']=tg; df['truth']=ytype; df['support']=sup; df['damage_regime']=reg; rows.append(df)
    print(run_,refv,flush=True)
S=pd.concat(rows); S.to_csv(out/'rescored_object_SSE.csv.gz',index=False)
# replay check against archived object_error_summaries (noisy truth, horizon=all)
A=pd.read_csv(D/'object_error_summaries.csv',encoding='utf-8-sig'); A=A[A.horizon.astype(str)=='all'][['run','object_id','target','support','n','SSE']]
s=S[(S.truth=='noisy')&(S.damage_regime=='all')&(S.ref_input=='noisy')].merge(A,on=['run','object_id','target','support'],suffixes=('','_arch'))
s['rel']=abs(s.SSE-s.SSE_arch)/s.SSE_arch.clip(lower=1e-30)
chk=s.groupby(['run']).agg(rows=('rel','size'),n_equal=('n',lambda x:True),max_rel_SSE=('rel','max')).reset_index()
chk['n_match']=s.groupby('run').apply(lambda g:(g.n==g.n_arch).all()).values
chk.to_csv(out/'replay_check_vs_archive.csv',index=False); print(chk.to_string(index=False))

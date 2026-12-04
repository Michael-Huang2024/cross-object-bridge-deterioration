import sys,time,json,numpy as np,pandas as pd; sys.path.insert(0,'/home/claude/p2'); from infer_cpu import *
U='/mnt/user-data/uploads/P2_0927_1113'; R=Path('/home/claude/p2/rebuild'); P=Path('/home/claude/p2/pred'); P.mkdir(exist_ok=True)
man=pd.read_csv(f'{U}/paper2_independent_evaluation_20261015_2335/checkpoint_manifest.csv',encoding='utf-8-sig')
chunks=json.load(open(f'{U}/paper2_independent_evaluation_20261015_2335/chunks.json',encoding='utf-8-sig'))
jobs=[(r.run,r.scenario,r.model,'noisy') for r in man.itertuples()]+[(r.run,r.scenario,r.model,'clean') for r in man.itertuples() if r.model=='G5']
for run_,sc,model,refv in jobs:
    out=P/f'{run_}__{refv}.npy'
    if out.exists(): continue
    t=time.time(); stats=json.load(open(f'{U}/outputs/formal_matrix_20261014_0813/statistics/{sc}.json',encoding='utf-8-sig'))
    m=load(f'{U}/outputs/formal_matrix_20261014_0813/runs/{run_}/best.pt'); preds=[]
    for ch in chunks:
        c=R/sc/f"chunk_{ch['chunk_id']:03d}"
        enc=np.load(c/('encoder_G0.npy' if model=='G0' else 'encoder.npy'),mmap_mode='r')
        ref=np.load(c/('reference_G0.npy' if model=='G0' else f'reference_{refv}.npy'))
        preds.append(run(m,enc,np.load(c/'decoder.npy'),np.load(c/'static.npy'),ref,stats,noref=(model=='G5-noRef'),bs=512))
    np.save(out,np.concatenate(preds)); print(run_,refv,f'{time.time()-t:.0f}s',flush=True)
print('ALL DONE',flush=True)

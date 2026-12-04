"""Rebuild independent-evaluation inputs from archived source with the ORIGINAL feature code.
Pass 1: noisy (original) inputs -> SHA-256 must equal archived cache markers.
Pass 2: clean-reference variant: identical donor selection (mask-only), identical times/counts/staleness;
        only reference VALUES at already-visible donor positions replaced by latent values."""
import numpy as np, pandas as pd, json, hashlib, io, sys, types, warnings, ast
from pathlib import Path
D=Path(sys.argv[1]); F=Path(sys.argv[2]); OUT=Path(sys.argv[3]); OUT.mkdir(parents=True,exist_ok=True)
ROOT_ENTROPY=0x8dc7d2f1e90a4b7c8295233520261015; HS=np.array([6,12,24])
def rng(stage,*keys):return np.random.default_rng(np.random.SeedSequence(ROOT_ENTROPY,spawn_key=(int(stage),)+tuple(map(int,keys))))
def npy_sha(x):
    b=io.BytesIO(); np.save(b,x); return hashlib.sha256(b.getvalue()).hexdigest()
def extract(path,name):
    tree=ast.parse(Path(path).read_text(encoding='utf8')); body=next(x for x in tree.body if isinstance(x,ast.ClassDef)).body
    return ast.unparse(next(x for x in body if isinstance(x,ast.FunctionDef) and x.name==name))
scope=dict(np=np,warnings=warnings); exec(extract(F/'legacy_data_snapshot.py','features'),scope); features=scope['features']
q=pd.read_csv(D/'query_manifest.csv',encoding='utf-8-sig'); chunks=json.loads((D/'chunks.json').read_text(encoding='utf-8-sig'))
stats={s:json.loads((F/f'statistics/{s}.json').read_text(encoding='utf-8-sig')) for s in [f'normal{n:02d}_r{r}' for n in [7,10] for r in [1,2,3]]}
log=[]
for block in range(13):
    d=D/f'source/block_{block:02d}'; a={p.stem:np.load(p) for p in d.glob('*.npy')}; mask=a['mask']
    latest=np.maximum.accumulate(np.where(mask,np.arange(720)[None,:,None],-9999),axis=1)
    v=dict(a,partition=np.full(500,'independent'),object_id=np.arange(500)); ctx=types.SimpleNamespace(v=v,mask=mask,latest=latest,active=np.ones(500,bool))
    uniform=np.stack([rng(3,block,i).uniform(-1,1,(720,5)) for i in range(500)]); fixed=a['latent']*(1+.05*uniform); del uniform
    clean_visible=np.where(mask,a['latent'],np.nan)
    for rep in [1,2,3]:
        z=np.stack([rng(4,rep,block,i).normal(size=(720,2)) for i in range(500)])
        for noise in [7,10]:
            sc=f'normal{noise:02d}_r{rep}'; values=fixed.copy(); values[:,:,2:4]=np.maximum(a['latent'][:,:,2:4]*(1+noise/100*z),0); visible=np.where(mask,values,np.nan)
            for ch in [c for c in chunks if c['block_id']==block]:
                cid=ch['chunk_id']; idx=q[q.chunk_id==cid]; ii=idx.local_id.to_numpy(dtype=np.int16); oo=idx.origin.to_numpy(dtype=np.int16)
                marker=json.loads((D/f'cache/{sc}/chunk_{cid:03d}/complete.json').read_text(encoding='utf-8-sig'))['files']
                od=OUT/sc/f'chunk_{cid:03d}'; od.mkdir(parents=True,exist_ok=True)
                for arm in ['G0','G5']:
                    f=features(ctx,ii,oo,arm,HS,visible,stats[sc])
                    for k in ['encoder','decoder','static','reference']:
                        key=f'cache\\{sc}\\chunk_{cid:03d}\\{arm}\\{k}.npy'; ok=npy_sha(f[k])==marker[key]
                        log.append(dict(scenario=sc,chunk=cid,arm=arm,array=k,sha_match=ok))
                    if arm=='G5':
                        fc=features(ctx,ii,oo,'G5',HS,clean_visible,stats[sc])
                        # selection identity checks: counts, source objects/times, staleness/indicator columns identical
                        same=dict(counts=np.array_equal(f['counts'],fc['counts']),source_object=np.array_equal(f['source_object'],fc['source_object']),source_time=np.array_equal(f['source_time'],fc['source_time']),ref_count_stale_flag=np.array_equal(f['reference'][:,5:],fc['reference'][:,5:]),encoder=np.array_equal(f['encoder'],fc['encoder']))
                        log.append(dict(scenario=sc,chunk=cid,arm='G5_clean_identity',array=';'.join(k for k,v_ in same.items() if not v_) or 'all_identical',sha_match=all(same.values())))
                        np.save(od/'encoder.npy',f['encoder']); np.save(od/'decoder.npy',f['decoder']); np.save(od/'static.npy',f['static'])
                        np.save(od/'reference_noisy.npy',f['reference']); np.save(od/'reference_clean.npy',fc['reference'])
                        np.save(od/'source_object.npy',f['source_object']); np.save(od/'source_time.npy',f['source_time']); np.save(od/'counts.npy',f['counts'])
                        np.save(od/'query_id.npy',idx.query_id.to_numpy()); np.save(od/'local_id.npy',ii); np.save(od/'origin.npy',oo)
                        del fc
                    del f
                print(block,sc,cid,flush=True)
    del a,ctx,v,latest,fixed,clean_visible; 
L=pd.DataFrame(log); L.to_csv(OUT/'rebuild_hash_checks.csv',index=False)
print(L.groupby(['arm','array']).sha_match.agg(['sum','count']))

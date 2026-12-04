"""Metadata and input-only QA; never opens prediction files."""
from core import *
import types,warnings
install_guard();verify_protocol();assert valid_marker(O/'selection_frozen.json');assert valid_marker(O/'preparation_complete.json')
sel=pd.read_csv(O/'selection_manifest.csv');q=pd.read_csv(O/'query_manifest.csv');cand=pd.read_csv(O/'candidate_manifest.csv');src=pd.read_csv(O/'source_manifest.csv');checks=[]
assert len(src)==13 and len(cand)==6500 and cand.object_id.nunique()==6500 and cand.group_id.nunique()==650;assert src.source_latent_sha256.nunique()==13
assert (cand.groupby('group_id').size()==10).all();assert sel.object_id.nunique()==len(sel)==270;assert (sel.groupby('stratum').size()==30).all();assert sel.eligible.all();assert q.query_id.nunique()==len(q);assert not q.duplicated(['object_id','origin']).any();assert set(q.object_id)==set(sel.object_id)
for row in sel.itertuples():
 z=q[q.object_id==row.object_id];assert np.array_equal(z.origin,np.arange(max(59,row.start-1),row.end-24))
checks.append(dict(check='fixed_population_selection_query_identifiers',passed=True,details=f'{len(q)} queries; 270 E3 targets; 650 groups in source; {sel.group_id.nunique()} selected groups'))
# Seed streams are disjoint by construction, and repeat/strength sharing is checked explicitly.
names=[];fingerprints=[]
for block in range(13):
 for stage in [1,2,3]:names.append([stage,block]);fingerprints.append(hashlib.sha256(seed(stage,block).generate_state(8).tobytes()).hexdigest())
 for rep in [1,2,3]:names.append([4,rep,block,0]);fingerprints.append(hashlib.sha256(seed(4,rep,block,0).generate_state(8).tobytes()).hexdigest())
assert len(set(fingerprints))==len(fingerprints);atomic_csv(O/'rng_stream_audit.csv',[dict(spawn_key='/'.join(map(str,k)),generated_state_sha256=h) for k,h in zip(names,fingerprints)])
checks.append(dict(check='new_entropy_disjoint_namespaces',passed=True,details='new 128-bit entropy; independent source blocks; Gaussian strength shares same repeat stream; no benchmark arrays'))
first=q.iloc[0];block=int(first.block_id);local=int(first.local_id);origin=int(first.origin);d=O/f'source/block_{block:02d}';a={p.stem:np.load(p,mmap_mode='r') for p in d.glob('*.npy')};mask=a['mask'];latest=np.maximum.accumulate(np.where(mask,np.arange(720)[None,:,None],-9999),axis=1);ctx=types.SimpleNamespace(v=dict(a,partition=np.full(500,'independent'),object_id=np.arange(500)),mask=mask,latest=latest,active=np.ones(500,bool));scope=dict(np=np,warnings=warnings);exec(extract(F/'legacy_data_snapshot.py','features',True),scope)
u=np.stack([rng(3,block,i).uniform(-1,1,(720,5)) for i in range(500)]);z=np.stack([rng(4,1,block,i).normal(size=(720,2)) for i in range(500)]);values=a['latent']*(1+.05*u);values[:,:,2:4]=np.maximum(a['latent'][:,:,2:4]*(1+.07*z),0);visible=np.where(mask,values,np.nan);stats=js(F/'statistics/normal07_r1.json')
f=scope['features'](ctx,np.array([local]),np.array([origin]),'G5',HS,visible,stats)
changed=visible.copy();changed[~mask]=987654.;changed[:,origin+1:]=543210.;ff=scope['features'](ctx,np.array([local]),np.array([origin]),'G5',HS,changed,stats)
for key in ['encoder','decoder','static','reference']:
 assert np.array_equal(f[key],ff[key]);cached=np.load(O/f'cache/normal07_r1/chunk_{int(first.chunk_id):03d}/G5/{key}.npy',mmap_mode='r');assert np.array_equal(f[key],cached[:1])
checks.append(dict(check='hidden_future_perturbation_invariance',passed=True,details='single frozen query; hidden values and all values after origin changed; encoder/decoder/static/reference unchanged; exact match to saved cache'))
coverage=sel.groupby(['age_type','interval','stratum']).agg(objects=('object_id','size'),groups=('group_id','nunique')).reset_index();coverage=coverage.merge(cand.groupby(['age_type','interval']).agg(source_objects=('object_id','size'),eligible_objects=('eligible','sum')).reset_index(),on=['age_type','interval']);atomic_csv(O/'stratum_coverage.csv',coverage)
desc=pd.read_csv(O/'input_descriptors.csv');assert desc.object_id.nunique()==270;atomic_csv(O/'descriptor_summary.csv',desc.groupby(['age_type','interval']).agg(objects=('object_id','size'),groups=('group_id','nunique'),queries=('queries','sum'),own_visible_scalar_density=('own_visible_scalar_density','mean'),own_target_scalar_density=('own_target_scalar_density','mean'),own_visit_density=('own_visit_density','mean'),donor_channel_coverage=('donor_channel_coverage','mean'),donor_target_coverage=('donor_target_coverage','mean'),mean_donor_count=('mean_donor_count','mean')).reset_index())
age=q.assign(origin_age_band=np.where(q.origin_age_month<=240,'1-240',np.where(q.origin_age_month<=480,'241-480','481-720'))).groupby(['age_type','origin_age_band','interval']).agg(queries=('query_id','size'),objects=('object_id','nunique'),groups=('group_id','nunique')).reset_index();atomic_csv(O/'record_type_vs_origin_age.csv',age)
atomic_csv(O/'input_QA.csv',checks);log('INPUT QA passed; no predictions or effects read')

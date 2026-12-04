"""Independent numeric reconciliation, provenance checks and lightweight ZIP."""
from core import *
import zipfile
install_guard();verify_protocol();assert valid_marker(O/'analysis_complete.json');assert valid_marker(O/'predictions_frozen.json')
checks=[]
d=pd.read_csv(O/'object_error_summaries.csv',dtype={'horizon':str});m=pd.read_csv(O/'all_run_metrics.csv',dtype={'horizon':str,'level':str});pairs=pd.read_csv(O/'paired_gains.csv',dtype={'horizon':str,'level':str});summary=pd.read_csv(O/'summary_metrics.csv',dtype={'horizon':str,'level':str});sel=pd.read_csv(O/'selection_manifest.csv');q=pd.read_csv(O/'query_manifest.csv');manifest=pd.read_csv(O/'checkpoint_manifest.csv');chunks=js(O/'chunks.json')
assert len(manifest)==54 and manifest.run.nunique()==54
expected_matrix={(noise,rep,ts,model) for noise in [7,10] for rep in [1,2,3] for ts in [610131,610132,610133] for model in ['G0','G5-noRef','G5']}
assert set(manifest[['noise_pct','repeat','training_seed','model']].itertuples(index=False,name=None))==expected_matrix
assert len(pd.read_csv(O/'run_completion.csv'))==54
assert d.run.nunique()==54 and not d.duplicated(['run','object_id','target','horizon','support']).any()
assert (d.groupby(['run','target','horizon','support']).size()==len(sel)).all();assert len(sel)==270
assert d.groupby(['object_id','target','horizon','support']).n.nunique().max()==1
checks.append(dict(check='complete_matrix_unique_keys_same_support',passed=True,details=f'{len(d)} object summary rows; all 54 runs have same per-object support'))
# Independent aggregation route, using grouped pandas sufficient statistics.
keys=['run','support','target','horizon'];z=d[d.n>0].copy();z['mse']=z.SSE/z.n;z['mae']=z.SAE/z.n
eq=z.groupby(keys).agg(eq_mse=('mse','mean'),eq_mae=('mae','mean'),total_SSE=('SSE','sum'),total_SAE=('SAE','sum'),total_n=('n','sum')).reset_index();x=m[(m.dimension=='overall')&(m.weighting=='object_equal')].merge(eq,on=keys,validate='one_to_one');assert np.allclose(x.RMSE,np.sqrt(x.eq_mse),rtol=1e-11,atol=1e-12);assert np.allclose(x.MAE,x.eq_mae,rtol=1e-11,atol=1e-12)
x=m[(m.dimension=='overall')&(m.weighting=='pooled')].merge(eq,on=keys,validate='one_to_one');assert np.allclose(x.RMSE,np.sqrt(x.total_SSE/x.total_n),rtol=1e-11,atol=1e-12);assert np.allclose(x.MAE,x.total_SAE/x.total_n,rtol=1e-11,atol=1e-12)
checks.append(dict(check='all_overall_metrics_reaggregate_from_object_summaries',passed=True,details='object-equal sqrt(mean MSE), pooled SSE/n, both MAE; all runs/targets/horizons/supports'))
# Raw prediction replay: predetermined first selected object, every checkpoint, every support/horizon/target.
lookup=d.set_index(['run','object_id','target','horizon','support'],verify_integrity=True)
oid=int(sel.object_id.min());chunk=int(q[q.object_id==oid].chunk_id.iloc[0]);idx=q[q.chunk_id==chunk];take=idx.object_id.to_numpy()==oid;tt=idx.origin.to_numpy()[take,None]+HS
for r in manifest.to_dict('records'):
 cache=O/f'cache/{r["scenario"]}/chunk_{chunk:03d}';y=np.load(cache/'truth.npy',mmap_mode='r')[take];p=np.load(O/f'predictions/{r["run"]}/chunk_{chunk:03d}.npy',mmap_mode='r')[take];e=p-y
 for support,mask in [('visible',np.load(cache/'visible_support.npy',mmap_mode='r')[take]),('scheduled',np.load(cache/'scheduled_support.npy',mmap_mode='r')[take]),('full_grid',np.ones_like(y,dtype=bool))]:
  for hi,h in [(-1,'all'),(0,'6'),(1,'12'),(2,'24')]:
   for j,target in enumerate(TARGETS):
    mm=mask[:,:,j] if hi<0 else mask[:,hi,j];ee=e[:,:,j] if hi<0 else e[:,hi,j];times=tt if hi<0 else tt[:,hi];row=lookup.loc[(r['run'],oid,target,h,support)]
    assert row.n==mm.sum();assert np.isclose(row.SSE,np.dot(ee[mm].ravel(),ee[mm].ravel()),rtol=1e-11,atol=1e-12);assert np.isclose(row.SAE,np.abs(ee[mm]).sum(),rtol=1e-11,atol=1e-12);assert row.unique_target_labels==len(np.unique(times[mm]))
checks.append(dict(check='54_run_raw_prediction_replay_first_object',passed=True,details='all targets, h and scoring supports; n/SSE/SAE/unique labels'))
expected=np.where(pairs.RMSE_control>0,100*(pairs.RMSE_control-pairs.RMSE_method)/pairs.RMSE_control,np.nan);assert np.allclose(pairs.gain_pct,expected,equal_nan=True,rtol=1e-10,atol=1e-10)
kk=['noise_pct','support','target','horizon','dimension','level','weighting','contrast'];agg=pairs.groupby(kk).gain_pct.agg(['mean','std','count']).reset_index();agg.loc[agg['count']<9,['mean','std']]=np.nan;zz=summary.merge(agg,on=kk,validate='one_to_one');assert np.allclose(zz.gain_mean_pct,zz['mean'],equal_nan=True);assert np.allclose(zz.gain_sd_pct,zz['std'],equal_nan=True);assert (zz.defined_pairs==zz['count']).all();checks.append(dict(check='paired_gain_and_nine_pair_mean_sample_SD',passed=True,details='zero denominators NA; nine-pair means undefined if any pair undefined; ddof1 SD'))
# Independent first bootstrap draw for all six primary endpoints.
wg=np.load(O/'bootstrap_group_weights.npy');gi=pd.read_csv(O/'bootstrap_group_index.csv');weights=dict(zip(gi.group_id,wg[0]));draw=pd.read_csv(O/'bootstrap_draw_statistics.csv',dtype={'horizon':str,'level':str});primary_objects=d[(d.support=='visible')&(d.horizon=='all')]
for noise in [7,10]:
 for target in TARGETS:
  gains=[]
  for rep in [1,2,3]:
   for ts in [610131,610132,610133]:
    rm=[]
    for model in ['G5','G5-noRef']:
     v=primary_objects[(primary_objects.noise_pct==noise)&(primary_objects.repeat==rep)&(primary_objects.training_seed==ts)&(primary_objects.model==model)&(primary_objects.target==target)&(primary_objects.n>0)];w=v.group_id.map(weights).to_numpy();rm.append(np.sqrt(np.sum(w*v.SSE/v.n)/w.sum()))
    gains.append(100*(rm[1]-rm[0])/rm[1] if rm[1]>0 else np.nan)
  row=draw[(draw.noise_pct==noise)&(draw.target==target)&(draw.horizon=='all')&(draw.dimension=='overall')&(draw.weighting=='object_equal')&(draw.replicate==0)].iloc[0];assert np.isclose(row.gain_pct,np.mean(gains),rtol=1e-10,atol=1e-10)
checks.append(dict(check='shared_group_bootstrap_independent_recalculation',passed=True,details='first frozen draw for all six primary endpoints; same group weights across runs'))
for filename in ['figure_1_source.csv','figure_2b_source.csv','figure_3_source.csv']:
 f=pd.read_csv(O/'figures'/filename,dtype={'horizon':str,'level':str});v=f.merge(summary,on=kk,suffixes=('_figure','_summary'),validate='one_to_one');assert len(v)==len(f);assert np.allclose(v.gain_mean_pct_figure,v.gain_mean_pct_summary,rtol=1e-12,atol=1e-12,equal_nan=True)
checks.append(dict(check='all_effect_figures_equal_source_summary_CSV',passed=True,details='figure source rows exact join; no recalculation or inference by plotting'))
before=pd.read_csv(O/'key_input_hashes_before.csv');before['sha256_after']=before.path.map(sha);before['unchanged']=before.sha256_before==before.sha256_after;assert before.unchanged.all();atomic_csv(O/'key_input_hashes_after.csv',before)
reads=[json.loads(line) for line in (O/'original_read_access.jsonl').read_text().splitlines()];assert not any(Path(r['path']).suffix.lower() in ['.npy','.npz'] for r in reads)
checks.append(dict(check='original_inputs_unchanged_and_no_old_arrays_opened',passed=True,details=f'{len(before)} original source/checkpoint/scaler/metadata hashes unchanged'))
protocol=js(O/'protocol_frozen.json');selection=js(O/'selection_frozen.json');predseal=js(O/'predictions_frozen.json');analysis=js(O/'analysis_code_frozen.json');firstsource=min(js(O/f'source/block_{b:02d}/complete.json')['time'] for b in range(13));assert protocol['time']<firstsource<selection['time']<predseal['time']<=analysis['time']
firstpred=min(js(O/'predictions'/r['run']/f'chunk_{chunks[0]["chunk_id"]:03d}.complete.json')['time'] for r in manifest.to_dict('records'));assert selection['time']<firstpred
assert sha(O/'analyze_independent.py')==analysis['code']
checks.append(dict(check='prospective_freeze_and_prediction_before_effects_chronology',passed=True,details='protocol < source < selection < first prediction < prediction seal <= analysis seal'))
atomic_csv(O/'final_QA_checks.csv',checks)
tim=pd.DataFrame([json.loads(x) for x in (O/'timings.jsonl').read_text().splitlines()]);assert len(tim[tim.phase=='E_model_load'])==54;assert len(tim[tim.phase=='G_chunk'])==54*len(chunks);assert int(tim[tim.phase=='G_chunk'].queries.sum())==54*len(q)
qa=dict(status='complete',completed_at_utc=now(),task_started_utc=datetime.datetime.fromtimestamp(START,datetime.timezone.utc).isoformat(),elapsed_seconds=time.time()-START,within_eight_hours=time.time()<DEADLINE,source_objects=6500,source_groups=650,selected_objects=len(sel),selected_groups=int(sel.group_id.nunique()),strata=9,quota_each=30,queries_per_checkpoint=len(q),checkpoints_completed=54,checkpoints_required=54,model_loads=54,query_chunk_predictions=54*len(chunks),total_query_executions=54*len(q),all_checks_passed=True,checks=len(checks),original_files_unchanged=True,original_test_arrays_opened=False,benchmark_arrays_used=False,training=False,scheme2=False,bootstrap_replicates=1000,oom=bool((tim.get('batch_size',pd.Series(dtype=float))==64).any()),predictions_path=str(O/'predictions'),cache_path=str(O/'cache'),source_path=str(O/'source'))
atomic_json(O/'final_QA.json',qa)
state('complete',54,54,eta_seconds=0,all_checks_passed=True)
atomic_json(O/'status_wallclock_eta.json',js(O/'status.json'))
# Paths and hashes for large files remain in project; no weights enter the archive.
hashrows=[]
for p in sorted(O.rglob('*')):
 if p.is_file() and p.name not in ['file_hash_manifest.csv','review_zip_manifest.csv'] and p.suffix not in ['.zip','.tmp']:
  hashrows.append(dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p),large_artifact=p.relative_to(O).parts[0] in ['source','cache','predictions']))
atomic_csv(O/'file_hash_manifest.csv',hashrows)
included=[]
for p in sorted(O.rglob('*')):
 if not p.is_file() or p.suffix in ['.zip','.tmp']:continue
 rel=p.relative_to(O)
 if rel.parts[0] in ['source','cache','predictions','__pycache__','qa_synthetic']:continue
 if p.name in ['review_zip_manifest.csv']:continue
 included.append(p)
atomic_csv(O/'review_zip_manifest.csv',[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)) for p in included]);included.append(O/'review_zip_manifest.csv')
zipout=O/'Paper2_Independent_Evaluation_20261015_2335_Review.zip';assert not zipout.exists(),'Do not overwrite a previous review ZIP'
with zipfile.ZipFile(zipout,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
 for p in included:zf.write(p,arcname=str(p.relative_to(O)))
with zipfile.ZipFile(zipout) as zf:
 assert zf.testzip() is None
 for r in pd.read_csv(O/'review_zip_manifest.csv').to_dict('records'):assert hashlib.sha256(zf.read(r['path'].replace('\\','/'))).hexdigest()==r['sha256']
(zipout.with_suffix('.zip.sha256')).write_text(sha(zipout)+'  '+zipout.name+'\n',encoding='utf8');print(f'COMPLETE {qa["elapsed_seconds"]/3600:.3f}h; review ZIP {zipout} {zipout.stat().st_size} bytes',flush=True)

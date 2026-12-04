from common import *
from interfaces import fit_statistics
import shutil,sys,importlib.metadata,warnings
from datetime import datetime
OUT=output_arg();OUT.mkdir(parents=True,exist_ok=True)
assert not (OUT/'build_config.json').exists(),'New output version required'
design=read(DESIGN/'recommended_design_config.json');assert sha(DESIGN/'recommended_design_config.json')==(DESIGN/'recommended_design_config.sha256').read_text().strip()
assert design['selected_history_months']==60 and design['horizons_model_months']==[1,2,3]
protected={}
for r in pd.read_csv(DESIGN/'protected_source_final_checks.csv').to_dict('records'):protected[r['path']]=r['after']
for r in pd.read_csv(DESIGN/'output_manifest_sha256.csv').to_dict('records'):protected[r['path']]=r['sha256']
protected[str(DESIGN/'output_manifest_sha256.csv')]=sha(DESIGN/'output_manifest_sha256.csv')
manifest=[dict(path=p,expected_sha256=h,sha256_before=sha(p)) for p,h in protected.items()]
csvwrite(OUT/'protected_source_manifest.csv',manifest);assert all(r['expected_sha256']==r['sha256_before'] for r in manifest),'Source/4A hash gate failed'
cfg=dict(version='D00-stage4b-v1',created_at=datetime.now().astimezone().isoformat(),design_path=str(DESIGN),design_sha256=sha(DESIGN/'recommended_design_config.json'),source_root=str(SOURCE),source_config_sha256=sha(SOURCE/'extension_config.json'),scenario='D00',seeds=SEEDS,formal_seeds=SEEDS[1:],history=60,horizons=[1,2,3],targets=CHANNELS[2:],channels=CHANNELS,static_features=STATIC,age_scale=720,mask_rule='copy frozen D00, never sample',
 normalizers='population SD ddof0; input unique train-visible rows; static unique train objects; targets unique reachable visible train B labels',fallbacks={'no_visible_input':'mean0 scale1; flagged unsupported; never read held-out/hidden values','zero_variance':'scale1, record actual mean and zero SD','no_target_training_support':'blocking error','no_history':'normalized0; never1; recency60 sentinel','no_donor':'value0 count0 recency/60=1 missing1'},
 loss=dict(name='equal_target_horizon_masked_RMSE',formula='sum_{h,j} sqrt(SSE_hj / N_hj)/9',target_weights=[1/3]*3,horizon_weights=[1/3]*3,batch_zero_component='contributes0 with fixed1/9 weight, never renormalize by active count',empty_batch='loss0, zero gradients, skip_update=True; caller must skip optimizer step',zero_residual_gradient='choose zero subgradient at RMSE=0 using exact-value custom sqrt backward; no epsilon added to value',epoch='sum SSE/count across all validation batches; require support all9, otherwise no valid checkpoint metric',minibatch_limit='local masked-RMSE stochastic surrogate, not exact global-epoch RMSE gradient; unequal component presence can add sampling variability; do not claim unbiased RMSE estimator; denominators independently normalize each component'),
 roles={'visible':'noisy masked toNaN, no full source/no latent fields','labels':'train/validation visible B labels only','evaluation':'privileged fixed test noisy targets, independent explicit reader'},supervised_objects='original B only; all500 remain database/donor objects; this is continuity choice, not supervisor requirement',basket='other9 objects, any visible channel; expanded protocol, not old fourA AB reference; wrong excludes corresponding B slot in mapped cell',array_dtype='float64 values/statistics; boolean masks; integer identities/times',checks={'array_tolerance':'exact equal_nan + finite bytes','CSV_summary_tolerance':2e-14,'hand_loss_tolerance':1e-12},implementation_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},environment={'python':sys.version,**{k:importlib.metadata.version(k) for k in ['numpy','pandas','torch']}})
write(OUT/'build_config.json',cfg);(OUT/'build_config.sha256').write_text(sha(OUT/'build_config.json')+'\n')
schema=dict(encoder_shape=['batch',60,22],encoder_features=[*[f'value_{c}' for c in CHANNELS],*[f'observed_{c}' for c in CHANNELS],*[f'recency_over60_{c}' for c in CHANNELS],*[f'never_in_window_{c}' for c in CHANNELS],'age_months_over720','known_schedule'],decoder_shape=['batch',3,2],decoder_features=['age_months_over720','known_schedule'],static_shape=['batch',3],static_features=STATIC,basket_shape=['batch',20],basket_features=[*[f'median_{c}' for c in CHANNELS],*[f'count_over9_{c}' for c in CHANNELS],*[f'median_recency_over60_{c}' for c in CHANNELS],*[f'missing_{c}' for c in CHANNELS]],target_shape=['batch',3,3],target_axis=CHANNELS[2:],horizon_axis=[1,2,3],input_output_dtype='float64 NumPy; later adapter may explicitly cast float32',identities_not_predictors=['dataset_seed','original_object_id','cell','kind','window_id'],forbidden_features=['exposure','transport','object_multipliers','latent','future_realized_mask','label_observed_mask','future_donor_values','complete_noisy'])
write(OUT/'feature_schema.json',schema)
checks=[];counts=[];sources=[];labelrows=[];donrows=[]
def ck(seed,check,ok,detail=''):checks.append(dict(seed=seed,check=check,passed=bool(ok),detail=detail))
def save_queries(p,seed,part,i,o):
 q=dict(package_role=np.array('D00_QUERY_ONLY'),partition=np.array(part),dataset_seed=np.array(seed),object_id=i.astype(np.int64),forecast_origin=o.astype(np.int64),origin_age_months=o+1,window_id=(i*720+o).astype(np.int64),horizons=np.array([1,2,3]),target_channels=np.array(CHANNELS[2:]))
 np.savez_compressed(p,**q);return q
for seed in SEEDS:
 folder=OUT/f'seed_{seed}';folder.mkdir(exist_ok=False);visdir=folder/'visible';visdir.mkdir();qdir=folder/'queries';qdir.mkdir();sdir=folder/'supervision';sdir.mkdir();ddir=folder/'donor_provenance';ddir.mkdir()
 masks=load(DESIGN/f'masks/seed_{seed}/D00.npz');plans=pd.read_csv(DESIGN/f'masks/seed_{seed}/D00_object_plans.csv',float_precision='round_trip');m=masks['final_observed'];src=SOURCE/f'seed_{seed}/monthly_source.npz'
 expected=next(r['array_sha256'] for r in read(SOURCE/'extension_status.json')['seeds'] if r['seed']==seed);assert sha(src)==expected
 with np.load(src,allow_pickle=False) as z:
  # Authorized builder reads noisy only for masking and isolated test target export.
  noisy=z['noisy'];ck(seed,'source_ID_cell_kind_match_design',all(np.array_equal(z[k],masks[k]) for k in ['original_object_id','cell','kind','age_months']))
 visible=np.where(m,noisy,np.nan)
 ck(seed,'visible_exact_on_mask_and_NaN_elsewhere',exact(visible[m],noisy[m]) and np.isnan(visible[~m]).all())
 a=dict(package_role=np.array('D00_VISIBLE_ONLY'),dataset_seed=np.array(seed),values=visible,observed_mask=m.copy(),configuration=plans[STATIC].to_numpy(dtype=np.float64),original_object_id=masks['original_object_id'],cell=masks['cell'],kind=masks['kind'],partition=masks['partition'],age_months=masks['age_months'],simulation_step_index=np.arange(720),original_time_index=np.r_[np.arange(32,dtype=float),np.full(688,np.nan)],scheduled_observation=masks['scheduled_observation'],wrong_cell=masks['wrong_cell'])
 np.savez_compressed(visdir/'common_visible.npz',**a)
 shutil.copy2(DESIGN/f'masks/seed_{seed}/D00.npz',visdir/'frozen_masks.npz');shutil.copy2(DESIGN/f'masks/seed_{seed}/D00_object_plans.csv',visdir/'object_plans.csv');shutil.copy2(DESIGN/f'wrong_cell_mapping_{seed}.csv',visdir/'wrong_cell_mapping.csv')
 ck(seed,'frozen_masks_plans_exact_copy',sha(visdir/'frozen_masks.npz')==sha(DESIGN/f'masks/seed_{seed}/D00.npz') and sha(visdir/'object_plans.csv')==sha(DESIGN/f'masks/seed_{seed}/D00_object_plans.csv'))
 plans[['dataset_seed','original_object_id','cell','kind','partition',*STATIC]].to_csv(visdir/'object_configuration_link.csv',index=False,float_format='%.17g')
 frame=pd.DataFrame(dict(dataset_seed=seed,scenario_id='D00',original_object_id=np.repeat(np.arange(500),720),cell=np.repeat(a['cell'],720),kind=np.repeat(a['kind'],720),partition=np.repeat(a['partition'],720),simulation_step_index=np.tile(np.arange(720),500),original_time_index=np.tile(a['original_time_index'],500),age_months=np.tile(np.arange(1,721),500)))
 for j,c in enumerate(CHANNELS):frame[c]=visible[:,:,j].ravel();frame[c+'_observed']=m[:,:,j].ravel();frame[c+'_variable_measured']=np.repeat(masks['variable_measured'][:,j],720)
 for k in ['within_age_range','scheduled_observation','random_point_dropout','block_dropout']:frame[k]=masks[k].ravel()
 frame.to_csv(visdir/'visible_monthly.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
 del frame
 qs={}
 for part in PARTS:
  sel=masks['query_eligible']&(a['partition'][:,None]==part);i,o=np.where(sel);q=save_queries(qdir/(part+'.npz'),seed,part,i,o);qs[part]=q
  expectedq=(np.arange(720)[None,:]-58>=masks['record_start'][:,None])&(np.arange(720)[None,:]+4<=masks['record_end'][:,None])&(a['kind'][:,None]==1)&(a['partition'][:,None]==part)
  ck(seed,'query_exact_'+part,np.array_equal(sel,expectedq) and len(np.unique(q['window_id']))==len(i))
  y=np.stack([visible[i,o+h,2:] for h in [1,2,3]],axis=1);mask=np.stack([m[i,o+h,2:] for h in [1,2,3]],axis=1);active=mask.any(axis=(1,2))
  if part!='test':
   np.savez_compressed(sdir/(part+'.npz'),package_role=np.array('D00_VISIBLE_LABELS'),partition=np.array(part),dataset_seed=np.array(seed),object_id=i,forecast_origin=o,window_id=q['window_id'],horizons=np.array([1,2,3]),target_channels=np.array(CHANNELS[2:]),target_values=np.where(mask,y,0.),target_observed_mask=mask,supervised_indices=np.flatnonzero(active))
   pd.DataFrame(dict(dataset_seed=seed,partition=part,object_id=i[~active],window_id=q['window_id'][~active],forecast_origin=o[~active],reason='none of9 future target/horizon labels actually observed')).to_csv(sdir/(part+'_excluded_zero_label.csv'),index=False)
  else:
   ev=OUT/'isolated_evaluation'/f'seed_{seed}';ev.mkdir(parents=True,exist_ok=False)
   np.savez_compressed(ev/'test_truth.npz',package_role=np.array('D00_PRIVILEGED_TEST_EVALUATION'),partition=np.array('test'),dataset_seed=np.array(seed),object_id=i,forecast_origin=o,window_id=q['window_id'],horizons=np.array([1,2,3]),target_channels=np.array(CHANNELS[2:]),y_true=np.stack([noisy[i,o+h,2:] for h in [1,2,3]],axis=1))
  counts.append(dict(seed=seed,role='development' if seed==101 else 'formal',partition=part,objects=int((a['partition']==part).sum()),A_objects=int(((a['partition']==part)&(a['kind']==0)).sum()),B_objects=int(((a['partition']==part)&(a['kind']==1)).sum()),cells=len(np.unique(a['cell'][a['partition']==part])),monthly_records=int((a['partition']==part).sum()*720),visible_scalars=int(m[a['partition']==part].sum()),query_windows=len(i),windows_with_any_visible_label=int(active.sum()),windows_without_visible_label=int((~active).sum()),B_objects_with_any_label=len(np.unique(i[active])),test_queries_retained=len(i) if part=='test' else '',label_slots=int(mask.sum())))
  for hi,h in enumerate([1,2,3]):
   for j,c in enumerate(CHANNELS[2:]):labelrows.append(dict(seed=seed,partition=part,target=c,horizon=h,candidate_windows=len(i),available_label_slots=int(mask[:,hi,j].sum()),windows_any_valid_label=int(active.sum()),windows_no_valid_label=int((~active).sum())))
 statistics=fit_statistics(a,qs['train']);write(folder/'training_statistics.json',statistics);csvwrite(folder/'training_statistics_provenance.csv',statistics['records'])
 # Per-query donor identities/timestamps only, not copied hidden/full measurements.
 latest=np.maximum.accumulate(np.where(m,np.arange(720)[None,:,None],-1),axis=1).astype(np.int16)
 for part,q in qs.items():
  i=q['object_id'];o=q['forecast_origin'];stats_by_method={}
  for method in ['matched_basket','wrong_basket']:
   cell=a['cell'][i] if method=='matched_basket' else a['wrong_cell'][a['cell'][i]]
   pool=cell[:,None]*10+np.arange(10)[None,:];keep=np.arange(10)[None,:]!=i[:,None]%10;ids=pool[keep].reshape(-1,9).astype(np.int16)
   t=latest[ids,o[:,None]];valid=(t>=o[:,None,None]-59)&(t>=0);t=np.where(valid,t,-1).astype(np.int16);count=valid.sum(axis=1).astype(np.int8)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore',RuntimeWarning);stale=np.nanmedian(np.where(valid,o[:,None,None]-t,np.nan),axis=1)
   np.savez_compressed(ddir/(part+'_'+method+'.npz'),package_role=np.array('D00_DONOR_METADATA'),window_id=q['window_id'],object_id=i,forecast_origin=o,source_object_ids=ids,source_step_indices=t,source_age_months=np.where(valid,t+1,-1).astype(np.int16),valid=valid,count=count,median_staleness_months=stale)
   ck(seed,'donor_identity_cutoff_'+part+'_'+method,np.all(ids!=i[:,None]) and np.all(a['partition'][ids]==part) and np.all(t[valid]<=np.broadcast_to(o[:,None,None],t.shape)[valid]) and np.all(m[ids[:,:,None],np.maximum(t,0),np.arange(5)[None,None,:]][valid]))
   stats_by_method[method]=(count,stale)
  ac,aa=stats_by_method['matched_basket'];bc,ba=stats_by_method['wrong_basket']
  for j,c in enumerate(CHANNELS):
   both=np.isfinite(aa[:,j])&np.isfinite(ba[:,j]);donrows.append(dict(seed=seed,partition=part,variable=c,windows=len(i),matched_zero_fraction=float((ac[:,j]==0).mean()),wrong_zero_fraction=float((bc[:,j]==0).mean()),matched_count_mean=float(ac[:,j].mean()),wrong_count_mean=float(bc[:,j].mean()),count_exact_match_fraction=float((ac[:,j]==bc[:,j]).mean()),count_absolute_gap_mean=float(abs(ac[:,j]-bc[:,j]).mean()),matched_staleness_median=float(np.nanmedian(aa[:,j])),wrong_staleness_median=float(np.nanmedian(ba[:,j])),paired_staleness_absolute_gap_mean=float(np.mean(abs(aa[both,j]-ba[both,j]))),matched_all_channels_empty_fraction=float((ac==0).all(axis=1).mean()),wrong_all_channels_empty_fraction=float((bc==0).all(axis=1).mean())))
 sources.append(dict(seed=seed,role='development' if seed==101 else 'formal',source_path=str(src),source_sha256=expected,design_mask_path=str(DESIGN/f'masks/seed_{seed}/D00.npz'),design_mask_sha256=sha(DESIGN/f'masks/seed_{seed}/D00.npz'),visible_package=str(visdir/'common_visible.npz'),limits='formal source rebuilt subset-verified; hidden prefix noisy reconstructed; all new protocol measurements synthetic'))
 del noisy,visible,a,latest
 print('Built D00 seed',seed,flush=True)
csvwrite(OUT/'build_checks.csv',checks);csvwrite(OUT/'dataset_counts.csv',counts);csvwrite(OUT/'label_counts.csv',labelrows);csvwrite(OUT/'donor_availability.csv',donrows);csvwrite(OUT/'source_provenance.csv',sources)
write(OUT/'construction_status.json',dict(completed=True,all_build_checks_pass=all(r['passed'] for r in checks),seeds=SEEDS))

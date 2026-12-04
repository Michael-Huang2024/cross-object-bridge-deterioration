"""Stage7 read-only D00 composition, paired effects and conditional cell bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
import json, hashlib, time, datetime
OUT=Path(__file__).resolve().parent
ROOT=Path(r'D:\P2_0927_01')
B4=ROOT/'outputs/incomplete_dataset_build/20261004_192231_ET'
B5=ROOT/'outputs/tft_formal_gpu/20261004_200259_ET'
B6=ROOT/'outputs/stage6_d00_results/20261005_081948_ET'
FORMAL=[613,827,1031,1217,1459]
SEEDS=[101]+FORMAL
CHANNELS=['Deff','Jcl','Csurf','Crebar','Damage']
TARGETS=CHANNELS[2:]
BOOT_SEED=2026100507
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,v):
    (OUT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(name,rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig',na_rep='NA',float_format='%.17g')
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def scope_rows(partition,kind):
    for part in ['all','train','validation','test']:
        for role in ['all_objects','A_reference_only','B_supervision_candidates_and_reference']:
            keep=np.ones(500,bool) if part=='all' else partition==part
            if role.startswith('A_'):keep=keep&(kind==0)
            if role.startswith('B_'):keep=keep&(kind==1)
            yield part,role,keep
def main():
    start=time.perf_counter()
    assert not (OUT/'analysis_status.json').exists(),'Use a new independent directory'
    paths=[B4/'dataset_manifest.csv',B4/'dataset_counts.csv',B4/'interfaces.py',B4/'build.py',B4/'build_config.json',B4/'build_status.json',B5/'result_manifest_sha256.csv',B5/'evaluation_protocol.json',B5/'fixed_checkpoint_manifest.csv',B6/'output_manifest_sha256.csv',B6/'analysis_status.json',B6/'delivery_status.json',B6/'paired_improvements.csv',B6/'main_metrics.csv',B6/'arm_summary.csv',B6/'stage6_results_report.md',B6/'subgroup_aggregate_improvements.csv',B6/'donor_availability_summary.csv']
    for seed in SEEDS:
        base=B4/f'seed_{seed}'
        paths += [base/'visible'/f for f in ['common_visible.npz','frozen_masks.npz','object_plans.csv']]
    for seed in FORMAL:
        paths += [B5/'evaluation'/f'seed_{seed}_{method}_predictions.npz' for method in ['self_only','matched_basket','wrong_basket']]
        paths += [B4/f'seed_{seed}/donor_provenance/{part}_matched_basket.npz' for part in ['train','validation','test']]
    known={}
    for p in [B4/'dataset_manifest.csv',B5/'result_manifest_sha256.csv',B6/'output_manifest_sha256.csv']:
        f=pd.read_csv(p)
        known.update({str(Path(r.path).resolve()):r.sha256 for r in f.itertuples()})
    manifest=[]
    for p in paths:
        h=sha(p);expected=known.get(str(p.resolve()))
        assert expected is None or h==expected,f'Frozen input hash mismatch: {p}'
        manifest.append(dict(path=str(p),bytes=p.stat().st_size,sha256=h,historical_manifest_verified=expected is not None))
    csv('input_manifest.csv',manifest)
    cfg=dict(created_at=datetime.datetime.now().astimezone().isoformat(),stage='Stage7',formal_seeds=FORMAL,development_seed=101,source_directories=[str(B4),str(B5),str(B6)],channels=CHANNELS,scenario='D00',units='simulation units',bootstrap=dict(iterations=10000,rng='explicit PCG64 + SeedSequence',namespace=BOOT_SEED,seed_components=['namespace','dataset_seed'],sampling='per seed independent uniform sample of10 test cells with replacement; same draws for paired arms and all targets',contrast='matched_vs_self',metric='pooled three-step RMSE',across_seed='equal arithmetic mean of five seed effects',interval='np.percentile linear 2.5,97.5; conditional test-cell resampling only'),example_selection=dict(dataset_seed=101,rule='Within each assigned age band x interval, select lowest object ID with both an eligible point-deletion and an eligible block-deletion; otherwise lowest ID. Eligibility uses plan/masks only, never prediction errors.',number=9,development_only=True),missingness=dict(denominators=['all500/partition/role object-month-channel grid, ages1..720','same scope within assigned240-month record range'],sequential_order=['within_age_range','scheduled_observation','variable_measured','not random_point_dropout','not block_dropout'],actual_visit='object-month with at least one final visible channel; proxy, no separate physical visit log',independent_reasons='overlapping raw cause masks, never sum'),no_training=True,no_inference=True)
    write('analysis_config.json',cfg);(OUT/'analysis_config.sha256').write_text(sha(OUT/'analysis_config.json'),encoding='utf-8')
    assert read(B6/'delivery_status.json')['completed']
    composition=[];subsets=[];missing=[];reasons=[];stepcounts=[];checks=[];example=[];usage=[]
    counts=pd.read_csv(B4/'dataset_counts.csv')
    for seed in SEEDS:
        base=B4/f'seed_{seed}'
        a=load(base/'visible/common_visible.npz');m=load(base/'visible/frozen_masks.npz');p=pd.read_csv(base/'visible/object_plans.csv')
        f=m['final_observed'];within=m['within_age_range'];sched=m['scheduled_observation'];vm=m['variable_measured']
        assert f.shape==(500,720,5) and np.array_equal(a['observed_mask'],f) and np.array_equal(np.isfinite(a['values']),f)
        assert np.array_equal(p.original_object_id,a['original_object_id']) and np.array_equal(p.cell,a['cell']) and np.array_equal(p.partition,a['partition'])
        assert np.all(within.sum(axis=1)==240) and np.all(vm.sum(axis=1)==p.measured_count)
        stages=[np.broadcast_to(within[:,:,None],f.shape),np.broadcast_to(sched[:,:,None],f.shape),np.broadcast_to(vm[:,None,:],f.shape),np.broadcast_to((~m['random_point_dropout'])[:,:,None],f.shape),np.broadcast_to((~m['block_dropout'])[:,:,None],f.shape)]
        cumulative=np.ones_like(f)
        for z in stages:cumulative &= z
        assert np.array_equal(cumulative,f),'Mask rule mismatch'
        checks.append(dict(seed=seed,check='visible identity, finite-mask equivalence,240-month band and exact AND mask composition',passed=True))
        for part,role,k in scope_rows(a['partition'],a['kind']):
            q=p.loc[k];n=int(k.sum());final=f[k];w=within[k]
            anyvis=final.any(axis=2);planned=(within&sched)[k]
            header=dict(seed=seed,dataset_role='development' if seed==101 else 'formal',partition=part,object_role=role)
            row=header|dict(objects=n,cells=len(np.unique(a['cell'][k])),monthly_grid_points=n*720,within_record_object_months=int(w.sum()),A_objects=int((a['kind'][k]==0).sum()),B_supervision_candidate_objects=int((a['kind'][k]==1).sum()),potential_reference_objects=n,planned_visit_object_months=int(planned.sum()),actual_visit_object_months=int(anyvis.sum()),object_months_with_any_visible_channel=int(anyvis.sum()),object_months_all_channels_missing=int((~anyvis).sum()),calendar_months_with_any_visible_object=int(anyvis.any(axis=0).sum()),within_record_all_channels_missing=int((w&~anyvis).sum()),visible_scalar_values=int(final.sum()),visible_true_zeros=int(((a['values'][k]==0)&final).sum()))
            for lo,hi in [(1,240),(241,480),(481,720)]:row[f'age_band_{lo}_{hi}_objects']=int(((q.record_start==lo)&(q.record_end==hi)).sum())
            for interval in [1,6,12]:row[f'interval_{interval}_objects']=int((q.interval==interval).sum())
            for v in [2,3]:row[f'measured_{v}_variables_objects']=int((q.measured_count==v).sum())
            composition.append(row)
            for sub,z in q.groupby('measured_variables',sort=True):subsets.append(header|dict(variable_subset=sub,measured_count=int(z.measured_count.iloc[0]),objects=len(z),object_denominator=n,object_fraction=len(z)/n))
            for domain,dm in [('full_1_720_grid',np.ones_like(w)),('assigned_240_month_record_range',w)]:
                for j,channel in list(enumerate(CHANNELS))+[(-1,'ALL_FIVE_CHANNELS')]:
                    denom=int(dm.sum())*(5 if j==-1 else 1);seen=int((final&dm[:,:,None]).sum()) if j==-1 else int((final[:,:,j]&dm).sum())
                    missing.append(header|dict(domain=domain,variable=channel,denominator_scalar_slots=denom,visible_values=seen,missing_values=denom-seen,missing_fraction=(denom-seen)/denom,denominator_description='object x included month x channel; all five channels for ALL',zero_is_missing=False))
            causes={'outside_assigned_age_range':~stages[0],'off_observation_schedule':~stages[1],'unmeasured_variable':~stages[2],'random_point_deletion':~stages[3],'continuous_block_deletion':~stages[4]}
            for cause,r in causes.items():reasons.append(header|dict(reason=cause,raw_marked_scalar_slots=int(r[k].sum()),full_grid_denominator=n*720*5,within_record_marked_scalar_slots=int((r[k]&w[:,:,None]).sum()),within_record_denominator=n*240*5,note='independent masks overlap; do not sum'))
            prev=n*720*5;cum=np.ones_like(final)
            for order,(stage,keep) in enumerate(zip(cfg['missingness']['sequential_order'],stages),1):
                cum &= keep[k];now=int(cum.sum());stepcounts.append(header|dict(order=order,stage=stage,remaining_scalar_slots=now,newly_removed_scalar_slots=prev-now,note='ordered AND reduction; distinct from independent raw reason count'));prev=now
        for r in counts[counts.seed==seed].itertuples():usage.append(dict(seed=seed,role=r.role,partition=r.partition,all_objects=r.objects,A_reference_only_objects=r.A_objects,B_supervision_candidate_objects=r.B_objects,B_objects_with_any_visible_future_label=r.B_objects_with_any_label,candidate_B_query_windows=r.query_windows,windows_with_any_visible_label=r.windows_with_any_visible_label,windows_without_visible_label=r.windows_without_visible_label,visible_label_slots=r.label_slots,actual_supervised_windows=r.windows_with_any_visible_label if r.partition!='test' else 0,independent_test_queries=r.query_windows if r.partition=='test' else 0,note='train/validation use visible future B labels; all fixed test queries use hidden evaluation truth; donor objects are not added to supervision sample count'))
        if seed==101:
            ids=[]
            for lo in [1,241,481]:
                for interval in [1,6,12]:
                    cand=p[(p.record_start==lo)&(p.interval==interval)].sort_values('original_object_id')
                    eligible=[]
                    for row in cand.itertuples():
                        i=int(row.original_object_id);basekeep=within[i]&sched[i]
                        if np.any(basekeep&m['random_point_dropout'][i]) and np.any(basekeep&m['block_dropout'][i]):eligible.append(i)
                    i=eligible[0] if eligible else int(cand.original_object_id.iloc[0]);ids.append(i)
                    row=p.iloc[i].to_dict();row['selection_rule']='lowest ID with both eligible deletion types' if eligible else 'lowest ID fallback';example.append(row)
            csv('mask_example_selection.csv',example)
            np.savez_compressed(OUT/'mask_example_data.npz',dataset_seed=np.array(101),object_id=np.array(ids),final_observed=f[ids],within_age_range=within[ids],scheduled_observation=sched[ids],random_point_dropout=m['random_point_dropout'][ids],block_dropout=m['block_dropout'][ids],variable_measured=vm[ids],age_months=a['age_months'])
        print('Composition complete:',seed,flush=True)
    csv('dataset_composition.csv',composition);csv('variable_subset_counts.csv',subsets);csv('missingness_summary.csv',missing);csv('missingness_reason_counts.csv',reasons);csv('ordered_mask_reductions.csv',stepcounts);csv('supervision_and_reference_usage.csv',usage)
    pairs=pd.read_csv(B6/'paired_improvements.csv',dtype={'horizon':str})
    pairs=pairs[pairs.horizon=='pooled'].copy();assert len(pairs)==60
    csv('paired_errors_by_seed.csv',pairs)
    summaries=[];loso=[]
    for keys,g in pairs.groupby(['target','metric','contrast'],sort=False):
        target,metric,contrast=keys
        x=g.improvement_percent.to_numpy();d=g.absolute_error_reduction.to_numpy();c=g.control_error.to_numpy();mat=g.matched_error.to_numpy()
        summary=dict(target=target,metric=metric,contrast=contrast,seeds=5,control_mean_error=c.mean(),control_sample_SD=c.std(ddof=1),matched_mean_error=mat.mean(),matched_sample_SD=mat.std(ddof=1),mean_absolute_error_reduction=d.mean(),absolute_sample_SD=d.std(ddof=1),absolute_median=np.median(d),absolute_min=d.min(),absolute_max=d.max(),mean_seed_relative_improvement=x.mean(),relative_sample_SD=x.std(ddof=1),relative_median=np.median(x),relative_min=x.min(),relative_max=x.max(),positive_seeds=int((d>0).sum()),relative_change_of_mean_errors=100*(c.mean()-mat.mean())/c.mean() if c.mean()!=0 else np.nan,units='simulation units; relative quantities percent')
        for seed in FORMAL:
            z=g[g.seed!=seed];loso.append(dict(target=target,metric=metric,contrast=contrast,excluded_seed=seed,retained_seeds=4,mean_absolute_error_reduction=z.absolute_error_reduction.mean(),mean_seed_relative_improvement=z.improvement_percent.mean(),absolute_direction='positive' if z.absolute_error_reduction.mean()>0 else 'negative' if z.absolute_error_reduction.mean()<0 else 'zero',relative_direction='positive' if z.improvement_percent.mean()>0 else 'negative' if z.improvement_percent.mean()<0 else 'zero',interpretation='descriptive exclusion sensitivity; no refitting or seed removal'))
        z=pd.DataFrame(loso);z=z[(z.target==target)&(z.metric==metric)&(z.contrast==contrast)]
        summary.update(loso_absolute_min=z.mean_absolute_error_reduction.min(),loso_absolute_max=z.mean_absolute_error_reduction.max(),loso_relative_min=z.mean_seed_relative_improvement.min(),loso_relative_max=z.mean_seed_relative_improvement.max(),loso_absolute_direction_stable=bool(np.all(z.mean_absolute_error_reduction>0) or np.all(z.mean_absolute_error_reduction<0)),loso_relative_direction_stable=bool(np.all(z.mean_seed_relative_improvement>0) or np.all(z.mean_seed_relative_improvement<0)))
        summaries.append(summary)
    csv('paired_error_summary.csv',summaries);csv('leave_one_seed_out.csv',loso)
    # Confirm saved matched reference pools are entirely within each physical cell.
    link_checks=[];cell_rows=[];seed_boot=[];sampling=[]
    for seed in FORMAL:
        a=load(B4/f'seed_{seed}/visible/common_visible.npz')
        for part in ['train','validation','test']:
            d=load(B4/f'seed_{seed}/donor_provenance/{part}_matched_basket.npz');ids=d['source_object_ids'];objects=d['object_id'];t=d['source_step_indices'];valid=d['valid'];origin=d['forecast_origin']
            same=bool(np.all(a['cell'][ids]==a['cell'][objects,None]));noself=bool(np.all(ids!=objects[:,None]));safe=bool(np.all(a['partition'][ids]==part));causal=bool(np.all(t[valid]<=np.broadcast_to(origin[:,None,None],t.shape)[valid]) and np.all(t[valid]>=np.broadcast_to((origin-59)[:,None,None],t.shape)[valid]))
            observed=bool(np.all(a['observed_mask'][ids[:,:,None],np.maximum(t,0),np.arange(5)[None,None,:]][valid]))
            link_checks.append(dict(seed=seed,partition=part,same_cell=same,self_excluded=noself,same_partition=safe,within_causal60month_window=causal,source_really_visible=observed,passed=same and noself and safe and causal and observed,queries=len(objects)))
        pred={method:load(B5/'evaluation'/f'seed_{seed}_{method}_predictions.npz') for method in ['self_only','matched_basket','wrong_basket']}
        ref=pred['self_only']
        for method,z in pred.items():
            for key in ['truth','cell','object_id','window_id','forecast_origin','horizon','target']:assert np.array_equal(z[key],ref[key]),f'Alignment {seed} {method} {key}'
        cells=np.unique(ref['cell']);assert len(cells)==10
        sse=np.zeros((10,2,3));n=np.zeros(10,np.int64)
        for i,c in enumerate(cells):
            k=ref['cell']==c;n[i]=int(k.sum()*3)
            for mi,method in enumerate(['self_only','matched_basket']):
                z=pred[method];r=z['prediction'][k]-z['truth'][k];assert np.isfinite(r).all();sse[i,mi]=np.square(r).sum(axis=(0,1))
                for j,target in enumerate(TARGETS):cell_rows.append(dict(seed=seed,cell=int(c),method=method,target=target,SSE=sse[i,mi,j],effective_residual_count=int(n[i]),objects=len(np.unique(z['object_id'][k])),windows=int(k.sum())))
        # Verify sufficient statistics reproduce the frozen pooled errors.
        for mi,method in enumerate(['self_only','matched_basket']):
            actual=np.sqrt(sse[:,mi].sum(axis=0)/n.sum())
            frozen=pd.read_csv(B6/'main_metrics.csv',dtype={'horizon':str});frozen=frozen[(frozen.seed==seed)&(frozen.method==method)&(frozen.horizon=='pooled')].set_index('target')
            assert np.allclose(actual,frozen.loc[TARGETS,'RMSE'],rtol=1e-13,atol=1e-15)
        if not all(x['passed'] for x in link_checks):continue
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([BOOT_SEED,seed])))
        before=rng.bit_generator.state
        pick=rng.integers(0,10,size=(10000,10));weights=(pick[:,:,None]==np.arange(10)[None,None,:]).sum(axis=1)
        total_n=weights@n;sample_sse=np.einsum('bc,cmj->bmj',weights,sse)
        errors=np.sqrt(sample_sse/total_n[:,None,None]);absolute=errors[:,0]-errors[:,1];relative=100*absolute/errors[:,0]
        seed_boot.append(dict(seed=seed,absolute=absolute,relative=relative))
        sampling.append((seed,cells,pick))
        write(f'bootstrap_rng_seed_{seed}.json',dict(seed_sequence=[BOOT_SEED,seed],before=before,after=rng.bit_generator.state))
        print('Bootstrap complete:',seed,flush=True)
    csv('reference_connection_checks.csv',link_checks);csv('cell_sufficient_statistics.csv',cell_rows)
    boot_rows=[];draw_rows=[]
    eligible=all(x['passed'] for x in link_checks)
    if eligible:
        assert len(seed_boot)==5
        np.savez_compressed(OUT/'bootstrap_cell_draws.npz',namespace_seed=np.array(BOOT_SEED),dataset_seeds=np.array(FORMAL),cell_ids=np.stack([z[1] for z in sampling]),sampled_cell_indices=np.stack([z[2] for z in sampling]),index_rule=np.array('sampled_cell_indices index each seed-specific cell_ids, not cross-seed physical matches'))
        for mode in ['absolute','relative']:
            all_values=np.stack([s[mode] for s in seed_boot]);avg=all_values.mean(axis=0)
            for j,target in enumerate(TARGETS):
                for i,seed in enumerate(FORMAL+['five_seed_mean']):
                    v=all_values[i,:,j] if i<5 else avg[:,j];lo,hi=np.percentile(v,[2.5,97.5]);boot_rows.append(dict(seed=seed,target=target,contrast='matched_vs_self',metric='pooled three-step RMSE',effect='absolute_error_reduction' if mode=='absolute' else 'relative_improvement_percent',observed_effect=float(pairs[(pairs.target==target)&(pairs.metric=='RMSE')&(pairs.contrast=='matched_vs_self')][('absolute_error_reduction' if mode=='absolute' else 'improvement_percent')].mean()) if i==5 else float(pairs[(pairs.seed==seed)&(pairs.target==target)&(pairs.metric=='RMSE')&(pairs.contrast=='matched_vs_self')][('absolute_error_reduction' if mode=='absolute' else 'improvement_percent')].iloc[0]),bootstrap_mean=v.mean(),bootstrap_median=np.median(v),lower_2_5=lo,upper_97_5=hi,contains_zero=bool(lo<=0<=hi),iterations=10000,conditioning='fixed trained models and five seeds; test-cell composition only',units='simulation units' if mode=='absolute' else 'percent'))
                for b in range(10000):draw_rows.append(dict(iteration=b+1,target=target,effect=mode,equal_five_seed_mean=avg[b,j]))
        pd.DataFrame(draw_rows).to_csv(OUT/'bootstrap_mean_effect_draws.csv.gz',index=False,float_format='%.17g',compression='gzip')
    csv('conditional_cell_bootstrap.csv',boot_rows)
    checks.append(dict(seed='all',check='bootstrap matched same-cell eligibility',passed=eligible))
    csv('validation_checks.csv',checks)
    final=[]
    for row in manifest:final.append(dict(path=row['path'],before=row['sha256'],after=sha(row['path']),unchanged=sha(row['path'])==row['sha256']))
    csv('protected_inputs_final.csv',final);assert all(r['unchanged'] for r in final)
    write('analysis_status.json',dict(completed=True,formal_seeds=FORMAL,composition_seeds=SEEDS,bootstrap_eligible=eligible,bootstrap_iterations=10000 if eligible else 0,protected_inputs=len(final),sources_unchanged=True,training=False,inference=False,elapsed_analysis_seconds=time.perf_counter()-start,issues=[] if eligible else ['matched reference connection checks failed: conditional bootstrap not applicable']))
if __name__=='__main__':main()

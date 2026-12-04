"""Step 4: descriptive links between performance and data features at case, seed-band and object level."""
from common import *
from scipy.stats import spearmanr
perf=pd.read_csv(OUTDIR/'02_five_case_three_target_performance.csv');ch=pd.read_csv(OUTDIR/'03_data_characteristics_by_case.csv')
band=pd.read_csv(OUTDIR/'s2_age_band_performance.csv');sup=pd.read_csv(OUTDIR/'s2_age_band_training_supervision.csv');obj=pd.read_csv(OUTDIR/'s2_object_level.csv')
rows=[]
# (a) case level, n=5 (descriptive only)
for scope in ['full_noisy','actual_visible']:
    for tg in TARGETS:
        p=perf[(perf.scope==scope)&(perf.target==tg)].set_index('seed').loc[SEEDS];c=ch.set_index('seed').loc[SEEDS]
        feats={'self_RMSE':p.self_RMSE,'train_supervised_label_slots':c[f'{tg}_train_supervised_label_slots'],'test_mean_own_target_density':c[f'{tg}_test_mean_own_target_density'],
               'test_objects_target_in_subset':c[f'{tg}_test_objects_target_in_subset'],'matched_target_donor_coverage':c[f'{tg}_matched_target_donor_coverage'],'matched_mean_target_donors':c[f'{tg}_matched_mean_target_donors'],
               'matched_minus_wrong_donor_coverage':c[f'{tg}_matched_target_donor_coverage']-c[f'{tg}_wrong_target_donor_coverage']}
        if tg=='Damage':
            feats['train_damage_S1_frac']=c.train_damage_S1_frac;feats['donor_damage_S1_frac']=c.donor_damage_S1_frac;feats[f'test_damage_{scope}_S1_frac']=c[f'test_damage_{scope}_S1_frac']
        for f,v in feats.items():
            rows.append(dict(level='case (n=5)',scope=scope,target=tg,feature=f,spearman_rho=spearmanr(v,p.gain_vs_self_pct).statistic,n=5,values=';'.join(f'{s}:{x:.4g}' for s,x in zip(SEEDS,v)),gains=';'.join(f'{s}:{x:.2f}' for s,x in zip(SEEDS,p.gain_vs_self_pct))))
# (b) seed x age band (15 units per target; bands within a seed share one trained model)
for scope in ['full_noisy','actual_visible']:
    for tg in TARGETS:
        b=band[(band.scope==scope)&(band.target==tg)].merge(sup[sup.target==tg][['seed','age_band','train_unique_supervised_labels','train_visible_values_target_channel_all_train_objects']],on=['seed','age_band'])
        for f in ['self_RMSE','train_unique_supervised_labels','train_visible_values_target_channel_all_train_objects','mean_own_target_density','target_in_subset_query_frac','matched_target_donor_coverage','matched_mean_target_donors']:
            r=spearmanr(b[f],b.gain_vs_self_pct).statistic
            # seed-centred
            bb=b.copy();bb['rf']=bb.groupby('seed')[f].rank();bb['rg']=bb.groupby('seed').gain_vs_self_pct.rank()
            rc=np.corrcoef(bb.rf-bb.groupby('seed').rf.transform('mean'),bb.rg-bb.groupby('seed').rg.transform('mean'))[0,1]
            rows.append(dict(level='seed x age band (n=15)',scope=scope,target=tg,feature=f,spearman_rho=r,seed_centred_rank_r=rc,n=len(b)))
        # does band-specific supervision relate to self-only error (data-quantity effect on the baseline itself)?
        rows.append(dict(level='seed x age band (n=15)',scope=scope,target=tg,feature='train_unique_supervised_labels vs self_RMSE',spearman_rho=spearmanr(b.train_unique_supervised_labels,b.self_RMSE).statistic,n=len(b)))
# (c) objects: target in measured subset (complete grid only; visible scope contains only measured targets by construction)
for tg in TARGETS:
    z=obj[obj.target==tg]
    for flag in [False,True]:
        g=z[z.target_in_subset==flag]
        per=[];
        for s in SEEDS:
            gg=g[g.seed==s];per.append(100*(np.sqrt((gg.self_RMSE**2*gg.queries).sum()/gg.queries.sum())-np.sqrt((gg.matched_RMSE**2*gg.queries).sum()/gg.queries.sum()))/np.sqrt((gg.self_RMSE**2*gg.queries).sum()/gg.queries.sum()))
        rows.append(dict(level='objects (n=300 per target)',scope='full_noisy',target=tg,feature=f'target_in_subset={flag}',objects=len(g),improved_object_frac=float((g.abs_change<0).mean()),median_object_gain=float(g.gain_vs_self_pct.median()),mean_self_RMSE=float(g.self_RMSE.mean()),mean_own_target_density=float(g.own_target_density.mean()),seed_pooled_gain_pct=';'.join(f'{s}:{x:.2f}' for s,x in zip(SEEDS,per)),seeds_positive=int((np.array(per)>0).sum())))
    r=spearmanr(z.self_RMSE,z.gain_vs_self_pct).statistic
    rows.append(dict(level='objects (n=300 per target)',scope='full_noisy',target=tg,feature='object self_RMSE',spearman_rho=r,n=len(z)))
    rows.append(dict(level='objects (n=300 per target)',scope='full_noisy',target=tg,feature='object own_target_density',spearman_rho=spearmanr(z.own_target_density,z.gain_vs_self_pct).statistic,n=len(z)))
    rows.append(dict(level='objects (n=300 per target)',scope='full_noisy',target=tg,feature='object target_donor_coverage',spearman_rho=spearmanr(z.target_donor_coverage,z.gain_vs_self_pct).statistic,n=len(z)))
pd.DataFrame(rows).to_csv(OUTDIR/'s3_associations.csv',index=False)
# Top / Bottom 3 and 10% groups
o=obj.copy();out=[];grp=[]
for tg in TARGETS:
    z=o[o.target==tg].sort_values(['abs_change','seed','object_id']).reset_index(drop=True)
    z['rank_by_abs_RMSE_change']=np.arange(1,len(z)+1)
    t=pd.concat([z.head(3).assign(group='Top3_largest_RMSE_reduction'),z.tail(3).assign(group='Bottom3_largest_RMSE_increase')]);out.append(t)
    z['decile_group']=np.where(z.rank_by_abs_RMSE_change<=30,'top10pct',np.where(z.rank_by_abs_RMSE_change>270,'bottom10pct','middle80pct'))
    for gname,g in z.groupby('decile_group'):
        grp.append(dict(target=tg,group=gname,objects=len(g),mean_self_RMSE=g.self_RMSE.mean(),median_gain_pct=g.gain_vs_self_pct.median(),mean_abs_change=g.abs_change.mean(),target_in_subset_frac=g.target_in_subset.mean(),mean_own_target_density=g.own_target_density.mean(),
            mean_target_donor_coverage=g.target_donor_coverage.mean(),mean_target_donors=g.mean_target_donors.mean(),band_1_240=(g.age_band=='1-240').mean(),band_241_480=(g.age_band=='241-480').mean(),band_481_720=(g.age_band=='481-720').mean(),
            interval_12_frac=(g.interval==12).mean(),damage_unsaturated_record_frac=g.damage_unsaturated_record_frac.mean(),seed_counts=';'.join(f'{s}:{(g.seed==s).sum()}' for s in SEEDS)))
pd.concat(out).to_csv(OUTDIR/'s3_top_bottom3_objects.csv',index=False);pd.DataFrame(grp).to_csv(OUTDIR/'s3_top_bottom_decile_groups.csv',index=False)
print('ok')

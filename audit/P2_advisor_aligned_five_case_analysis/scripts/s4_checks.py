"""Step 5: remaining checks - activation timing, matched-vs-wrong counts, visible scope composition, supervision identity."""
from common import *
rows=[]
for seed in SEEDS:
    src=source(seed);L=src['latent'];mk=masks(seed);ref=pred(seed,'self_only')
    C=L[:,:,3];Dm=L[:,:,4]
    first=np.argmax(C>0.30,axis=1)+1;never=~(C>0.30).any(axis=1)
    firstD=np.argmax(Dm>=0.99,axis=1)+1
    sc,t=scope_mask(seed,ref,mk);obj=ref['object_id']
    vis_measured=[bool(mk['variable_measured'][np.broadcast_to(obj[:,None],sc['actual_visible'][:,:,j].shape)[sc['actual_visible'][:,:,j]],TCH[tg]].all()) for j,tg in enumerate(TARGETS)]
    rows.append(dict(seed=seed,first_age_crebar_latent_gt_030_min=int(first.min()),first_age_crebar_latent_gt_030_max=int(first.max()),objects_never_activated=int(never.sum()),
        first_age_damage_latent_ge_099_min=int(firstD.min()),first_age_damage_latent_ge_099_median=float(np.median(firstD)),first_age_damage_latent_ge_099_max=int(firstD.max()),
        min_test_target_age=int(t.min()+1),visible_records_all_from_measured_target=all(vis_measured)))
pd.DataFrame(rows).to_csv(OUTDIR/'s4_activation_and_scope_checks.csv',index=False)
p=pd.read_csv(OUTDIR/'02_five_case_three_target_performance.csv')
mw=p.groupby(['scope','target']).agg(matched_better_than_self=('gain_vs_self_pct',lambda x:int((x>0).sum())),matched_better_than_wrong=('gain_vs_wrong_pct',lambda x:int((x>0).sum())),mean_gain_vs_self=('gain_vs_self_pct','mean'),mean_gain_vs_wrong=('gain_vs_wrong_pct','mean')).reset_index()
mw.to_csv(OUTDIR/'s4_matched_vs_wrong_summary.csv',index=False)
# pattern per case
pat=[]
for scope in ['full_noisy','actual_visible']:
    for seed in SEEDS:
        g=p[(p.scope==scope)&(p.seed==seed)].set_index('target').gain_vs_self_pct
        s=''.join('+' if g[tg]>0 else '-' for tg in TARGETS)
        lab={'+++':'all three improve','++-':'both concentrations improve, Damage worsens','---':'all three worsen'}.get(s,'partial improvement')
        pat.append(dict(scope=scope,seed=seed,Csurf=g['Csurf'],Crebar=g['Crebar'],Damage=g['Damage'],sign_pattern=s,pattern=lab,mean_of_three=g.mean()))
pd.DataFrame(pat).to_csv(OUTDIR/'s4_case_patterns.csv',index=False)
print(pd.DataFrame(rows).to_string());print(mw.round(2).to_string());print(pd.DataFrame(pat).round(2).to_string())
# baseline-error check with ABSOLUTE RMSE reduction (guards against ratio / regression-to-mean artefacts)
from scipy.stats import spearmanr
c=pd.read_csv(OUTDIR/'s2_seed_cell_performance.csv');o=pd.read_csv(OUTDIR/'s2_object_level.csv');rows=[]
for sc in ['full_noisy','actual_visible']:
    for tg in TARGETS:
        per=[]
        for s in SEEDS:
            g=c[(c.scope==sc)&(c.target==tg)&(c.seed==s)].dropna(subset=['self_RMSE','abs_change'])
            per.append(spearmanr(g.self_RMSE,-g.abs_change).statistic if len(g)>=5 else np.nan)
        per=np.array(per,float)
        rows.append(dict(level='cell within seed',scope=sc,target=tg,**{f'rho_seed_{s}':v for s,v in zip(SEEDS,per)},seeds_positive=int((per>0).sum()),seeds_defined=int(np.isfinite(per).sum()),median_rho=float(np.nanmedian(per))))
for tg in TARGETS:
    z=o[o.target==tg];rows.append(dict(level='objects (n=300)',scope='full_noisy',target=tg,median_rho=float(spearmanr(z.self_RMSE,-z.abs_change).statistic)))
pd.DataFrame(rows).to_csv(OUTDIR/'s4_baseline_vs_absolute_reduction.csv',index=False)
print(pd.DataFrame(rows).round(2).to_string())

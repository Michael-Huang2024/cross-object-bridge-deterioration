"""Step 1-2: identity checks, reproduce complete-grid (Table 6/S3) and all four S9 evaluation sets."""
from common import *
rows=[];checks=[];uniq=[]
for seed in SEEDS:
    P={m:pred(seed,m) for m in METHODS};ref=P['self_only'];mk=masks(seed);src=source(seed);pl=plans(seed)
    for m in METHODS:
        for k in ['truth','object_id','cell','window_id','forecast_origin']:assert np.array_equal(P[m][k],ref[k]),(seed,m,k)
    q=load(B4/f'seed_{seed}/queries/test.npz')
    for k in ['object_id','forecast_origin','window_id']:assert np.array_equal(q[k],ref[k])
    sc,t=scope_mask(seed,ref,mk);obj=ref['object_id']
    # index convention check: saved complete-grid truth == source noisy at month index origin+h
    noisy=src['noisy'][obj[:,None,None],t[:,:,None],np.array([2,3,4])[None,None,:]]
    idx_ok=np.array_equal(noisy,ref['truth'])
    vis_vals=load(B4/f'seed_{seed}/visible/common_visible.npz')
    vis_ok=np.array_equal(vis_vals['observed_mask'],mk['final_observed'])
    checks.append(dict(seed=seed,test_queries=len(obj),test_objects=len(np.unique(obj)),test_cells=len(np.unique(ref['cell'])),all_test_partition=bool((pl.partition.values[np.unique(obj)]=='test').all()),all_B_objects=bool((pl.kind.values[np.unique(obj)]==1).all()),three_methods_aligned=True,truth_equals_source_noisy_at_origin_plus_h=idx_ok,visible_mask_equals_frozen_final_observed=vis_ok))
    for scope in SCOPES:
        for j,tg in enumerate(TARGETS):
            s=sc[scope][:,:,j]
            lab=set(zip(obj[:,None].repeat(3,1)[s],t[s]))
            for m in METHODS:
                r=(P[m]['prediction'][:,:,j]-ref['truth'][:,:,j])[s]
                rows.append(dict(seed=seed,scope=scope,target=tg,method=m,RMSE=rmse(r),MAE=float(np.mean(np.abs(r))) if r.size else np.nan,records=int(s.sum()),unique_labels=len(lab),objects=len(np.unique(np.broadcast_to(obj[:,None],s.shape)[s])),cells=len(np.unique(np.broadcast_to(ref['cell'][:,None],s.shape)[s]))))
df=pd.DataFrame(rows);df.to_csv(OUTDIR/'s1_metrics_by_seed_scope.csv',index=False)
pd.DataFrame(checks).to_csv(OUTDIR/'s1_identity_checks.csv',index=False)
# reconcile complete grid with stage6 main_metrics
mm=pd.read_csv(B6/'main_metrics.csv',dtype={'horizon':str});mm=mm[mm.horizon=='pooled']
rec=[]
for r in df[df.scope=='full_noisy'].itertuples():
    o=mm[(mm.seed==r.seed)&(mm.method==r.method)&(mm.target==r.target)].iloc[0]
    rec.append(dict(seed=r.seed,method=r.method,target=r.target,recomputed_RMSE=r.RMSE,stage6_RMSE=o.RMSE,abs_diff=abs(r.RMSE-o.RMSE),recomputed_MAE=r.MAE,stage6_MAE=o.MAE))
rec=pd.DataFrame(rec);rec.to_csv(OUTDIR/'s1_complete_grid_reconciliation.csv',index=False)
# S9 summary
S9={('full_noisy','Csurf'):(0.16580,0.14924,8.84,8.72,4),('full_noisy','Crebar'):(0.10487,0.09043,12.40,9.89,5),('full_noisy','Damage'):(0.04826,0.04931,-3.14,14.50,2),
('age_scheduled','Csurf'):(0.14007,0.12592,9.29,6.28,5),('age_scheduled','Crebar'):(0.08220,0.07650,6.95,7.05,4),('age_scheduled','Damage'):(0.04046,0.04032,-2.11,14.21,2),
('age_scheduled_measured','Csurf'):(0.05302,0.05309,-0.17,8.80,2),('age_scheduled_measured','Crebar'):(0.03490,0.03677,-5.37,6.22,1),('age_scheduled_measured','Damage'):(0.01483,0.01719,-18.93,37.10,3),
('actual_visible','Csurf'):(0.04612,0.04729,-2.43,12.40,2),('actual_visible','Crebar'):(0.03126,0.03365,-7.52,6.79,1),('actual_visible','Damage'):(0.01319,0.01601,-22.94,30.88,2)}
out=[]
for (scope,tg),(sr,mr,g,sd,b) in S9.items():
    d=df[(df.scope==scope)&(df.target==tg)].pivot(index='seed',columns='method',values='RMSE')
    gg=100*(d.self_only-d.matched_basket)/d.self_only
    sub=df[(df.scope==scope)&(df.target==tg)&(df.method=='self_only')]
    rr=dict(scope=scope,target=tg,self_mean=d.self_only.mean(),matched_mean=d.matched_basket.mean(),gain_mean=gg.mean(),gain_sd=gg.std(ddof=1),better_seeds=int((d.matched_basket<d.self_only).sum()),records_min=sub.records.min(),records_max=sub.records.max(),labels_min=sub.unique_labels.min(),labels_max=sub.unique_labels.max(),objects_min=sub.objects.min(),objects_max=sub.objects.max(),
        S9_self=sr,S9_matched=mr,S9_gain=g,S9_sd=sd,S9_better=b)
    rr['match']=bool(abs(round(rr['self_mean'],5)-sr)<1e-9 and abs(round(rr['matched_mean'],5)-mr)<1e-9 and abs(round(rr['gain_mean'],2)-g)<1e-9 and abs(round(rr['gain_sd'],2)-sd)<1e-9 and rr['better_seeds']==b)
    out.append(rr)
o=pd.DataFrame(out);o.to_csv(OUTDIR/'s1_S9_reproduction.csv',index=False)
pd.set_option('display.width',250);print(pd.DataFrame(checks));print('max complete-grid diff vs stage6:',rec.abs_diff.max())
print(o[['scope','target','self_mean','S9_self','matched_mean','S9_matched','gain_mean','S9_gain','gain_sd','S9_sd','better_seeds','S9_better','records_min','records_max','labels_min','labels_max','objects_min','objects_max','match']].round(5).to_string())

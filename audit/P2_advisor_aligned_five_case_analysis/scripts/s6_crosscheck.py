"""Step 7: cross-check new outputs against independent historical stage6 files (no shared code path)."""
from common import *
p=pd.read_csv(OUTDIR/'02_five_case_three_target_performance.csv');sp=pd.read_csv(B6/'paired_improvements.csv',dtype={'horizon':str})
sg=pd.read_csv(B6/'subgroup_paired_improvements.csv',dtype={'horizon':str,'group':str});band=pd.read_csv(OUTDIR/'s2_age_band_performance.csv')
out=[]
for r in p[p.scope=='full_noisy'].itertuples():
    for contrast,col in [('matched_vs_self','gain_vs_self_pct'),('matched_vs_wrong','gain_vs_wrong_pct')]:
        o=sp[(sp.seed==r.seed)&(sp.target==r.target)&(sp.horizon=='pooled')&(sp.metric=='RMSE')&(sp.contrast==contrast)].iloc[0]
        out.append(dict(check='case gain vs stage6 paired_improvements',seed=r.seed,target=r.target,item=contrast,new=getattr(r,col),historical=o.improvement_percent,abs_diff=abs(getattr(r,col)-o.improvement_percent)))
for r in band[band.scope=='full_noisy'].itertuples():
    o=sg[(sg.seed==r.seed)&(sg.target==r.target)&(sg.horizon=='pooled')&(sg.metric=='RMSE')&(sg.contrast=='matched_vs_self')&(sg.dimension=='assigned_age_band')&(sg.group==r.age_band)].iloc[0]
    out.append(dict(check='age band gain vs stage6 subgroup',seed=r.seed,target=r.target,item=r.age_band,new=r.gain_vs_self_pct,historical=o.improvement_percent,abs_diff=abs(r.gain_vs_self_pct-o.improvement_percent)))
o=pd.DataFrame(out);o['consistent']=o.abs_diff<1e-9;o.to_csv(OUTDIR/'s6_crosscheck_vs_stage6.csv',index=False)
print(o.groupby('check').agg(n=('consistent','size'),all_consistent=('consistent','all'),max_abs_diff=('abs_diff','max')))

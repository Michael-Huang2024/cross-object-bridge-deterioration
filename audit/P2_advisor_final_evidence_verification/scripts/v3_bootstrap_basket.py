"""Q2/Q7 Step 3: conditional group-bootstrap intervals for noRef vs G0, reusing the frozen 1000 group-weight draws
(bootstrap_group_weights.npy) and the original estimator; first reproduces the published G5 vs noRef intervals."""
from c2 import *
sel=pd.read_csv(IE/'selection_manifest.csv').sort_values('object_index');groups=np.sort(sel.group_id.unique())
weight=np.load(IE/'bootstrap_group_weights.npy');gi=pd.read_csv(IE/'bootstrap_group_index.csv');assert np.array_equal(gi.group_id.values,groups)
W=weight[:,np.searchsorted(groups,sel.group_id.to_numpy())].astype(float)
d=pd.read_csv(IE/'object_error_summaries.csv',dtype={'horizon':str},usecols=['model','noise_pct','repeat','training_seed','object_index','support','target','horizon','n','SSE'])
d=d[(d.support=='visible')&(d.horizon=='all')]
runids=[(r,t) for r in [1,2,3] for t in [610131,610132,610133]]
def mat(x,model):
    z=x[x.model==model];a=np.full((len(sel),9),np.nan)
    for j,(r,t) in enumerate(runids):
        v=z[(z.repeat==r)&(z.training_seed==t)];a[v.object_index.astype(int).values,j]=np.where(v.n>0,v.SSE/v.n,np.nan)
    return a
bi=pd.read_csv(IE/'bootstrap_intervals.csv',dtype={'horizon':str,'level':str});sm=pd.read_csv(IE/'summary_metrics.csv',dtype={'horizon':str,'level':str})
rows=[]
for noise in [7,10]:
    for tg in TGT:
        x=d[(d.noise_pct==noise)&(d.target==tg)];M={m:mat(x,m) for m in ['G0','G5-noRef','G5']}
        for cname,(meth,ctl) in {'G5_vs_G5-noRef':('G5','G5-noRef'),'G5-noRef_vs_G0':('G5-noRef','G0')}.items():
            A=M[meth];B=M[ctl];valid=np.isfinite(A)&np.isfinite(B)
            subs=[('overall','all',np.ones(len(sel),bool))]+[(dim,str(l),sel[dim].astype(str).to_numpy()==str(l)) for dim in ['age_type','interval'] for l in sel[dim].unique()]
            for dim,level,take in subs:
                w=W[:,take];v=valid[take].astype(float);den=w@v
                with np.errstate(divide='ignore',invalid='ignore'):
                    ea=np.sqrt((w@np.nan_to_num(A[take]))/den);eb=np.sqrt((w@np.nan_to_num(B[take]))/den);g=np.where(eb>0,100*(eb-ea)/eb,np.nan)
                draws=g.mean(axis=1);good=np.isfinite(draws);lo,hi=np.quantile(draws[good],[.025,.975]) if good.sum()>=950 else (np.nan,np.nan)
                pt=sm[(sm.noise_pct==noise)&(sm.target==tg)&(sm.horizon=='all')&(sm.dimension==dim)&(sm.level==level)&(sm.weighting=='object_equal')&(sm.support=='visible')&(sm.contrast==cname)].iloc[0]
                r=dict(noise_pct=noise,target=tg,contrast=cname,dimension=dim,level=level,estimate=pt.gain_mean_pct,ci_low=lo,ci_high=hi,valid_replicates=int(good.sum()),excludes_zero=bool(lo>0 or hi<0))
                if cname=='G5_vs_G5-noRef':
                    o=bi[(bi.noise_pct==noise)&(bi.target==tg)&(bi.horizon=='all')&(bi.dimension==dim)&(bi.level==level)&(bi.weighting=='object_equal')]
                    r['published_low']=o.ci_low_pct.iloc[0];r['published_high']=o.ci_high_pct.iloc[0];r['reproduces_published']=bool(abs(o.ci_low_pct.iloc[0]-lo)<1e-9 and abs(o.ci_high_pct.iloc[0]-hi)<1e-9)
                rows.append(r)
R=pd.DataFrame(rows);R.to_csv(OUT/'v3_bootstrap_intervals.csv',index=False)
print('published G5/noRef intervals reproduced:',R[R.contrast=='G5_vs_G5-noRef'].reproduces_published.all(),(R.contrast=='G5_vs_G5-noRef').sum())
pd.set_option('display.width',220);print(R[R.contrast=='G5-noRef_vs_G0'].round(2).to_string())

import numpy as np, pandas as pd, sys
B=sys.argv[1]; out=sys.argv[2]; R=int(sys.argv[3]) if len(sys.argv)>3 else 2000
SEEDS=[613,827,1031,1217,1459]; T=["Csurf","Crebar","Damage"]; VI={"Csurf":2,"Crebar":3,"Damage":4}
rng=np.random.default_rng(20261113)
rows=[]; seedboot={}
for s in SEEDS:
    a=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_self_only_predictions.npz")
    b=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_matched_basket_predictions.npz")
    fm=np.load(f"{B}/incomplete_dataset_build/20261004_192231_ET/seed_{s}/visible/frozen_masks.npz")
    pos={o:i for i,o in enumerate(fm["original_object_id"])}; ix=np.array([pos[o] for o in a["object_id"]])
    cells=np.unique(a["cell"]); ci=np.searchsorted(cells,a["cell"]); C=len(cells)
    draws=np.stack([np.bincount(rng.integers(0,C,C),minlength=C) for _ in range(R)])  # same draws for all targets/supports/models
    oids=np.unique(a["object_id"]); oi=np.searchsorted(oids,a["object_id"]); ocell=np.array([ci[oi==k][0] for k in range(len(oids))])
    for j,t in enumerate(T):
        y=a["truth"][:,:,j]; es=(a["prediction"][:,:,j]-y)**2; em=(b["prediction"][:,:,j]-y)**2
        vis=np.stack([fm["final_observed"][ix,a["forecast_origin"]+h,VI[t]] for h in a["horizon"]],1)
        for sup,M in [("complete",np.ones_like(vis)),("visible",vis)]:
            # cell sums
            Ss=np.bincount(ci,(es*M).sum(1),C); Sm=np.bincount(ci,(em*M).sum(1),C); N=np.bincount(ci,M.sum(1),C)
            def gain(w): rs=np.sqrt(w@Ss/(w@N)); rm=np.sqrt(w@Sm/(w@N)); return 100*(rs-rm)/rs
            est=gain(np.ones(C)); bs=gain(draws.astype(float))
            # object share improved
            os_=np.bincount(oi,(es*M).sum(1),len(oids)); om=np.bincount(oi,(em*M).sum(1),len(oids)); on=np.bincount(oi,M.sum(1),len(oids))
            ok=on>0; imp=((om<os_)&ok).astype(float)
            def share(w): wo=w[:,ocell]*ok; return 100*(wo@imp)/wo.sum(1)
            sh=share(np.ones((1,C)))[0]; bsh=share(draws.astype(float))
            seedboot[(s,t,sup)]=bs
            rows.append(dict(seed=s,target=t,support=sup,objects=int(ok.sum()),cells=C,pooled_gain=est,gain_ci_lo=np.nanpercentile(bs,2.5),gain_ci_hi=np.nanpercentile(bs,97.5),
                             share_improved=sh,share_ci_lo=np.nanpercentile(bsh,2.5),share_ci_hi=np.nanpercentile(bsh,97.5),valid=int(np.isfinite(bs).sum())))
r=pd.DataFrame(rows); r.to_csv(f"{out}/D00_cell_bootstrap_by_seed.csv",index=False)
agg=[]
for t in T:
    for sup in ["complete","visible"]:
        m=np.nanmean(np.stack([seedboot[(s,t,sup)] for s in SEEDS]),0)
        e=r[(r.target==t)&(r.support==sup)]
        agg.append(dict(target=t,support=sup,mean_gain=e.pooled_gain.mean(),ci_lo=np.nanpercentile(m,2.5),ci_hi=np.nanpercentile(m,97.5),seeds_positive=int((e.pooled_gain>0).sum()),seeds_ci_above0=int((e.gain_ci_lo>0).sum()),seeds_ci_below0=int((e.gain_ci_hi<0).sum())))
a=pd.DataFrame(agg); a.to_csv(f"{out}/D00_cell_bootstrap_5seed_mean.csv",index=False)
print(r.round(2).to_string(index=False)); print(a.round(2).to_string(index=False))

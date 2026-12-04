import numpy as np, pandas as pd, sys
D=sys.argv[1]; S=sys.argv[2]; out=sys.argv[3]
sel=pd.read_csv(f"{D}/selection_manifest.csv",encoding="utf-8-sig").sort_values("object_index")
groups=np.sort(sel.group_id.unique()); Wg=np.load(f"{D}/bootstrap_group_weights.npy").astype(float)
W=Wg[:,np.searchsorted(groups,sel.group_id.to_numpy())]; oid=sel.object_id.to_numpy()
X=pd.read_csv(f"{S}/rescored_object_SSE.csv.gz")
X["arm"]=X.model.map({"G0":"G0","G5-noRef":"noRef","G5":"G5"}); X.loc[(X.arm=="G5")&(X.ref_input=="clean"),"arm"]="G5cleanRef"
X["pair"]=X.scenario+"_t"+X.training_seed.astype(str)
def mats(g,arm,stat):
    h=g[g.arm==arm]; m=h.pivot_table(index="object_id",columns="pair",values=stat,aggfunc="sum").reindex(oid); return m
rows=[]
for (nz,tg,tr,sup,reg),g in X.groupby(["noise_pct","target","truth","support","damage_regime"]):
    arms={a:(mats(g,a,"SSE"),mats(g,a,"n")) for a in g.arm.unique()}
    pairs=sorted(g.pair.unique())
    for comp,c,t in [("G5_vs_noRef","noRef","G5"),("noRef_vs_G0","G0","noRef"),("G5_vs_G0","G0","G5"),("G5cleanRef_vs_noRef","noRef","G5cleanRef"),("G5cleanRef_vs_G5","G5","G5cleanRef")]:
        if c not in arms or t not in arms: continue
        Sc,Nc=arms[c][0][pairs].to_numpy(),arms[c][1][pairs].to_numpy(); St,Nt=arms[t][0][pairs].to_numpy(),arms[t][1][pairs].to_numpy()
        assert np.array_equal(np.nan_to_num(Nc),np.nan_to_num(Nt))
        ok=np.isfinite(Nc)&(Nc>0); Mc=np.where(ok,Sc/np.where(ok,Nc,1),0); Mt=np.where(ok,St/np.where(ok,Nt,1),0)
        def oe(w):  # object-equal RMSE per run -> gain per run -> mean over pairs
            ww=w[...,None]*ok; rc=np.sqrt((ww*Mc).sum(-2)/ww.sum(-2)); rt=np.sqrt((ww*Mt).sum(-2)/ww.sum(-2)); return 100*(rc-rt)/rc
        def pooled(w):
            ww=w[...,None]*ok; rc=np.sqrt((ww*np.nan_to_num(Sc)).sum(-2)/(ww*np.nan_to_num(Nc)).sum(-2)); rt=np.sqrt((ww*np.nan_to_num(St)).sum(-2)/(ww*np.nan_to_num(Nt)).sum(-2)); return 100*(rc-rt)/rc
        for wname,fn in [("object_equal",oe),("pooled",pooled)]:
            est=fn(np.ones(len(oid))); bs=np.nanmean(fn(W),-1)
            rows.append(dict(noise_pct=nz,target=tg,truth=tr,support=sup,damage_regime=reg,comparison=comp,weighting=wname,objects=int(ok.any(1).sum()),records=int(np.nansum(Nc[:,0])),
                 gain_mean=np.nanmean(est),gain_sd=np.nanstd(est,ddof=1),positive_runs=int((est>0).sum()),runs=int(np.isfinite(est).sum()),ci_lo=np.nanpercentile(bs,2.5),ci_hi=np.nanpercentile(bs,97.5)))
R=pd.DataFrame(rows); R.to_csv(f"{out}/Independent_rescored_contrasts.csv",index=False)
A=R[(R.weighting=="object_equal")&(R.damage_regime=="all")]
print("== 4-grid (object-equal), G5 vs noRef"); print(A[(A.comparison=="G5_vs_noRef")&(A.support.isin(["visible","full_grid"]))].pivot_table(index=["noise_pct","target"],columns=["truth","support"],values="gain_mean").round(2))
print("== clean-ref ablation (visible noisy truth)"); print(A[(A.truth=="noisy")&(A.support=="visible")&A.comparison.isin(["G5_vs_noRef","G5cleanRef_vs_noRef","G5cleanRef_vs_G5"])][["noise_pct","target","comparison","gain_mean","gain_sd","positive_runs","ci_lo","ci_hi"]].round(2).to_string(index=False))
print("== Damage regime, G5 vs noRef (visible)"); print(R[(R.target=="Damage")&(R.weighting=="object_equal")&(R.support=="visible")&(R.comparison=="G5_vs_noRef")][["noise_pct","truth","damage_regime","objects","records","gain_mean","positive_runs","ci_lo","ci_hi"]].round(2).to_string(index=False))

import pandas as pd, numpy as np, sys
D=sys.argv[1]; out=sys.argv[2]
sel=pd.read_csv(f"{D}/selection_manifest.csv",encoding="utf-8-sig").sort_values("object_index")
groups=np.sort(sel.group_id.unique()); Wg=np.load(f"{D}/bootstrap_group_weights.npy").astype(float)
W=Wg[:,np.searchsorted(groups,sel.group_id.to_numpy())]   # 1000 x 270, objects ordered by object_index
oid=sel.object_id.to_numpy()
d=pd.read_csv(f"{D}/object_error_summaries.csv",encoding="utf-8-sig")
a=d[(d.support=="visible")&(d.horizon.astype(str)=="all")].copy(); a["mse"]=a.SSE/a.n
a["model"]=a.model.replace({"G5-noRef":"noRef"}); a["pair"]=a.scenario+"_t"+a.training_seed.astype(str)
def q(x): x=x[np.isfinite(x)]; return np.percentile(x,2.5),np.percentile(x,97.5),len(x)
rows=[]
for (nz,t),g in a.groupby(["noise_pct","target"]):
    M={m:g[g.model==m].pivot(index="object_id",columns="pair",values="mse").reindex(oid) for m in ["G0","noRef","G5"]}
    pairs=M["G5"].columns
    for comp,c,te in [("G5_vs_noRef","noRef","G5"),("noRef_vs_G0","G0","noRef"),("G5_vs_G0","G0","G5")]:
        C=M[c][pairs].to_numpy(); T=M[te][pairs].to_numpy()       # 270 x 9
        # (a) object-equal run gain, mean over 9 (reproduces archived estimand)
        def oe(w): rc=np.sqrt(w@C/w.sum()); rt=np.sqrt(w@T/w.sum()); return (100*(rc-rt)/rc).mean(-1)
        est=oe(np.ones(270)); bs=np.array([oe(W[k]) for k in range(1000)])
        # (b) object-level 9-run counts and mean-MSE gains
        npos=(np.sqrt(T)<np.sqrt(C)).sum(1); gm=100*(np.sqrt(C.mean(1))-np.sqrt(T.mean(1)))/np.sqrt(C.mean(1))
        stats={"share_9of9":(npos==9).astype(float),"share_0of9":(npos==0).astype(float),"share_meanMSE_gain_pos":(gm>0).astype(float)}
        rows.append(dict(noise_pct=nz,target=t,comparison=comp,estimand="object_equal_gain_mean9",estimate=est,ci_lo=q(bs)[0],ci_hi=q(bs)[1],valid=q(bs)[2]))
        for k,v in stats.items():
            e=100*v.mean(); b=100*(W@v)/W.sum(1); rows.append(dict(noise_pct=nz,target=t,comparison=comp,estimand=k,estimate=e,ci_lo=q(b)[0],ci_hi=q(b)[1],valid=q(b)[2]))
        # weighted median of object mean-MSE gains
        def wmed(w):
            o=np.argsort(gm); cw=np.cumsum(w[o]); return gm[o][np.searchsorted(cw,cw[-1]/2)]
        b=np.array([wmed(W[k]) for k in range(1000)]); rows.append(dict(noise_pct=nz,target=t,comparison=comp,estimand="median_object_gain_meanMSE",estimate=np.median(gm),ci_lo=q(b)[0],ci_hi=q(b)[1],valid=q(b)[2]))
r=pd.DataFrame(rows); r.to_csv(f"{out}/Independent_group_bootstrap.csv",index=False)
arch=pd.read_csv(f"{D}/bootstrap_intervals.csv",encoding="utf-8-sig")
arch=arch[(arch.horizon.astype(str)=="all")&(arch.dimension=="overall")&(arch.weighting=="object_equal")][["noise_pct","target","estimate_gain_pct","ci_low_pct","ci_high_pct"]]
chk=r[(r.comparison=="G5_vs_noRef")&(r.estimand=="object_equal_gain_mean9")].merge(arch,on=["noise_pct","target"])
chk["diff"]=abs(chk.estimate-chk.estimate_gain_pct)+abs(chk.ci_lo-chk.ci_low_pct)+abs(chk.ci_hi-chk.ci_high_pct)
print(chk[["noise_pct","target","estimate","ci_lo","ci_hi","diff"]].round(6).to_string(index=False))
print(r[r.comparison=="G5_vs_noRef"].round(2).to_string(index=False))

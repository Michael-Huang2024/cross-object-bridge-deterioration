import pandas as pd, numpy as np, sys
src=sys.argv[1]; out=sys.argv[2]
d=pd.read_csv(src,encoding="utf-8-sig")
d=d[(d.support=="visible")&(d.horizon.astype(str)=="all")].copy()
d["mse"]=d.SSE/d.n
d["model"]=d.model.replace({"G5-noRef":"noRef"})
d["pair"]=d.scenario+"_t"+d.training_seed.astype(str)
w=d.pivot_table(index=["noise_pct","pair","object_id","group_id","age_type","interval","target"],columns="model",values="mse").reset_index()
w["n"]=d[d.model=="G5"].set_index(["noise_pct","pair","object_id","target"]).n.reindex(w.set_index(["noise_pct","pair","object_id","target"]).index).values
def gain(c,t): 
    rc,rt=np.sqrt(w[c]),np.sqrt(w[t]); g=100*(rc-rt)/rc; return g.where(rc>0)
w["g_G5_noRef"]=gain("noRef","G5"); w["g_G5_G0"]=gain("G0","G5"); w["g_noRef_G0"]=gain("G0","noRef")
w.to_csv(f"{out}/Independent_object_run_pairs.csv",index=False)
rows=[];objs=[]
for (nz,tg),g in w.groupby(["noise_pct","target"]):
    for comp,c,t in [("G5_vs_noRef","noRef","G5"),("G5_vs_G0","G0","G5"),("noRef_vs_G0","G0","noRef")]:
        col="g_"+comp.replace("_vs_","_")
        pos=g.assign(p=(g[col]>0)).groupby("object_id").agg(npos=("p","sum"),nruns=(col,"count"),nna=(col,lambda s:s.isna().sum()))
        m=g.groupby("object_id")[[c,t]].mean(); gm=100*(np.sqrt(m[c])-np.sqrt(m[t]))/np.sqrt(m[c])
        med=g.groupby("object_id")[col].median()
        o=pos.join(gm.rename("gain_meanMSE")).join(med.rename("gain_median_run")); o["noise_pct"]=nz;o["target"]=tg;o["comparison"]=comp; objs.append(o.reset_index())
        N=len(pos)
        rows.append(dict(noise_pct=nz,target=tg,comparison=comp,objects=N,runs_per_object_min=int(pos.nruns.min()),runs_per_object_max=int(pos.nruns.max()),NA_object_runs=int(pos.nna.sum()),
            good_9of9=int((pos.npos==9).sum()),mixed=int(((pos.npos>0)&(pos.npos<9)).sum()),poor_0of9=int((pos.npos==0).sum()),
            share_meanMSE_gain_pos=round((gm>0).mean()*100,1),median_meanMSE_gain=round(gm.median(),2)))
pd.DataFrame(rows).to_csv(f"{out}/Independent_object_class_summary.csv",index=False)
pd.concat(objs).to_csv(f"{out}/Independent_object_pairing.csv",index=False)
print(pd.DataFrame(rows).to_string())

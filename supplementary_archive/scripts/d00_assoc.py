"""D00 object-level diagnostics (exploratory under analysis plan v1.1, Sections B-C):
(1) training-population and reference-object similarity per test object (observable configuration + age coverage only);
(2) observation descriptors; (3) Spearman association with the object-level Matched - target-history-only gain,
    per seed with 2,000 paired cell-bootstrap replicates; (4) Damage regime stratification using latent Damage
    (diagnostic grouping only, never a model input)."""
import numpy as np, pandas as pd, sys
from scipy.stats import spearmanr, rankdata
B=sys.argv[1]; P=sys.argv[2]; out=sys.argv[3]; R=2000
SEEDS=[613,827,1031,1217,1459]; T=["Csurf","Crebar","Damage"]; VI={"Csurf":2,"Crebar":3,"Damage":4}
rng=np.random.default_rng(20261115)
pairs=pd.read_csv(f"{P}/D00_5seed_per_object_pairs.csv")
feat_rows=[]; assoc=[]; regime=[]
for s in SEEDS:
    op=pd.read_csv(f"{B}/incomplete_dataset_build/20261004_192231_ET/seed_{s}/visible/object_plans.csv")
    fm=np.load(f"{B}/incomplete_dataset_build/20261004_192231_ET/seed_{s}/visible/frozen_masks.npz")
    ms=np.load(f"{B}/extended_monthly_source/20261004_184616_ET/seed_{s}/monthly_source.npz")
    op=op.set_index("original_object_id")
    tr=op[(op.partition=="train")&(op.kind==1)]          # supervised training objects (B, training cells)
    te=op[(op.partition=="test")&(op.kind==1)]
    iqr=np.subtract(*np.percentile(tr.CoverThickness,[75,25]))
    def dist(a,b):  # mixed-type: scaled cover + material mismatch + age-band mismatch (record_start)
        return np.abs(a.CoverThickness-b.CoverThickness.values)/iqr+(a.MaterialClass!=b.MaterialClass.values)+(a.record_start!=b.record_start.values)
    def dist_cfg(a,b):
        return np.abs(a.CoverThickness-b.CoverThickness.values)/iqr+(a.MaterialClass!=b.MaterialClass.values)
    # rho: median leave-one-cell-out NN distance among training objects
    nn=[np.min(dist(r,tr[tr.cell!=r.cell])) for _,r in tr.iterrows()]; rho=float(np.median(nn))
    Aobj=op[op.kind==0]
    pos={o:i for i,o in enumerate(fm["original_object_id"])}
    obs=fm["final_observed"]
    for oid,r in te.iterrows():
        d=dist(r,tr); refs=Aobj[Aobj.cell==r.cell]
        i=pos[oid]; rng_=slice(int(r.record_start)-1,int(r.record_end))
        feat_rows.append(dict(seed=s,object_id=oid,cell=r.cell,d_train=float(d.min()),d_train_cfg=float(dist_cfg(r,tr).min()),
            N_rho=int((d<=rho).sum()),rho=rho,d_ref=float(np.median(dist_cfg(r,refs))),
            visible_obs=int(obs[i,rng_,:].sum()),measured_count=int(r.measured_count),interval=int(r.interval),
            block_months=int(r.block_months),point_probability=float(r.point_probability),record_start=int(r.record_start)))
    F=pd.DataFrame([f for f in feat_rows if f["seed"]==s])
    # ---- associations (complete and visible support)
    for t in T:
        for sup in ["complete","visible"]:
            g=pairs[(pairs.seed==s)&(pairs.target==t)&(pairs.support==sup)][["seed","object_id","cell","gain_pct","target_measured"]].merge(F,on=["seed","object_id","cell"])
            g=g[np.isfinite(g.gain_pct)]
            g["target_measured"]=g.target_measured.astype(int) if "target_measured" in g else 0
            cells=np.unique(g.cell); C=len(cells); ci=np.searchsorted(cells,g.cell.values)
            draws=[np.concatenate([np.where(ci==k)[0] for k in rng.integers(0,C,C)]) for _ in range(R)]
            for v in ["d_train","d_train_cfg","N_rho","d_ref","visible_obs","measured_count","target_measured","interval","block_months","point_probability","record_start"]:
                x=g[v].values.astype(float); y=g.gain_pct.values
                if np.unique(x).size<2: continue
                est=spearmanr(x,y).statistic
                bs=np.array([spearmanr(x[ix],y[ix]).statistic if np.unique(x[ix]).size>1 else np.nan for ix in draws])
                assoc.append(dict(seed=s,target=t,support=sup,variable=v,objects=len(g),spearman=est,ci_lo=np.nanpercentile(bs,2.5),ci_hi=np.nanpercentile(bs,97.5)))
    # ---- Damage regime (latent Damage at target time; diagnostic only)
    a=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_self_only_predictions.npz")
    b=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_matched_basket_predictions.npz")
    posm={o:i for i,o in enumerate(ms["original_object_id"])}; ixm=np.array([posm[o] for o in a["object_id"]]); ixf=np.array([pos[o] for o in a["object_id"]])
    tt=np.stack([a["forecast_origin"]+h for h in a["horizon"]],1)
    lat=ms["latent"][ixm[:,None],tt,4]; y=a["truth"][:,:,2]
    es=(a["prediction"][:,:,2]-y)**2; em=(b["prediction"][:,:,2]-y)**2
    esc=(a["prediction"][:,:,2]-lat)**2; emc=(b["prediction"][:,:,2]-lat)**2
    vis=np.stack([fm["final_observed"][ixf,a["forecast_origin"]+h,4] for h in a["horizon"]],1)
    reg=np.where(lat<=0,"pre-initiation",np.where(lat<0.99,"active","near-saturation"))
    cells=np.unique(a["cell"]); ci=np.searchsorted(cells,a["cell"]); C=len(cells)
    W=np.stack([np.bincount(rng.integers(0,C,C),minlength=C) for _ in range(R)]).astype(float)
    for sup,M in [("complete",np.ones_like(vis)),("visible",vis)]:
        for rg in ["pre-initiation","active","near-saturation"]:
            for tgt,(S_,M_) in [("noisy",(es,em)),("clean",(esc,emc))]:
                K=M&(reg==rg); n=int(K.sum())
                if n==0: regime.append(dict(seed=s,support=sup,regime=rg,target_type=tgt,records=0)); continue
                Ss=np.bincount(ci,(S_*K).sum(1),C); Sm=np.bincount(ci,(M_*K).sum(1),C); N=np.bincount(ci,K.sum(1),C)
                def gain(w):
                    with np.errstate(invalid="ignore",divide="ignore"):
                        rs=np.sqrt((w@Ss)/(w@N)); rm=np.sqrt((w@Sm)/(w@N)); return 100*(rs-rm)/rs
                bs=gain(W)
                regime.append(dict(seed=s,support=sup,regime=rg,target_type=tgt,records=n,objects=len(np.unique(a["object_id"][K.any(1)])),
                    RMSE_self=float(np.sqrt(S_[K].mean())),RMSE_matched=float(np.sqrt(M_[K].mean())),gain_pct=float(gain(np.ones(C))),
                    ci_lo=float(np.nanpercentile(bs,2.5)),ci_hi=float(np.nanpercentile(bs,97.5))))
pd.DataFrame(feat_rows).to_csv(f"{out}/D00_object_similarity_features.csv",index=False)
A=pd.DataFrame(assoc); A.to_csv(f"{out}/D00_object_gain_associations_by_seed.csv",index=False)
S=A.groupby(["target","support","variable"]).agg(mean_rho=("spearman","mean"),min_rho=("spearman","min"),max_rho=("spearman","max"),
    seeds_pos=("spearman",lambda x:int((x>0).sum())),ci_above0=("ci_lo",lambda x:int((x>0).sum())),ci_below0=("ci_hi",lambda x:int((x<0).sum())),objects=("objects","sum")).reset_index()
S.to_csv(f"{out}/D00_object_gain_associations_summary.csv",index=False)
G=pd.DataFrame(regime); G.to_csv(f"{out}/D00_damage_regime_by_seed.csv",index=False)
GS=G[G.records>0].groupby(["support","regime","target_type"]).agg(seeds=("gain_pct","size"),records=("records","sum"),mean_gain=("gain_pct","mean"),sd=("gain_pct","std"),
    pos_seeds=("gain_pct",lambda x:int((x>0).sum())),ci_above0=("ci_lo",lambda x:int((x>0).sum())),ci_below0=("ci_hi",lambda x:int((x<0).sum()))).reset_index()
GS.to_csv(f"{out}/D00_damage_regime_summary.csv",index=False)
pd.set_option("display.width",250)
print(S[S.support=="complete"].round(3).to_string(index=False)); print(S[S.support=="visible"].round(3).to_string(index=False)); print(GS.round(2).to_string(index=False))

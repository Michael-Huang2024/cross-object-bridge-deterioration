import numpy as np, pandas as pd, sys
from scipy.stats import spearmanr
D=sys.argv[1]; S=sys.argv[2]; P=sys.argv[3]; out=sys.argv[4]
sel=pd.read_csv(f"{D}/selection_manifest.csv",encoding="utf-8-sig").sort_values("object_index")
groups=np.sort(sel.group_id.unique()); Wg=np.load(f"{D}/bootstrap_group_weights.npy").astype(int)
W=Wg[:,np.searchsorted(groups,sel.group_id.to_numpy())]; oid=sel.object_id.to_numpy()
sim=pd.read_csv(f"{S}/Training_and_reference_similarity_object_level.csv")
desc=pd.read_csv(f"{D}/input_descriptors.csv",encoding="utf-8-sig")[["object_id","own_visible_scalar_density","own_target_scalar_density"]]
gain=pd.read_csv(f"{P}/Independent_object_pairing.csv"); gain=gain[gain.comparison=="G5_vs_noRef"]
primary=["d_train_hist","d_ref_median"]; explor=["d_train_cfg","N_rho_hist","N_rho_cfg","d_ref_min","ref_mean_count","ref_median_staleness","own_visible_scalar_density"]
rows=[]
for (nz,t),g in gain.groupby(["noise_pct","target"]):
    x=g.drop(columns=["noise_pct"]).set_index("object_id").reindex(oid).join(sim[sim.noise_pct==nz].drop(columns=["noise_pct","group_id"]).set_index("object_id")).join(desc.set_index("object_id"))
    y=x.gain_meanMSE.to_numpy()
    for var in primary+explor:
        z=x[var].to_numpy(); ok=np.isfinite(y)&np.isfinite(z)
        r=spearmanr(z[ok],y[ok]).statistic
        bs=[]
        for k in range(1000):
            w=W[k]*ok; idx=np.repeat(np.arange(len(oid)),w)
            if len(np.unique(z[idx]))>2: bs.append(spearmanr(z[idx],y[idx]).statistic)
        bs=np.array(bs)
        rows.append(dict(noise_pct=nz,target=t,variable=var,family="primary" if var in primary else "exploratory",n_objects=int(ok.sum()),spearman=r,ci_lo=np.percentile(bs,2.5),ci_hi=np.percentile(bs,97.5),valid_boot=len(bs)))
R=pd.DataFrame(rows); R.to_csv(f"{out}/Similarity_gain_spearman_group_bootstrap.csv",index=False)
print(R.round(3).to_string(index=False))

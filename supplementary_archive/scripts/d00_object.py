import numpy as np, pandas as pd, sys
B=sys.argv[1]; out=sys.argv[2]
SEEDS=[613,827,1031,1217,1459]; T=["Csurf","Crebar","Damage"]; VI={"Csurf":2,"Crebar":3,"Damage":4}
rows=[]; seedrows=[]
for s in SEEDS:
    P={m:np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_{m}_predictions.npz") for m in ["self_only","matched_basket"]}
    tr=np.load(f"{B}/incomplete_dataset_build/20261004_192231_ET/isolated_evaluation/seed_{s}/test_truth.npz")
    fm=np.load(f"{B}/incomplete_dataset_build/20261004_192231_ET/seed_{s}/visible/frozen_masks.npz")
    a,b=P["self_only"],P["matched_basket"]
    for k in ["object_id","forecast_origin","window_id"]: assert np.array_equal(a[k],b[k]) and np.array_equal(a[k],tr[k])
    assert np.array_equal(a["truth"],tr["y_true"]) and np.array_equal(b["truth"],tr["y_true"])
    hz=a["horizon"]; assert list(a["target"])==T
    oid=a["object_id"]; org=a["forecast_origin"]; cell=a["cell"]
    pos={o:i for i,o in enumerate(fm["original_object_id"])}; ix=np.array([pos[o] for o in oid])
    y=tr["y_true"]
    for j,t in enumerate(T):
        vis=np.stack([fm["final_observed"][ix,org+h,VI[t]] for h in hz],1)  # target time = origin + h (0-based)
        for sup,M in [("complete",np.ones_like(vis)),("visible",vis)]:
            es=(a["prediction"][:,:,j]-y[:,:,j])**2; em=(b["prediction"][:,:,j]-y[:,:,j])**2
            # seed level pooled
            n=M.sum(); rs=np.sqrt(es[M].mean()) if n else np.nan; rm=np.sqrt(em[M].mean()) if n else np.nan
            seedrows.append(dict(seed=s,target=t,support=sup,records=int(n),objects=len(np.unique(oid[M.any(1)])),RMSE_self=rs,RMSE_matched=rm,gain_pct=100*(rs-rm)/rs))
            df=pd.DataFrame(dict(o=np.repeat(oid,3),c=np.repeat(cell,3),es=es.ravel(),em=em.ravel(),m=M.ravel()))
            df=df[df.m]
            g=df.groupby(["o","c"]).agg(n=("es","size"),mse_s=("es","mean"),mse_m=("em","mean")).reset_index()
            g["RMSE_self"]=np.sqrt(g.mse_s); g["RMSE_matched"]=np.sqrt(g.mse_m); g["dRMSE"]=g.RMSE_self-g.RMSE_matched
            g["gain_pct"]=np.where(g.RMSE_self>0,100*g.dRMSE/g.RMSE_self,np.nan)
            g["seed"]=s;g["target"]=t;g["support"]=sup
            rows.append(g.rename(columns={"o":"object_id","c":"cell"})[["seed","cell","object_id","target","support","n","RMSE_self","RMSE_matched","dRMSE","gain_pct"]])
obj=pd.concat(rows); sd=pd.DataFrame(seedrows)
obj.to_csv(f"{out}/D00_5seed_per_object_pairs.csv",index=False); sd.to_csv(f"{out}/D00_5seed_target_support_summary.csv",index=False)
print(sd.groupby(["target","support"]).gain_pct.agg(["mean","std",lambda x:(x>0).sum()]).round(2))

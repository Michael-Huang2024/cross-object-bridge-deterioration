import numpy as np, pandas as pd, sys
B=sys.argv[1]; out=sys.argv[2]; SEEDS=[613,827,1031,1217,1459]; T=["Csurf","Crebar","Damage"]; VI={"Csurf":2,"Crebar":3,"Damage":4}
rows=[]; chk=[]
for s in SEEDS:
    a=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_self_only_predictions.npz"); b=np.load(f"{B}/tft_formal_gpu/20261004_200259_ET/evaluation/seed_{s}_matched_basket_predictions.npz")
    fm=np.load(f"{B}/incomplete_dataset_build/20261004_192231_ET/seed_{s}/visible/frozen_masks.npz"); ms=np.load(f"{B}/extended_monthly_source/20261004_184616_ET/seed_{s}/monthly_source.npz")
    pos={o:i for i,o in enumerate(ms["original_object_id"])}; ix=np.array([pos[o] for o in a["object_id"]])
    posf={o:i for i,o in enumerate(fm["original_object_id"])}; ixf=np.array([posf[o] for o in a["object_id"]])
    for j,t in enumerate(T):
        tt=np.stack([a["forecast_origin"]+h for h in a["horizon"]],1)
        noisy=ms["noisy"][ix[:,None],tt,VI[t]]; lat=ms["latent"][ix[:,None],tt,VI[t]]
        chk.append(dict(seed=s,target=t,noisy_equals_archived_truth=bool(np.array_equal(noisy,a["truth"][:,:,j])),max_abs=float(np.abs(noisy-a["truth"][:,:,j]).max())))
        vis=np.stack([fm["final_observed"][ixf,a["forecast_origin"]+h,VI[t]] for h in a["horizon"]],1)
        for tgt,Y in [("noisy",noisy),("clean",lat)]:
            for sup,M in [("complete",np.ones_like(vis)),("visible",vis)]:
                es=((a["prediction"][:,:,j]-Y)**2)[M]; em=((b["prediction"][:,:,j]-Y)**2)[M]
                rs,rm=np.sqrt(es.mean()),np.sqrt(em.mean())
                rows.append(dict(seed=s,target=t,target_type=tgt,support=sup,records=int(M.sum()),RMSE_self=rs,RMSE_matched=rm,gain_pct=100*(rs-rm)/rs))
r=pd.DataFrame(rows); r.to_csv(f"{out}/D00_evaluation_2x2_by_seed.csv",index=False); pd.DataFrame(chk).to_csv(f"{out}/D00_truth_alignment_check.csv",index=False)
print(pd.DataFrame(chk).noisy_equals_archived_truth.all())
s=r.groupby(["target","target_type","support"]).agg(mean_gain=("gain_pct","mean"),sd=("gain_pct","std"),positive_seeds=("gain_pct",lambda x:int((x>0).sum())),records=("records","sum")).reset_index()
s.to_csv(f"{out}/D00_evaluation_2x2_summary.csv",index=False); print(s.round(2).to_string(index=False))

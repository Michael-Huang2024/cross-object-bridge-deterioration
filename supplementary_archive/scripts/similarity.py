"""Pre-specified similarity measures (analysis plan v1.1). Diagnostic only: uses observable configuration and
pre-origin VISIBLE values; no latent states, no future labels, no outcome-based tuning."""
import numpy as np, pandas as pd, json, sys
from pathlib import Path
U=Path(sys.argv[1]); R=Path(sys.argv[2]); OUT=Path(sys.argv[3]); OUT.mkdir(exist_ok=True,parents=True)
D=U/'paper2_independent_evaluation_20261015_2335'; F=U/'outputs/formal_matrix_20261014_0813'; PR=U/'outputs/original_scheme_horizon_noise_20261012/review_data'
HS=np.array([6,12,24])
v=dict(np.load(PR/'visible.npz')); latent=np.load(PR/'latent.npz')['latent']
man=pd.read_csv(D/'checkpoint_manifest.csv',encoding='utf-8-sig'); seeds=man.groupby('scenario').noise_seed.first().to_dict()
# --- training-population observations, regenerated exactly as prepare.py / prepare_remaining.py
active=v['partition']!='test'; mask=v['mask']
U5=np.full((500,720,5),np.nan)
for i in np.flatnonzero(active): U5[i]=np.random.default_rng(np.random.SeedSequence([20261012,319,int(i)])).uniform(-1,1,(720,5))
fixed=np.where(mask,latent*(1+.05*U5),np.nan)
def observation(sd,seed):
    r=fixed.copy()
    for i in np.flatnonzero(active):
        z=np.random.default_rng(np.random.SeedSequence([seed,int(i)])).normal(size=(720,2))
        r[i,:,2:4]=np.where(mask[i,:,2:4],np.maximum(latent[i,:,2:4]*(1+sd*z),0),np.nan)
    return r
arch=np.load(F/'observations/normal07_r3/values.npy'); regen=observation(.07,seeds['normal07_r3'])
check=dict(regenerated_r3_equals_archive=bool(np.array_equal(arch,regen,equal_nan=True)))
# --- supervised training set (>=1 visible future target label), as legacy queries()
tr=np.flatnonzero(v['partition']=='train'); sup=[]
for i in tr:
    oo=np.arange(max(59,v['start'][i]-1),v['end'][i]-24)
    if len(oo) and mask[i,oo[:,None]+HS,2:].any(): sup.append(i)
sup=np.array(sup); check['supervised_training_objects']=int(len(sup)); check['training_groups']=int(len(np.unique(v['cell'][sup])))
json.dump(check,open(OUT/'similarity_checks.json','w'),indent=1); print(check)
# --- configuration distance (cover scaled by training IQR; material mismatch 0/1; environment constant -> dropped)
cfg_tr=v['configuration'][sup]; iqr=np.subtract(*np.percentile(cfg_tr[:,1],[75,25]))
assert np.all(cfg_tr[:,0]==0)
def dcfg(c_a,c_b): return np.sqrt(((c_a[:,None,1]-c_b[None,:,1])/iqr)**2+(c_a[:,None,2]!=c_b[None,:,2]).astype(float))
# --- windowed visible means (60-month window ending at origin), standardized with the scenario's training stats
def wmeans(vals,stats):
    sc=np.array(stats['channels']); z=(vals-sc[:,0])/sc[:,1]; ok=np.isfinite(z); z=np.where(ok,z,0)
    cs=np.concatenate([np.zeros((z.shape[0],1,5)),np.cumsum(z,1)],1); cn=np.concatenate([np.zeros((z.shape[0],1,5)),np.cumsum(ok,1)],1)
    o=np.arange(720); lo=np.maximum(o-59,0); s=cs[:,o+1]-cs[:,lo]; n=cn[:,o+1]-cn[:,lo]
    with np.errstate(invalid='ignore'): return np.where(n>0,s/np.maximum(n,1),np.nan)  # [obj,720,5]
def dhist(Wq,Wk):  # Wq [q,5], Wk [q,K,5] -> RMS over jointly finite channels
    d=(Wq[:,None,:]-Wk)**2; ok=np.isfinite(d); n=ok.sum(-1)
    with np.errstate(invalid='ignore'): return np.where(n>0,np.sqrt(np.where(ok,d,0).sum(-1)/np.maximum(n,1)),np.nan)
# rho: training-internal leave-one-group-out NN distances (config-only; and config+history on annual origins)
dc_tt=dcfg(cfg_tr,cfg_tr); same=v['cell'][sup][:,None]==v['cell'][sup][None,:]
rho_cfg=float(np.median(np.where(same,np.inf,dc_tt).min(1)))
rows=[]; rho_hist={}
q=pd.read_csv(D/'query_manifest.csv',encoding='utf-8-sig')
for sc in sorted(seeds):
    nz=int(sc[6:8]); stats=json.load(open(F/f'statistics/{sc}.json',encoding='utf-8-sig'))
    vals=observation(nz/100,seeds[sc]); Wtr=wmeans(vals[sup],stats)
    # rho for combined distance from training objects at annual origins, leave-one-group-out
    d_all=[]
    for o in range(59,720,12):
        h=dhist(Wtr[:,o],np.broadcast_to(Wtr[None,:,o],(len(sup),len(sup),5))); tot=np.sqrt(dc_tt**2+h**2); tot=np.where(same|np.isnan(h),np.inf,tot)
        m=tot.min(1); d_all.extend(m[np.isfinite(m)])
    rho_hist[sc]=float(np.median(d_all))
    for block in range(13):
        S=D/f'source/block_{block:02d}'; cfg_b=np.load(S/'configuration.npy')
        for ch in [c for c in json.load(open(D/'chunks.json',encoding='utf-8-sig')) if c['block_id']==block]:
            c=R/sc/f"chunk_{ch['chunk_id']:03d}"; ii=np.load(c/'local_id.npy').astype(int); oo=np.load(c/'origin.npy').astype(int)
            so=np.load(c/'source_object.npy'); st=np.load(c/'source_time.npy'); counts=np.load(c/'counts.npy'); refn=np.load(c/'reference_noisy.npy')
            enc=np.load(c/'encoder.npy',mmap_mode='r')
            # target window means from the model's own encoder: visible standardized values carried within window -> recompute directly from source
            # (use rebuilt visible values of the independent block for this scenario)
            if 'Vb' not in locals() or Vb_key!=(sc,block):
                rep=int(sc[-1]); lat=np.load(S/'latent.npy'); m=np.load(S/'mask.npy')
                ROOT_ENTROPY=0x8dc7d2f1e90a4b7c8295233520261015
                rg=lambda *k: np.random.default_rng(np.random.SeedSequence(ROOT_ENTROPY,spawn_key=tuple(map(int,k))))
                uni=np.stack([rg(3,block,i).uniform(-1,1,(720,5)) for i in range(500)]); fx=lat*(1+.05*uni)
                z=np.stack([rg(4,rep,block,i).normal(size=(720,2)) for i in range(500)]); fx[:,:,2:4]=np.maximum(lat[:,:,2:4]*(1+nz/100*z),0)
                Wb=wmeans(np.where(m,fx,np.nan),stats); Vb_key=(sc,block)
            Wq=Wb[ii,oo]; Wk=Wtr[:,oo].transpose(1,0,2)
            dh=dhist(Wq,Wk); dcf=dcfg(cfg_b[ii],cfg_tr); dtot=np.sqrt(dcf**2+dh**2)
            # reference objects actually used at this origin (any channel)
            dref_min=np.full(len(ii),np.nan); dref_med=np.full(len(ii),np.nan)
            for k in range(len(ii)):
                refs=np.unique(so[k][so[k]>=0])
                if len(refs)==0: continue
                dr=np.sqrt(dcfg(cfg_b[[ii[k]]],cfg_b[refs])[0]**2+np.nan_to_num(dhist(Wq[[k]],Wb[refs,oo[k]][None])[0],nan=np.nan)**2)
                dref_min[k]=np.nanmin(dr) if np.isfinite(dr).any() else np.nan; dref_med[k]=np.nanmedian(dr) if np.isfinite(dr).any() else np.nan
            rows.append(pd.DataFrame(dict(scenario=sc,noise_pct=nz,local_id=ii,block=block,origin=oo,query_id=np.load(c/'query_id.npy'),
                d_train_cfg=dcf.min(1),d_train_hist=np.nanmin(np.where(np.isnan(dh),np.inf,dtot),1),
                hist_defined=np.isfinite(dh).any(1),N_rho_cfg=(dcf<=rho_cfg).sum(1),N_rho_hist=(np.where(np.isnan(dh),np.inf,dtot)<=rho_hist[sc]).sum(1),
                d_ref_min=dref_min,d_ref_median=dref_med,ref_objects=np.array([len(np.unique(s_[s_>=0])) for s_ in so]),
                ref_channel_coverage=(counts>0).mean(1),ref_mean_count=counts.mean(1),ref_median_staleness=np.where(counts>0,refn[:,10:15]*60,np.nan).mean(1) if False else np.nanmean(np.where(counts>0,refn[:,10:15]*60,np.nan),1))))
        print(sc,block,flush=True)
Q=pd.concat(rows); Q['d_train_hist']=Q.d_train_hist.replace(np.inf,np.nan)
Q.to_csv(OUT/'similarity_query_level.csv.gz',index=False)
json.dump(dict(rho_cfg=rho_cfg,rho_hist=rho_hist,iqr_cover=float(iqr),**check),open(OUT/'similarity_thresholds.json','w'),indent=1)
# object level: median over origins (plan v1.1 F.3), then average over the three noise realizations within noise level
sel=pd.read_csv(D/'selection_manifest.csv',encoding='utf-8-sig')[['block_id','local_id','object_id','group_id']]
Q=Q.merge(sel,left_on=['block','local_id'],right_on=['block_id','local_id'])
cols=['d_train_cfg','d_train_hist','N_rho_cfg','N_rho_hist','d_ref_min','d_ref_median','ref_objects','ref_channel_coverage','ref_mean_count','ref_median_staleness']
O=Q.groupby(['noise_pct','scenario','object_id','group_id'])[cols].median().reset_index()
O['hist_valid_share']=Q.groupby(['noise_pct','scenario','object_id']).hist_defined.mean().values
O=O.groupby(['noise_pct','object_id','group_id'])[cols+['hist_valid_share']].mean().reset_index()
O.to_csv(OUT/'Training_and_reference_similarity_object_level.csv',index=False); print(O.describe().T.round(3))

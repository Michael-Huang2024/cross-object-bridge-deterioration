"""Step 3: case-, age-band-, cell-, Damage-stage- and object-level analyses on saved D00 predictions.
Read-only: no training, no inference, no regeneration. Scopes: full_noisy (paper main) and actual_visible (S9)."""
from common import *
from scipy.stats import spearmanr
SC2=['full_noisy','actual_visible']
def band_of(age):  # age in months 1..720
    return np.where(age<=240,'1-240',np.where(age<=480,'241-480','481-720'))
perf=[];band=[];cellrows=[];dmg=[];objrows=[];char=[];bandsup=[];donorband=[]
for seed in SEEDS:
    P={m:pred(seed,m) for m in METHODS};ref=P['self_only'];mk=masks(seed);src=source(seed);pl=plans(seed)
    sc,t=scope_mask(seed,ref,mk);obj=ref['object_id'];cell=ref['cell'];org=ref['forecast_origin'];N=len(obj)
    lat=src['latent'];fo=mk['final_observed'];part=pl.partition.values;kind=pl.kind.values
    objband=pl.record_start.map(BAND_LABEL).values
    D={m:load(B4/f'seed_{seed}/donor_provenance/test_{m}.npz') for m in METHODS[1:]}
    for m in D:assert np.array_equal(D[m]['window_id'],ref['window_id'])
    # own 60-month history density per query and channel
    win=org[:,None]-np.arange(60)[None,::-1]              # (N,60) month indices origin-59..origin
    own=fo[obj[:,None],win]                               # (N,60,5)
    own_ch_density=own.mean(axis=1)                       # (N,5)
    own_any=own.any(axis=2).mean(axis=1)
    tgt_age=t+1                                           # (N,3)
    latD=lat[obj[:,None],t,4];latC=lat[obj[:,None],t,3]
    stage=np.where(latD<=0,'S0_not_activated',np.where(latD<0.99,'S1_active_unsaturated','S2_near_saturated'))
    # ---------- training supervision ----------
    sup=load(B4/f'seed_{seed}/supervision/train.npz');si=sup['supervised_indices']
    so=sup['object_id'][si];sor=sup['forecast_origin'][si];sm=sup['target_observed_mask'][si]   # (S,3h,3t)
    st=sor[:,None]+np.array([1,2,3])
    trainB=(part=='train')&(kind==1);trainall=part=='train'
    for j,tg in enumerate(TARGETS):
        ch=TCH[tg]
        labs=set(zip(np.broadcast_to(so[:,None],st.shape)[sm[:,:,j]],st[sm[:,:,j]]))
        la=np.array([a for _,a in labs])+1
        for b in ['1-240','241-480','481-720','all']:
            keep=np.ones(len(la),bool) if b=='all' else band_of(la)==b
            agesel=np.ones(720,bool) if b=='all' else band_of(np.arange(1,721))==b
            bandsup.append(dict(seed=seed,target=tg,age_band=b,train_B_objects_assigned=int(((objband==b) if b!='all' else np.ones(500,bool))[trainB].sum()),
                train_supervised_label_slots=int(sm[:,:,j][(band_of(st+1)==b) if b!='all' else np.ones(st.shape,bool)].sum()),
                train_unique_supervised_labels=int(keep.sum()),
                train_visible_values_target_channel_all_train_objects=int(fo[trainall][:,agesel,ch].sum()),
                train_objects_with_visible_target_channel=int(fo[trainall][:,agesel,ch].any(axis=1).sum())))
    # ---------- per-scope metrics ----------
    for scope in SC2:
        for j,tg in enumerate(TARGETS):
            s=sc[scope][:,:,j];ch=TCH[tg]
            res={m:(P[m]['prediction'][:,:,j]-ref['truth'][:,:,j]) for m in METHODS}
            def met(sel):
                o={m:rmse(res[m][sel]) for m in METHODS}
                return o
            r=met(s)
            perf.append(dict(seed=seed,scope=scope,target=tg,self_RMSE=r['self_only'],matched_RMSE=r['matched_basket'],wrong_RMSE=r['wrong_basket'],
                abs_change_matched_minus_self=r['matched_basket']-r['self_only'],gain_vs_self_pct=gain(r['self_only'],r['matched_basket']),gain_vs_wrong_pct=gain(r['wrong_basket'],r['matched_basket']),
                self_MAE=float(np.mean(np.abs(res['self_only'][s]))),matched_MAE=float(np.mean(np.abs(res['matched_basket'][s]))),wrong_MAE=float(np.mean(np.abs(res['wrong_basket'][s]))),
                records=int(s.sum()),objects=len(np.unique(np.broadcast_to(obj[:,None],s.shape)[s])),cells=len(np.unique(np.broadcast_to(cell[:,None],s.shape)[s])),improved=bool(r['matched_basket']<r['self_only'])))
            # age bands (object assigned band == forecast-age band in D00 because queries stay inside the record)
            qb=objband[obj]
            for b in ['1-240','241-480','481-720']:
                sel=s&(qb==b)[:,None]
                rb=met(sel);qsel=qb==b
                cnt=D['matched_basket']['count'][qsel,ch];cw=D['wrong_basket']['count'][qsel,ch]
                band.append(dict(seed=seed,scope=scope,target=tg,age_band=b,test_objects_assigned=int(((objband==b)&(part=='test')&(kind==1)).sum()),
                    test_objects_with_records=len(np.unique(np.broadcast_to(obj[:,None],sel.shape)[sel])),records=int(sel.sum()),
                    self_RMSE=rb['self_only'],matched_RMSE=rb['matched_basket'],wrong_RMSE=rb['wrong_basket'],abs_change=rb['matched_basket']-rb['self_only'],gain_vs_self_pct=gain(rb['self_only'],rb['matched_basket']),
                    mean_own_target_density=float(own_ch_density[qsel,ch].mean()) if qsel.any() else np.nan,target_in_subset_query_frac=float(mk['variable_measured'][obj[qsel],ch].mean()) if qsel.any() else np.nan,
                    matched_target_donor_coverage=float((cnt>0).mean()) if qsel.any() else np.nan,matched_mean_target_donors=float(cnt.mean()) if qsel.any() else np.nan,
                    wrong_target_donor_coverage=float((cw>0).mean()) if qsel.any() else np.nan))
            # cells
            for c in np.unique(cell):
                sel=s&(cell==c)[:,None];rc=met(sel);qc=cell==c
                cnt=D['matched_basket']['count'][qc,ch]
                cellrows.append(dict(seed=seed,cell=int(c),scope=scope,target=tg,records=int(sel.sum()),test_objects=len(np.unique(obj[qc])),
                    self_RMSE=rc['self_only'],matched_RMSE=rc['matched_basket'],wrong_RMSE=rc['wrong_basket'],abs_change=rc['matched_basket']-rc['self_only'],gain_vs_self_pct=gain(rc['self_only'],rc['matched_basket']),
                    self_SSE=float(np.sum(res['self_only'][sel]**2)),matched_SSE=float(np.sum(res['matched_basket'][sel]**2)),
                    mean_own_target_density=float(own_ch_density[qc,ch].mean()),mean_own_any_density=float(own_any[qc].mean()),
                    target_in_subset_object_frac=float(mk['variable_measured'][np.unique(obj[qc]),ch].mean()),
                    target_donor_coverage=float((cnt>0).mean()),mean_target_donors=float(cnt.mean()),mean_donors_all_channels=float(D['matched_basket']['count'][qc].mean()),
                    median_target_staleness=float(np.median(D['matched_basket']['median_staleness_months'][qc,ch][cnt>0])) if (cnt>0).any() else np.nan,
                    frac_test_objects_band1=float((objband[np.unique(obj[qc])]=='1-240').mean()),
                    damage_unsaturated_record_frac=float((stage[qc]!='S2_near_saturated').mean())))
            # damage stages
            if tg=='Damage':
                for stg in ['S0_not_activated','S1_active_unsaturated','S2_near_saturated']:
                    sel=s&(stage==stg);rs=met(sel)
                    dmg.append(dict(seed=seed,scope=scope,stage=stg,records=int(sel.sum()),record_frac=float(sel.sum()/s.sum()),self_RMSE=rs['self_only'],matched_RMSE=rs['matched_basket'],gain_vs_self_pct=gain(rs['self_only'],rs['matched_basket']),
                        self_SSE=float(np.sum(res['self_only'][sel]**2)),matched_SSE=float(np.sum(res['matched_basket'][sel]**2)),delta_SSE_matched_minus_self=float(np.sum(res['matched_basket'][sel]**2)-np.sum(res['self_only'][sel]**2))))
    # ---------- objects (complete grid + visible) ----------
    for j,tg in enumerate(TARGETS):
        ch=TCH[tg];rs=P['self_only']['prediction'][:,:,j]-ref['truth'][:,:,j];rm=P['matched_basket']['prediction'][:,:,j]-ref['truth'][:,:,j]
        vis=sc['actual_visible'][:,:,j];tot_dsse=np.sum(rm**2)-np.sum(rs**2)
        for o in np.unique(obj):
            q=obj==o;pr=pl.iloc[o]
            vsel=vis[q];cnt=D['matched_basket']['count'][q,ch]
            objrows.append(dict(seed=seed,object_id=int(o),cell=int(pr.cell),target=tg,age_band=objband[o],interval=int(pr.interval),point_probability=float(pr.point_probability),block_deleted=bool(pr.block_start>=0),
                measured_variables=pr.measured_variables,target_in_subset=bool(mk['variable_measured'][o,ch]),queries=int(q.sum()),
                self_RMSE=rmse(rs[q]),matched_RMSE=rmse(rm[q]),abs_change=rmse(rm[q])-rmse(rs[q]),gain_vs_self_pct=gain(rmse(rs[q]),rmse(rm[q])),
                delta_SSE=float(np.sum(rm[q]**2)-np.sum(rs[q]**2)),delta_SSE_share_of_seed_total=float((np.sum(rm[q]**2)-np.sum(rs[q]**2))/tot_dsse) if tot_dsse!=0 else np.nan,
                visible_records=int(vsel.sum()),visible_self_RMSE=rmse(rs[q][vsel]),visible_matched_RMSE=rmse(rm[q][vsel]),
                own_target_density=float(own_ch_density[q,ch].mean()),own_any_density=float(own_any[q].mean()),
                target_donor_coverage=float((cnt>0).mean()),mean_target_donors=float(cnt.mean()),
                damage_unsaturated_record_frac=float((stage[q]!='S2_near_saturated').mean()),latent_target_mean=float(lat[o,org[q][0]:org[q][-1]+4,ch].mean())))
    # ---------- per-case characteristics ----------
    test_q_band=objband[obj]
    row=dict(seed=seed,train_objects=int(trainall.sum()),train_B_objects=int(trainB.sum()),test_B_objects=len(np.unique(obj)),test_cells=len(np.unique(cell)),
        train_supervised_windows=int(len(si)),test_queries=N)
    for b in ['1-240','241-480','481-720']:
        row[f'train_B_objects_{b}']=int(((objband==b)&trainB).sum());row[f'test_B_objects_{b}']=int(((objband==b)&(part=='test')&(kind==1)).sum())
    for j,tg in enumerate(TARGETS):
        ch=TCH[tg]
        row[f'{tg}_train_supervised_label_slots']=int(sm[:,:,j].sum())
        row[f'{tg}_train_visible_values_all_train_objects']=int(fo[trainall][:,:,ch].sum())
        row[f'{tg}_test_objects_target_in_subset']=int(mk['variable_measured'][np.unique(obj),ch].sum())
        row[f'{tg}_test_mean_own_target_density']=float(own_ch_density[:,ch].mean())
        cnt=D['matched_basket']['count'][:,ch];cw=D['wrong_basket']['count'][:,ch]
        row[f'{tg}_matched_target_donor_coverage']=float((cnt>0).mean());row[f'{tg}_matched_mean_target_donors']=float(cnt.mean())
        row[f'{tg}_wrong_target_donor_coverage']=float((cw>0).mean());row[f'{tg}_wrong_mean_target_donors']=float(cw.mean())
        row[f'{tg}_matched_median_staleness_months']=float(np.median(D['matched_basket']['median_staleness_months'][:,ch][cnt>0]))
    row['test_mean_own_any_channel_density']=float(own_any.mean())
    row['matched_mean_donors_all_channels']=float(D['matched_basket']['count'].mean());row['wrong_mean_donors_all_channels']=float(D['wrong_basket']['count'].mean())
    # missingness of test objects within assigned record range
    te=(part=='test')&(kind==1);w=mk['within_age_range'][te]
    row['test_within_record_missing_frac_5ch']=float(1-fo[te][w].mean())
    row['test_interval_1_6_12']='/'.join(str(int(((pl.interval==k)&te).sum())) for k in [1,6,12])
    row['test_block_deleted_objects']=int(((pl.block_start>=0)&te).sum())
    row['test_point_prob_0_02_05']='/'.join(str(int(((pl.point_probability==k)&te).sum())) for k in [0.0,0.2,0.5])
    # Damage stage composition
    trD=sm[:,:,2];tsel=np.broadcast_to(so[:,None],st.shape)[trD];ttim=st[trD]
    trstage=lat[tsel,ttim,4]
    row['train_damage_labels']=int(trD.sum())
    row['train_damage_S0_frac']=float((trstage<=0).mean());row['train_damage_S1_frac']=float(((trstage>0)&(trstage<0.99)).mean());row['train_damage_S2_frac']=float((trstage>=0.99).mean())
    row['train_damage_crebar_above_030_frac']=float((lat[tsel,ttim,3]>0.30).mean())
    v=D['matched_basket']['valid'][:,:,4];ids=D['matched_basket']['source_object_ids'][:,:,None].repeat(5,2)[:,:,4][v];tt=D['matched_basket']['source_step_indices'][:,:,4][v]
    ds=lat[ids,tt,4];row['donor_damage_obs']=int(v.sum())
    row['donor_damage_S0_frac']=float((ds<=0).mean());row['donor_damage_S1_frac']=float(((ds>0)&(ds<0.99)).mean());row['donor_damage_S2_frac']=float((ds>=0.99).mean())
    for scope in SC2:
        s=sc[scope][:,:,2]
        row[f'test_damage_{scope}_S0_frac']=float((stage[s]=='S0_not_activated').mean());row[f'test_damage_{scope}_S1_frac']=float((stage[s]=='S1_active_unsaturated').mean());row[f'test_damage_{scope}_S2_frac']=float((stage[s]=='S2_near_saturated').mean())
    row['test_crebar_latent_above_030_frac_full']=float((latC>0.30).mean())
    char.append(row)
    print('done',seed,flush=True)
perf=pd.DataFrame(perf);perf.to_csv(OUTDIR/'02_five_case_three_target_performance.csv',index=False)
pd.DataFrame(char).to_csv(OUTDIR/'03_data_characteristics_by_case.csv',index=False)
pd.DataFrame(band).to_csv(OUTDIR/'s2_age_band_performance.csv',index=False)
pd.DataFrame(bandsup).to_csv(OUTDIR/'s2_age_band_training_supervision.csv',index=False)
cells=pd.DataFrame(cellrows);cells.to_csv(OUTDIR/'s2_seed_cell_performance.csv',index=False)
pd.DataFrame(dmg).to_csv(OUTDIR/'s2_damage_stage_performance.csv',index=False)
objs=pd.DataFrame(objrows);objs.to_csv(OUTDIR/'s2_object_level.csv',index=False)
# ---------- within-seed cell associations ----------
feats=['self_RMSE','mean_own_target_density','target_in_subset_object_frac','target_donor_coverage','mean_target_donors','median_target_staleness','frac_test_objects_band1','damage_unsaturated_record_frac']
assoc=[]
for scope in SC2:
    for tg in TARGETS:
        z=cells[(cells.scope==scope)&(cells.target==tg)].copy()
        for f in feats:
            per=[]
            for seed in SEEDS:
                g=z[(z.seed==seed)].dropna(subset=[f,'gain_vs_self_pct'])
                if g[f].nunique()>1 and len(g)>=5:per.append(spearmanr(g[f],g.gain_vs_self_pct).statistic)
                else:per.append(np.nan)
            # seed-centred ranks pooled (keeps seed level; cells within seed share a model)
            zz=z.dropna(subset=[f,'gain_vs_self_pct']).copy()
            zz['rf']=zz.groupby('seed')[f].rank();zz['rg']=zz.groupby('seed').gain_vs_self_pct.rank()
            zz['rf']-=zz.groupby('seed').rf.transform('mean');zz['rg']-=zz.groupby('seed').rg.transform('mean')
            pooled=float(np.corrcoef(zz.rf,zz.rg)[0,1]) if zz.rf.std()>0 else np.nan
            per=np.array(per,float)
            assoc.append(dict(scope=scope,target=tg,feature=f,**{f'rho_seed_{s}':v for s,v in zip(SEEDS,per)},median_within_seed_rho=float(np.nanmedian(per)),seeds_positive=int((per>0).sum()),seeds_negative=int((per<0).sum()),seeds_defined=int(np.isfinite(per).sum()),seed_centred_rank_r=pooled,cells_used=len(zz)))
pd.DataFrame(assoc).to_csv(OUTDIR/'s2_cell_within_seed_associations.csv',index=False)
print('ok')

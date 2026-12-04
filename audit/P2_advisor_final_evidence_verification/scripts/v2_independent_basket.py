"""Q2/Q7 Step 2: independent evaluation (270 new objects, 54 frozen checkpoints).
noRef vs G0 = Data Basket (composite: more own channels + more supervised objects/labels);
G5 vs noRef = Donor Summary with own inputs and supervision held fixed."""
from c2 import *
from scipy.stats import spearmanr
sm=pd.read_csv(IE/'summary_metrics.csv',dtype={'horizon':str,'level':str});rm=pd.read_csv(IE/'run_metrics.csv',dtype={'horizon':str,'level':str})
bi=pd.read_csv(IE/'bootstrap_intervals.csv',dtype={'horizon':str,'level':str})
CON={'G5-noRef_vs_G0':'noRef vs G0 (Data Basket)','G5_vs_G5-noRef':'G5 vs noRef (Donor Summary)','G5_vs_G0':'G5 vs G0 (combined)'}
# 1. recompute paired gains from run_metrics and check against summary_metrics
z=rm[(rm.dimension=='overall')&(rm.horizon=='all')&(rm.weighting=='object_equal')]
piv=z.pivot_table(index=['scenario','noise_pct','training_seed','support','target'],columns='model',values='RMSE').reset_index()
chk=[]
for c,(m,ctl) in {'G5-noRef_vs_G0':('G5-noRef','G0'),'G5_vs_G5-noRef':('G5','G5-noRef'),'G5_vs_G0':('G5','G0')}.items():
    piv['g']=100*(piv[ctl]-piv[m])/piv[ctl]
    for (n,s,t),g in piv.groupby(['noise_pct','support','target']):
        ref=sm[(sm.noise_pct==n)&(sm.support==s)&(sm.target==t)&(sm.contrast==c)&(sm.dimension=='overall')&(sm.horizon=='all')&(sm.weighting=='object_equal')].iloc[0]
        chk.append(dict(contrast=c,noise_pct=n,support=s,target=t,recomputed_mean=g.g.mean(),reported_mean=ref.gain_mean_pct,recomputed_positive=int((g.g>0).sum()),reported_positive=ref.positive_pairs,match=bool(abs(g.g.mean()-ref.gain_mean_pct)<1e-9 and int((g.g>0).sum())==ref.positive_pairs)))
pd.DataFrame(chk).to_csv(OUT/'v2_recompute_check.csv',index=False)
# 2. main table (visible primary + scheduled + full_grid), with bootstrap CI where available
main=[]
for s in ['visible','scheduled','full_grid']:
    for c in CON:
        for n in [7,10]:
            for t in TGT:
                r=sm[(sm.noise_pct==n)&(sm.support==s)&(sm.target==t)&(sm.contrast==c)&(sm.dimension=='overall')&(sm.horizon=='all')&(sm.weighting=='object_equal')].iloc[0]
                b=bi[(bi.noise_pct==n)&(bi.support==s)&(bi.target==t)&(bi.contrast==c)&(bi.dimension=='overall')&(bi.horizon=='all')&(bi.weighting=='object_equal')]
                rp=sm[(sm.noise_pct==n)&(sm.support==s)&(sm.target==t)&(sm.contrast==c)&(sm.dimension=='overall')&(sm.horizon=='all')&(sm.weighting=='pooled')].iloc[0]
                main.append(dict(support=s,contrast=CON[c],noise_pct=n,target=t,control_RMSE=r.RMSE_control_mean,method_RMSE=r.RMSE_method_mean,abs_change=r.RMSE_method_mean-r.RMSE_control_mean,gain_mean_pct=r.gain_mean_pct,gain_sd_pct=r.gain_sd_pct,positive_pairs=f'{r.positive_pairs}/{r.total_pairs}',
                    ci_low=b.ci_low_pct.iloc[0] if len(b) else np.nan,ci_high=b.ci_high_pct.iloc[0] if len(b) else np.nan,pooled_gain_pct=rp.gain_mean_pct,objects=r.objects,groups=r.groups,records=r.prediction_records))
M=pd.DataFrame(main);M.to_csv(OUT/'v2_main_three_contrasts.csv',index=False)
# 3. strata (record type / interval / crossed)
st=sm[(sm.support=='visible')&(sm.horizon=='all')&(sm.weighting=='object_equal')&(sm.dimension!='overall')&(sm.contrast.isin(['G5-noRef_vs_G0','G5_vs_G5-noRef']))]
st=st.assign(contrast=st.contrast.map(CON))[['contrast','noise_pct','target','dimension','level','gain_mean_pct','gain_sd_pct','positive_pairs','RMSE_control_mean','RMSE_method_mean','objects','groups']]
st.to_csv(OUT/'v2_strata_visible.csv',index=False)
# 4. object level: average object MSE over the 9 paired runs per noise level (visible, horizon all)
oe=pd.read_csv(IE/'object_error_summaries.csv',dtype={'horizon':str},usecols=['run','scenario','model','noise_pct','training_seed','object_id','group_id','age_type','interval','stratum','support','target','horizon','n','SSE'])
oe=oe[(oe.support=='visible')&(oe.horizon=='all')&(oe.n>0)].copy();oe['MSE']=oe.SSE/oe.n
om=oe.groupby(['noise_pct','target','object_id','group_id','age_type','interval','model']).MSE.mean().unstack('model').reset_index()
for m in ['G0','G5-noRef','G5']:om[f'RMSE_{m}']=np.sqrt(om[m])
om['gain_basket']=100*(om['RMSE_G0']-om['RMSE_G5-noRef'])/om['RMSE_G0'];om['abs_red_basket']=om['RMSE_G0']-om['RMSE_G5-noRef']
om['gain_donor']=100*(om['RMSE_G5-noRef']-om['RMSE_G5'])/om['RMSE_G5-noRef'];om['abs_red_donor']=om['RMSE_G5-noRef']-om['RMSE_G5']
desc=pd.read_csv(IE/'input_descriptors.csv');sel=pd.read_csv(IE/'selection_manifest.csv')
desc['own_extra_DeffJcl_density']=(5*desc.own_visible_scalar_density-3*desc.own_target_scalar_density)/2
sel['n_extra_channels_measured']=sel.measured_0.astype(int)+sel.measured_1.astype(int)
qm=pd.read_csv(IE/'query_manifest.csv',usecols=['object_id','origin_age_month']);age=qm.groupby('object_id').origin_age_month.median().rename('median_origin_age')
om=om.merge(desc[['object_id','own_target_scalar_density','own_extra_DeffJcl_density','own_visit_density','donor_target_coverage','mean_donor_count']],on='object_id').merge(sel[['object_id','n_extra_channels_measured','point_probability']],on='object_id').merge(age,on='object_id')
om['origin_age_band']=band(om.median_origin_age)
om.to_csv(OUT/'v2_object_level_basket_donor.csv',index=False)
# associations (descriptive; objects share groups and the same 9 models)
ass=[]
for n in [7,10]:
    for t in TGT:
        g=om[(om.noise_pct==n)&(om.target==t)]
        for f in ['RMSE_G0','own_target_scalar_density','own_extra_DeffJcl_density','n_extra_channels_measured','own_visit_density','median_origin_age','donor_target_coverage']:
            ass.append(dict(noise_pct=n,target=t,feature=f,rho_basket_gain=spearmanr(g[f],g.gain_basket).statistic,rho_basket_absred=spearmanr(g[f],g.abs_red_basket).statistic,rho_donor_gain=spearmanr(g[f],g.gain_donor).statistic,objects=len(g)))
pd.DataFrame(ass).to_csv(OUT/'v2_object_associations.csv',index=False)
# grouped summaries: own target density tertile x extra channels
grp=[]
om['own3D_tertile']=om.groupby(['noise_pct','target']).own_target_scalar_density.transform(lambda x:pd.qcut(x.rank(method='first'),3,labels=['low','mid','high']))
for keys,g in om.groupby(['noise_pct','target','own3D_tertile','n_extra_channels_measured'],observed=True):
    grp.append(dict(zip(['noise_pct','target','own3D_tertile','n_extra_channels_measured'],keys))|dict(objects=len(g),G0_RMSE_mean=g.RMSE_G0.mean(),basket_gain_median=g.gain_basket.median(),basket_improved_frac=(g.abs_red_basket>0).mean(),donor_gain_median=g.gain_donor.median(),own_target_density_mean=g.own_target_scalar_density.mean()))
pd.DataFrame(grp).to_csv(OUT/'v2_basket_by_own3D_and_extra_channels.csv',index=False)
grp2=[]
for keys,g in om.groupby(['noise_pct','target','origin_age_band']):
    grp2.append(dict(zip(['noise_pct','target','origin_age_band'],keys))|dict(objects=len(g),G0_RMSE_mean=g.RMSE_G0.mean(),noRef_RMSE_mean=g['RMSE_G5-noRef'].mean(),basket_gain_median=g.gain_basket.median(),basket_improved_frac=(g.abs_red_basket>0).mean(),donor_gain_median=g.gain_donor.median()))
pd.DataFrame(grp2).to_csv(OUT/'v2_basket_by_origin_age_band.csv',index=False)
print(pd.DataFrame(chk).match.all(),len(chk))
pd.set_option('display.width',260);pd.set_option('display.max_columns',30)
print(M[M.support=='visible'].round(4).to_string())

"""Q4 + Q6: (a) D00 Crebar/Csurf cell-level contribution of matched vs wrong and matched vs self;
(b) D00 latent Crebar at donor observation times and latent Damage upper bound;
(c) independent-evaluation targets and donor observations relative to the 0.30 activation and 0.99 saturation."""
from c2 import *
import sys
P1=PRIOR_AUDIT
cells=pd.read_csv(P1/'s2_seed_cell_performance.csv')
cells['wrong_SSE']=cells.wrong_RMSE**2*cells.records
rows=[];contrib=[]
for sc in ['full_noisy','actual_visible']:
    for tg in TGT:
        z=cells[(cells.scope==sc)&(cells.target==tg)].dropna(subset=['matched_RMSE','wrong_RMSE']).copy()
        for ctl,col in [('wrong','wrong_SSE'),('self','self_SSE')]:
            z['dSSE']=z[col]-z.matched_SSE   # >0 favours matched
            for s,g in z.groupby('seed'):
                tot=g.dSSE.sum();pos=g[g.dSSE>0].dSSE.sum();neg=g[g.dSSE<0].dSSE.sum()
                top=g.dSSE.sort_values(ascending=False)
                k=int(np.argmax(top.cumsum().values>=tot*(1-1e-9))+1) if tot>0 else np.nan
                rows.append(dict(scope=sc,target=tg,control=ctl,seed=s,cells=len(g),cells_matched_better=int((g.dSSE>0).sum()),total_dSSE=tot,positive_dSSE=pos,negative_dSSE=neg,largest_cell_share_of_total=float(top.iloc[0]/tot) if tot>0 else np.nan,cells_needed_to_reach_total=k,case_RMSE_gain_pct=100*(np.sqrt(g[col].sum()/g.records.sum())-np.sqrt(g.matched_SSE.sum()/g.records.sum()))/np.sqrt(g[col].sum()/g.records.sum())))
            z2=z.assign(control=ctl);contrib.append(z2[['scope','target','control','seed','cell','records','self_RMSE','matched_RMSE','wrong_RMSE','dSSE','mean_own_target_density','target_donor_coverage','mean_target_donors']])
pd.DataFrame(rows).to_csv(OUT/'v4_cell_contribution_summary.csv',index=False);pd.concat(contrib).to_csv(OUT/'v4_cell_contribution_detail.csv',index=False)
# (b) D00 donor observation times
D00B4=ROOT/'outputs/incomplete_dataset_build/20261004_192231_ET';D00SRC=ROOT/'outputs/extended_monthly_source/20261004_184616_ET'
dr=[]
for seed in [613,827,1031,1217,1459]:
    L=load(D00SRC/f'seed_{seed}/monthly_source.npz')['latent']
    for meth in ['matched_basket','wrong_basket']:
        p=load(D00B4/f'seed_{seed}/donor_provenance/test_{meth}.npz');v=p['valid'];ids=np.broadcast_to(p['source_object_ids'][:,:,None],v.shape)[v].astype(int);t=p['source_step_indices'][v].astype(int);ch=np.broadcast_to(np.arange(5)[None,None,:],v.shape)[v]
        u=np.unique(np.c_[ids,t,ch],axis=0)   # unique donor observations actually used
        Cr=L[u[:,0],u[:,1],3];Dm=L[u[:,0],u[:,1],4]
        dr.append(dict(population='D00',seed=seed,donor_set=meth,unique_donor_observations=len(u),crebar_le_030=int((Cr<=0.30).sum()),crebar_le_030_frac=float((Cr<=0.30).mean()),damage_S0=int((Dm<=0).sum()),damage_S1=int(((Dm>0)&(Dm<0.99)).sum()),damage_S2=int((Dm>=0.99).sum()),donor_age_min=int(u[:,1].min()+1)))
    dr.append(dict(population='D00',seed=seed,donor_set='latent Damage max (all objects, all months)',unique_donor_observations=np.nan,crebar_le_030=np.nan,crebar_le_030_frac=np.nan,damage_S0=np.nan,damage_S1=np.nan,damage_S2=np.nan,donor_age_min=np.nan,latent_damage_max=float(L[:,:,4].max())))
# (c) independent evaluation: visible targets of the 270 objects and the donors they actually used (latest visible within 60 months)
sel=pd.read_csv(IE/'selection_manifest.csv');qm=pd.read_csv(IE/'query_manifest.csv',usecols=['object_id','block_id','local_id','origin'])
blocks={b:(np.load(IE/f'source/block_{b:02d}/latent.npy',mmap_mode='r'),np.load(IE/f'source/block_{b:02d}/mask.npy',mmap_mode='r')) for b in range(13)}
md=pd.read_csv(IE/'source/block_00/object_metadata.csv');assert (md.group_id==200000+md.local_id//10).all()
tg_cnt={k:0 for k in ['n','cr_le','S0','S1','S2']};dn_cnt={k:0 for k in ['n','cr_le','S0','S1','S2']};own_cnt={k:0 for k in ['n','cr_le','S0','S1','S2']};latmax=0
for (b,l),g in qm.groupby(['block_id','local_id']):
    L,M=blocks[b];latmax=max(latmax,float(np.max(L[:,:,4])))
    o=g.origin.values;tt=o[:,None]+HS
    vis=M[l][tt,4];Cr=L[l][tt,3][vis];Dm=L[l][tt,4][vis]
    for k,v in [('n',vis.sum()),('cr_le',(Cr<=0.30).sum()),('S0',(Dm<=0).sum()),('S1',((Dm>0)&(Dm<0.99)).sum()),('S2',(Dm>=0.99).sum())]:tg_cnt[k]+=int(v)
    # own visible Damage history used in encoder windows (unique months)
    cover=np.zeros(720,bool)
    for x in o:cover[max(x-59,0):x+1]=True
    om=M[l][:,4]&cover;Cr2=L[l][om,3];D2=L[l][om,4]
    for k,v in [('n',om.sum()),('cr_le',(Cr2<=0.30).sum()),('S0',(D2<=0).sum()),('S1',((D2>0)&(D2<0.99)).sum()),('S2',(D2>=0.99).sum())]:own_cnt[k]+=int(v)
    c=l//10;ds=[d for d in range(c*10,c*10+10) if d!=l]
    used=set()
    for d in ds:
        vm=M[d][:,4];idx=np.where(vm,np.arange(720),-9999);latest=np.maximum.accumulate(idx)
        lt=latest[o];ok=lt>=o-59
        for t in np.unique(lt[ok]):used.add((d,int(t)))
    if used:
        u=np.array(sorted(used));Cr3=L[u[:,0],u[:,1],3];D3=L[u[:,0],u[:,1],4]
        for k,v in [('n',len(u)),('cr_le',(Cr3<=0.30).sum()),('S0',(D3<=0).sum()),('S1',((D3>0)&(D3<0.99)).sum()),('S2',(D3>=0.99).sum())]:dn_cnt[k]+=int(v)
for name,cnt in [('independent eval: visible Damage target labels (270 targets, records)',tg_cnt),('independent eval: own visible Damage history in encoder windows (unique months)',own_cnt),('independent eval: donor Damage observations used (unique, per target group)',dn_cnt)]:
    dr.append(dict(population='independent evaluation',seed='pool',donor_set=name,unique_donor_observations=cnt['n'],crebar_le_030=cnt['cr_le'],crebar_le_030_frac=cnt['cr_le']/cnt['n'] if cnt['n'] else np.nan,damage_S0=cnt['S0'],damage_S1=cnt['S1'],damage_S2=cnt['S2']))
dr.append(dict(population='independent evaluation',seed='pool',donor_set='latent Damage max (13 blocks, all objects/months)',latent_damage_max=latmax))
pd.DataFrame(dr).to_csv(OUT/'v4_cutoff_checks.csv',index=False)
pd.set_option('display.width',250);pd.set_option('display.max_columns',30)
R=pd.DataFrame(rows);print(R[(R.scope=='full_noisy')].round(3).to_string());print(pd.DataFrame(dr).to_string())

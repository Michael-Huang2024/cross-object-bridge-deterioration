"""Q2/Q7 Step 1: reproduce Table 4 (training side) and decompose what noRef adds over G0, from frozen caches.
Cache scenario normal07_r3 is used; object/window/label support is identical across scenarios (asserted in the original prepare.py)."""
from c2 import *
v=load(NS/'visible.npz');lat=load(NS/'latent.npz')['latent'];mask=v['mask'];part=v['partition']
e3=v['measured'][:,2:].all(1)
rows=[];bandrows=[];stagerows=[]
C={}
for arm,base in [('G0','G0'),('noRef','G5')]:
    d=FM/f'cache/normal07_r3_train_{base}'
    ii=np.load(d/'object_id.npy').astype(int);oo=np.load(d/'forecast_origin.npy').astype(int);lm=np.load(d/'mask.npy')
    C[arm]=(ii,oo,lm)
    tt=oo[:,None]+HS
    allowed=np.array([arm!='G0']*2+[True]*3)
    # unique own-input values: (object,time,channel) visible inside any window [o-59,o] on allowed channels
    own=set()
    for i in np.unique(ii):
        os_=oo[ii==i];lo,hi=os_.min()-59,os_.max()
        cover=np.zeros(720,bool)
        for o in os_:cover[max(o-59,0):o+1]=True   # windows overlap; union of covered months
        m=mask[i]&cover[:,None]&allowed[None,:]
        for t,c in zip(*np.nonzero(m)):own.add((i,t,c))
    lab={tg:set(zip(np.broadcast_to(ii[:,None],tt.shape)[lm[:,:,j]],tt[lm[:,:,j]])) for j,tg in enumerate(TGT)}
    r=dict(model=arm,query_objects=len(np.unique(ii)),query_windows=len(ii),unique_own_input_values=len(own),label_records_all_targets=int(lm.sum()),unique_labels_all_targets=sum(len(x) for x in lab.values()),
           objects_E3=int(e3[np.unique(ii)].sum()),objects_non_E3=int((~e3[np.unique(ii)]).sum()))
    for j,tg in enumerate(TGT):r[f'{tg}_unique_labels']=len(lab[tg]);r[f'{tg}_label_records']=int(lm[:,:,j].sum())
    rows.append(r)
    for j,tg in enumerate(TGT):
        labs=np.array(sorted(lab[tg]));ages=labs[:,1]+1
        for b in ['1-240','241-480','481-720']:
            bandrows.append(dict(model=arm,target=tg,target_age_band=b,unique_labels=int((band(ages)==b).sum()),label_objects=len(np.unique(labs[band(ages)==b,0]))))
        if tg=='Damage':
            D=lat[labs[:,0],labs[:,1],4];Cr=lat[labs[:,0],labs[:,1],3]
            stagerows.append(dict(model=arm,set='training Damage labels',records=len(D),crebar_le_030=int((Cr<=0.30).sum()),damage_zero=int((D<=0).sum()),S1_active_unsaturated=int(((D>0)&(D<0.99)).sum()),S2_near_saturated=int((D>=0.99).sum()),latent_damage_max=float(D.max())))
tr=pd.DataFrame(rows)
paper=dict(G0=dict(query_objects=32,query_windows=5107,unique_own_input_values=11199,label_records_all_targets=30576,unique_labels_all_targets=10755),noRef=dict(query_objects=253,query_windows=42606,unique_own_input_values=92235,label_records_all_targets=161676,unique_labels_all_targets=56386))
for k in paper['G0']:
    tr[f'paper_{k}']=[paper[m][k] for m in tr.model];tr[f'match_{k}']=tr[k]==tr[f'paper_{k}']
tr.to_csv(OUT/'v1_training_information_vs_table4.csv',index=False)
pd.DataFrame(bandrows).to_csv(OUT/'v1_training_labels_by_age_band.csv',index=False)
# donor values added by G5 (training): unique (source_object, source_time, channel)
d=FM/'cache/normal07_r3_train_G5';so=np.load(d/'source_object.npy');st=np.load(d/'source_time.npy')
val=so>=0;don=set(zip(so[val],st[val],np.nonzero(val)[2]))
pd.DataFrame([dict(item='unique donor values (G5 train)',value=len(don),paper=87174,match=len(don)==87174)]).to_csv(OUT/'v1_donor_values_check.csv',index=False)
# donor Damage observation stages (training windows)
dd=np.array([x for x in don if x[2]==4]);Dd=lat[dd[:,0],dd[:,1],4];Cd=lat[dd[:,0],dd[:,1],3]
stagerows.append(dict(model='G5',set='training donor Damage observations',records=len(Dd),crebar_le_030=int((Cd<=0.30).sum()),damage_zero=int((Dd<=0).sum()),S1_active_unsaturated=int(((Dd>0)&(Dd<0.99)).sum()),S2_near_saturated=int((Dd>=0.99).sum()),latent_damage_max=float(Dd.max())))
pd.DataFrame(stagerows).to_csv(OUT/'v1_noise_population_damage_stages_training.csv',index=False)
# record type composition of training objects
rt=[]
for arm,(ii,oo,lm) in C.items():
    u=np.unique(ii);s=v['start'][u];e=v['end'][u]
    typ=np.where((s<=1)&(e>=720),'full',np.where(s<=1,'early','late'))
    for t in ['early','late','full']:rt.append(dict(model=arm,record_type=t,objects=int((typ==t).sum())))
pd.DataFrame(rt).to_csv(OUT/'v1_training_objects_by_record_type.csv',index=False)
pd.set_option('display.width',250);print(tr.T.to_string());print(pd.DataFrame(bandrows).pivot_table(index=['target','target_age_band'],columns='model',values='unique_labels').to_string());print(pd.read_csv(OUT/'v1_donor_values_check.csv'));print(pd.DataFrame(stagerows).to_string());print(pd.DataFrame(rt).pivot_table(index='record_type',columns='model',values='objects'))

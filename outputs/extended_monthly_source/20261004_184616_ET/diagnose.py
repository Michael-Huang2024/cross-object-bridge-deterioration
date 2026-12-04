"""Read-only diagnostics of generated arrays; write only this version's outputs."""
from common import *
import pandas as pd
OUT=output_arg();cfg=verify_config(OUT)
assert not (OUT/'diagnostic_status.json').exists()
quality=[];bands=[];monthly=[];events=[];sat=[];satmonthly=[];boundary=[];checks=[];representatives=[];anomalies=[]
for seed in SEEDS:
    z=arrays(OUT/f'seed_{seed}/monthly_source.npz');ages=z['age_months'];lat=z['latent'];noise=z['noisy']
    df=pd.read_csv(OUT/f'seed_{seed}/noisy_long.csv.gz',float_precision='round_trip')
    parts=arrays(OUT/f'seed_{seed}/partitions.npz');pc=np.empty(50,dtype=object)
    for k,v in parts.items():pc[v]=k
    def check(name,ok):checks.append(dict(seed=seed,check=name,passed=bool(ok)))
    check('serialized_noisy_exact',exact(df[CHANNELS].to_numpy().reshape(500,720,5),noise))
    check('serialized_primary_key_unique',not df.duplicated(['dataset_seed','original_object_id','simulation_step_index']).any())
    check('serialized_ID_time_partition',len(df)==360000 and np.array_equal(df.original_object_id,np.repeat(z['original_object_id'],720)) and np.array_equal(df.simulation_step_index,np.tile(np.arange(720),500)) and np.array_equal(df.age_months,np.tile(ages,500)) and np.array_equal(df.partition,np.repeat(pc[z['cell']],720)))
    check('serialized_original_time_index',np.array_equal(df.original_time_index.to_numpy().reshape(500,720)[:,:32],np.tile(np.arange(32),(500,1))) and df.original_time_index.to_numpy().reshape(500,720)[:,32:].shape==(500,688) and np.isnan(df.original_time_index.to_numpy().reshape(500,720)[:,32:]).all())
    check('serialized_mask',np.array_equal(df[['measured_'+k for k in CHANNELS]].to_numpy().reshape(500,720,5).astype(bool),z['mask']))
    check('finite_latent_noisy',np.isfinite(lat).all() and np.isfinite(noise).all())
    check('observed_mask_and_visible_exact',np.array_equal(np.isnan(z['observed']),~z['mask']) and exact(z['observed'][z['mask']],noise[z['mask']]))
    check('partition_30_10_10_disjoint',sorted(len(v) for v in parts.values())==[10,10,30] and len(np.unique(np.concatenate(list(parts.values()))))==50)
    del df
    for layer in ['latent','noisy']:
        a=z[layer]
        for j,name in enumerate(CHANNELS):
            v=a[:,:,j];d=np.diff(v,axis=1);qs=np.quantile(v,cfg['qa']['quantiles']);mx=np.unravel_index(np.argmax(v),v.shape)
            row=dict(seed=seed,dataset_role=role(seed),layer=layer,variable=name,units='simulation units',nan_count=int(np.isnan(v).sum()),infinite_count=int(np.isinf(v).sum()),negative_count=int((v<0).sum()),minimum=float(qs[0]),p05=float(qs[1]),p25=float(qs[2]),median=float(qs[3]),p75=float(qs[4]),p95=float(qs[5]),maximum=float(qs[6]),delta_rms=float(np.sqrt(np.mean(d*d))),delta_abs_p99=float(np.quantile(abs(d),.99)),max_object=int(mx[0]),max_age=int(mx[1]+1),abs_over_1e6=int((abs(v)>cfg['qa']['explosion_abs_threshold']).sum()),damage_below0=int((v<0).sum()) if j==4 else '',damage_above1=int((v>1).sum()) if j==4 else '',damage_negative_deltas=int((d<0).sum()) if j==4 else '')
            quality.append(row)
            q=np.quantile(v,[.05,.25,.5,.75,.95],axis=0)
            for t in range(720):monthly.append(dict(seed=seed,layer=layer,variable=name,age_months=t+1,p05=q[0,t],p25=q[1,t],median=q[2,t],p75=q[3,t],p95=q[4,t],minimum=v[:,t].min(),maximum=v[:,t].max()))
            normal=np.delete(abs(d),31,axis=1);ref=np.quantile(normal,.99,axis=1);change=d[:,31]
            for i in range(500):
                flagged=bool(abs(change[i])>5*ref[i])
                boundary.append(dict(seed=seed,layer=layer,variable=name,original_object_id=i,cell=int(z['cell'][i]),change32to33=change[i],other_change_abs_p99=ref[i],ratio=abs(change[i])/ref[i] if ref[i]>0 else '',flagged=flagged))
            for lo,hi in cfg['qa']['age_bands']:
                sub=v[:,lo-1:hi];sd=np.std(sub,axis=1);dr=np.sqrt(np.mean(np.diff(sub,axis=1)**2,axis=1));res=noise[:,lo-1:hi,j]-lat[:,lo-1:hi,j]
                bands.append(dict(seed=seed,dataset_role=role(seed),layer=layer,variable=name,age_start=lo,age_end=hi,units='simulation units',minimum=sub.min(),maximum=sub.max(),mean=sub.mean(),within_object_temporal_SD_mean=sd.mean(),within_object_temporal_SD_median=np.median(sd),within_object_temporal_SD_p90=np.quantile(sd,.9),within_object_delta_RMS_mean=dr.mean(),between_objects_SD_same_age_mean=np.std(sub,axis=0).mean(),configured_noise_SD=z['noise_sd'][j],actual_noisy_minus_latent_RMS=np.sqrt(np.mean(res**2)),near_steady_objects=int(((sd<=.1*z['noise_sd'][j])&(dr<=.1*z['noise_sd'][j])).sum()) if layer=='latent' else '',object_count=500))
            bad=(~np.isfinite(v))|(abs(v)>1e6)|((v>1)|(v<0) if j==4 else v<0)
            for i in np.where(bad.any(axis=1))[0]:
                tt=np.where(bad[i])[0];anomalies.append(dict(seed=seed,layer=layer,variable=name,original_object_id=int(i),cell=int(z['cell'][i]),count=len(tt),first_age=int(tt[0]+1),last_age=int(tt[-1]+1),minimum=v[i].min(),maximum=v[i].max(),meaning='noisy Damage outside [0,1] is unbounded measurement noise, not latent state instability' if layer=='noisy' and j==4 else 'numerical diagnostic'))
    damage=lat[:,:,4]
    for threshold in cfg['qa']['damage_thresholds']:
        hit=damage>=threshold;ever=hit.any(axis=1);first=np.where(ever,np.argmax(hit,axis=1)+1,np.nan);reached=first[ever]
        sat.append(dict(seed=seed,dataset_role=role(seed),threshold=threshold,objects=500,reached=int(ever.sum()),not_reached=int((~ever).sum()),first_age_min=np.min(reached) if len(reached) else '',first_age_median=np.median(reached) if len(reached) else '',first_age_max=np.max(reached) if len(reached) else '',final_proportion=hit[:,-1].mean(),interpretation='numerical saturation diagnostic, not engineering failure'))
        for i in range(500):events.append(dict(seed=seed,original_object_id=i,threshold=threshold,reached=bool(ever[i]),first_age_months=int(first[i]) if ever[i] else ''))
        for t in range(720):satmonthly.append(dict(seed=seed,age_months=t+1,threshold=threshold,proportion=hit[:,t].mean(),objects=500))
    for i in cfg['figures']['representative_objects']:
        for name in cfg['figures']['representative_targets']:
            j=CHANNELS.index(name)
            for t in range(720):representatives.append(dict(seed=seed,original_object_id=i,cell=int(z['cell'][i]),kind=int(z['kind'][i]),variable=name,age_months=t+1,latent=lat[i,t,j],noisy=noise[i,t,j],originally_measured=bool(z['mask'][i,t,j])))
    print('diagnosed seed',seed,flush=True)
for filename,rows in [('trajectory_quality_checks',quality),('age_band_diagnostics',bands),('monthly_distribution',monthly),('damage_saturation_events',events),('damage_saturation_summary',sat),('damage_saturation_monthly',satmonthly),('boundary_diagnostics',boundary),('serialized_data_checks',checks),('representative_curves',representatives),('anomaly_objects',anomalies)]:csvwrite(OUT/(filename+'.csv'),rows)
write(OUT/'diagnostic_status.json',dict(serialized_and_finite_checks_pass=all(r['passed'] for r in checks),failed_checks=[r for r in checks if not r['passed']],boundary_flagged=sum(r['flagged'] for r in boundary),latent_damage_above1=sum(r['damage_above1'] for r in quality if r['variable']=='Damage' and r['layer']=='latent'),latent_damage_negative_deltas=sum(r['damage_negative_deltas'] for r in quality if r['variable']=='Damage' and r['layer']=='latent'),noisy_damage_above1=sum(r['damage_above1'] for r in quality if r['variable']=='Damage' and r['layer']=='noisy'),explosion_count=sum(r['abs_over_1e6'] for r in quality)))

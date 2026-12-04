"""Append688 updates from latent endpoints. Never calls the old simulator."""
from common import *
import copy,shutil
import pandas as pd
OUT=output_arg();cfg=verify_config(OUT);REC=Path(cfg['recovery_root'])
assert not (OUT/'generation_status.json').exists()
prefix_checks=[];continuation=[];seed_status=[];provenance=[]
def record(rows,seed,name,ok,detail=''):
    rows.append(dict(seed=seed,check=name,passed=bool(ok),detail=detail))
def generators(seed):
    return [np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg['rng']['namespace'],seed,j]))) for j in [1,2]]
def advance(params,start,stop,wet,cr,dg,rwet,rnoise):
    """Time outer loop is length-independent. Each state's operations preserve original order."""
    n=stop-start;latent=np.empty((500,n,5));noisy=np.empty_like(latent);wets=np.empty((50,n))
    innovations=np.empty((50,n));eps=np.empty_like(latent)
    c=params['cell'];e=params['object_multipliers'][:,0];k=params['object_multipliers'][:,1]
    for j,t in enumerate(range(start,stop)):
        eta=rwet.normal(0,.15,50);wet=.78*wet+eta
        season=1+.12*np.sin(2*np.pi*t/12)
        csurf=(.43+.95*params['exposure'][c]*e*season)
        deff=.095*params['transport'][c]*k*params['barrier']*np.exp(.68*wet[c])
        jcl=deff*np.maximum(csurf-cr,0)*np.exp(-.55*params['cover'])
        cr=cr+.46*jcl-.014*cr
        dg=dg+.052*np.maximum(cr-.30,0)*(1-dg)
        latent[:,j]=np.stack([deff,jcl,csurf,cr,dg],axis=-1)
        epsilon=rnoise.normal(0,params['noise_sd'],(500,5))
        noisy[:,j]=np.maximum(latent[:,j]+epsilon,0)
        wets[:,j]=wet;innovations[:,j]=eta;eps[:,j]=epsilon
    return dict(latent=latent,noisy=noisy,wet=wets,wet_innovations=innovations,measurement_noise=eps), (wet,cr,dg)

for seed in SEEDS:
    folder=OUT/f'seed_{seed}';folder.mkdir(exist_ok=False)
    src=REC/f'seed_{seed}'/'reconstructed_32_steps.npz'
    expected=next(r['sha256'] for r in cfg['source_files'] if r['path']==str(src))
    if sha(src)!=expected:
        seed_status.append(dict(seed=seed,status='STOPPED_SOURCE_HASH'));continue
    z=arrays(src);rwet,rnoise=generators(seed)
    initial_rng={'wet':copy.deepcopy(rwet.bit_generator.state),'observation_noise':copy.deepcopy(rnoise.bit_generator.state)}
    future,end=advance(z,32,720,z['wet_last'].copy(),z['crebar_last'].copy(),z['damage_last'].copy(),rwet,rnoise)
    # Independent scalar check of first new update for all500 objects.
    manual=np.empty((500,5));w=.78*z['wet_last']+future['wet_innovations'][:,0];t=32
    for i in range(500):
        c=z['cell'][i];crebar=z['crebar_last'][i];damage=z['damage_last'][i]
        obj_exp,obj_trans=z['object_multipliers'][i];cover=z['cover'][i];barrier=z['barrier'][i]
        season=1+.12*np.sin(2*np.pi*t/12)
        csurf=(.43+.95*z['exposure'][c]*obj_exp*season)
        deff=.095*z['transport'][c]*obj_trans*barrier*np.exp(.68*w[c])
        jcl=deff*max(csurf-crebar,0)*np.exp(-.55*cover)
        crebar=crebar+.46*jcl-.014*crebar
        damage=damage+.052*max(crebar-.30,0)*(1-damage)
        manual[i]=[deff,jcl,csurf,crebar,damage]
    record(continuation,seed,'first_new_update_scalar_vs_vector_bit_exact',exact(manual,future['latent'][:,0]))
    # All recurrence checks reuse saved innovations, without another random draw.
    wp=np.concatenate([z['wet_last'][:,None],future['wet'][:,:-1]],axis=1)
    cp=np.concatenate([z['crebar_last'][:,None],future['latent'][:,:-1,3]],axis=1)
    dp=np.concatenate([z['damage_last'][:,None],future['latent'][:,:-1,4]],axis=1)
    x=future['latent'];seasons=1+.12*np.sin(2*np.pi*np.arange(32,720)/12)
    record(continuation,seed,'wet_AR',exact(future['wet'],.78*wp+future['wet_innovations']))
    record(continuation,seed,'Csurf_season_continuous',exact(x[:,:,2],.43+.95*z['exposure'][z['cell'],None]*z['object_multipliers'][:,0,None]*seasons[None,:]))
    record(continuation,seed,'Deff_equation',exact(x[:,:,0],.095*z['transport'][z['cell'],None]*z['object_multipliers'][:,1,None]*z['barrier'][:,None]*np.exp(.68*future['wet'][z['cell']])))
    record(continuation,seed,'Jcl_previous_Crebar',exact(x[:,:,1],x[:,:,0]*np.maximum(x[:,:,2]-cp,0)*np.exp(-.55*z['cover'][:,None])))
    record(continuation,seed,'Crebar_equation',exact(x[:,:,3],cp+.46*x[:,:,1]-.014*cp))
    record(continuation,seed,'Damage_updated_Crebar',exact(x[:,:,4],dp+.052*np.maximum(x[:,:,3]-.30,0)*(1-dp)))
    record(continuation,seed,'noisy_lower_clip_only',exact(future['noisy'],np.maximum(x+future['measurement_noise'],0)))
    if seed==101:
        rw,rn=generators(seed)
        first,st=advance(z,32,34,z['wet_last'].copy(),z['crebar_last'].copy(),z['damage_last'].copy(),rw,rn)
        # JSON roundtrip models actual saved/restored state, not just retaining generator objects.
        saved=json.loads(json.dumps({'wet':rw.bit_generator.state,'noise':rn.bit_generator.state}))
        rw2,rn2=generators(seed);rw2.bit_generator.state=saved['wet'];rn2.bit_generator.state=saved['noise']
        second,_=advance(z,34,36,*[a.copy() for a in st],rw2,rn2)
        for key in future:
            axis=1
            record(continuation,seed,'chunk_2plus2_equals_production_first4_'+key,exact(np.concatenate([first[key],second[key]],axis=axis),future[key][:,:4]),'fixed minimal seed101 indices32..35 check; no alternative streams tried')
    latent=np.concatenate([z['latent'],future['latent']],axis=1);noisy=np.concatenate([z['noisy'],future['noisy']],axis=1)
    mask=np.repeat(z['mask'][:,:1,:],720,axis=1);mask[:,:32]=z['mask']
    observed=np.where(mask,noisy,np.nan);observed[:,:32]=z['observed']
    wet=np.concatenate([z['wet'],future['wet']],axis=1)
    reference=np.empty((50,720,2));reference[:,:32]=z['reference']
    for c in range(50):reference[c,32:]=np.median(future['noisy'][(z['cell']==c)&(z['kind']==0),:,:2],axis=0)
    results={'latent':latent,'noisy':noisy,'observed':observed,'mask':mask,'wet':wet,'reference':reference,
       'simulation_step_index':np.arange(720,dtype=np.int64),'age_months':np.arange(1,721,dtype=np.int64),
       'original_time_index':np.r_[np.arange(32,dtype=float),np.full(688,np.nan)],
       'future_wet_innovations':future['wet_innovations'],'future_measurement_noise':future['measurement_noise']}
    for field in ['dataset_seed','original_object_id','cell','kind','channel_order','static','cover','barrier','object_multipliers','exposure','transport','noise_sd']:results[field]=z[field].copy()
    for field in ['latent','noisy','observed','mask','wet','reference']:
        record(prefix_checks,seed,field+'_prefix_exact',exact(results[field][:,:32],z[field]),'same NaN mask; finite values bit exact; dtype/shape equal')
    for field in ['original_object_id','cell','kind','static','cover','barrier','object_multipliers','exposure','transport','channel_order']:
        record(prefix_checks,seed,field+'_unchanged',exact(results[field],z[field]))
    record(prefix_checks,seed,'array_shapes',all(results[k].shape==(500,720,5) for k in ['latent','noisy','observed','mask']))
    record(prefix_checks,seed,'float64',all(results[k].dtype==np.float64 for k in ['latent','noisy','observed']))
    record(prefix_checks,seed,'original_AB_mask',np.array_equal(mask,z['mask'][:,:1,:].repeat(720,axis=1)))
    # Save exact generated values even if a correctness check fails; mark unusable.
    np.savez_compressed(folder/'monthly_source.npz',**results)
    np.savez_compressed(folder/'continuation_state.npz',wet_last=end[0],crebar_last=end[1],damage_last=end[2],
                        last_simulation_index=np.array(719),next_simulation_index=np.array(720),last_season_phase=np.array(719%12))
    write(folder/'rng_states.json',dict(algorithm='PCG64',seed_sequence=[503203,seed,'stream_id1 or2'],
        initial_before_index32=initial_rng,final_after_index719={'wet':rwet.bit_generator.state,'observation_noise':rnoise.bit_generator.state},
        draw_order=cfg['rng']['order'],wet_normal_calls=688,noise_normal_calls=688))
    for name in ['object_parameters.csv','cell_parameters.csv','partitions.npz']:
        shutil.copy2(REC/f'seed_{seed}'/name,folder/name)
        record(prefix_checks,seed,name+'_byte_copy',sha(folder/name)==sha(REC/f'seed_{seed}'/name))
    parts=arrays(folder/'partitions.npz');partcell=np.empty(50,dtype=object)
    for name,ids in parts.items():partcell[ids]=name
    object_params=pd.read_csv(folder/'object_parameters.csv');object_params['partition']=partcell[z['cell']]
    object_params['dataset_role']=role(seed);object_params.to_csv(folder/'object_inventory.csv',index=False)
    initial=object_params.copy();initial['age_months']=0
    for k in CHANNELS:initial[k]=.015 if k=='Crebar' else (0.0 if k=='Damage' else np.nan)
    initial['state_layer']='latent_initialization_not_observation';initial['missing_reason']='Deff/Jcl/Csurf not defined at pre-loop initialization; structural undefined, not scenario masking'
    initial.to_csv(folder/'initial_state.csv',index=False)
    # Only noisy in the long table, explicit layer. Other layers are separately named NPZ arrays.
    frame=pd.DataFrame({'dataset_seed':seed,'dataset_role':role(seed),'original_object_id':np.repeat(z['original_object_id'],720),
        'cell':np.repeat(z['cell'],720),'kind':np.repeat(z['kind'],720),'simulation_step_index':np.tile(np.arange(720),500),
        'original_time_index':np.tile(np.r_[np.arange(32).astype(str),np.full(688,'')],500),
        'age_months':np.tile(np.arange(1,721),500),'partition':np.repeat(partcell[z['cell']],720),'value_layer':'noisy'})
    seg=np.r_[np.full(32,'recovered_prefix'),np.full(688,'new_extension')]
    source_prefix='seed101_visible_original_exact_hidden_rebuilt' if seed==101 else 'formal_rebuilt_historical_subset_consistent'
    frame['segment']=np.tile(seg,500);frame['provenance']=np.tile(np.r_[np.full(32,source_prefix),np.full(688,'new_independent_stream_continuation')],500)
    frame['validation_level']=np.where(frame.segment=='recovered_prefix','stage2_graded_source_not_full_hidden_history','new_model_month_generation')
    for j,k in enumerate(CHANNELS):frame[k]=noisy[:,:,j].ravel();frame['measured_'+k]=mask[:,:,j].ravel().astype(np.uint8)
    record(prefix_checks,seed,'long_table_unique_key',not frame.duplicated(['dataset_seed','original_object_id','simulation_step_index']).any())
    record(prefix_checks,seed,'long_table_720_ages_per_object',frame.groupby('original_object_id').age_months.nunique().eq(720).all())
    frame.to_csv(folder/'noisy_long.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','compresslevel':5,'mtime':0})
    del frame
    prefix_ok=all(r['passed'] for r in prefix_checks if r['seed']==seed);cont_ok=all(r['passed'] for r in continuation if r['seed']==seed)
    ss=dict(seed=seed,dataset_role=role(seed),status='GENERATED' if prefix_ok and cont_ok else 'GENERATED_WITH_HARD_CHECK_FAILURE',
            prefix_pass=prefix_ok,continuation_pass=cont_ok,array_sha256=sha(folder/'monthly_source.npz'))
    seed_status.append(ss);print(json.dumps(ss),flush=True)
    for layer in ['latent','noisy','observed','mask']:
        provenance.append(dict(seed=seed,layer=layer,prefix_source=str(src)+'::'+layer,prefix='exact copy of stage2 recovered field',
          historical_grade='seed101 six fields exact; hidden noisy lacks direct history' if seed==101 else 'formal historical subset/scalers consistent; full historical source unavailable',
          extension='new indices32..719, independent PCG64 streams; original formulas',units='simulation units; age in conventional model months'))
csvwrite(OUT/'prefix_integrity_checks.csv',prefix_checks);csvwrite(OUT/'continuation_checks.csv',continuation)
csvwrite(OUT/'provenance.csv',provenance);write(OUT/'generation_status.json',seed_status)

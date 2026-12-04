"""Verify source version and freeze configuration before any future draw."""
from common import *
import sys,importlib.metadata
from datetime import datetime
OUT=output_arg();OUT.mkdir(parents=True,exist_ok=True)
assert not (OUT/'extension_config.json').exists(),'Use a new extension version'
candidates=[]
for d in sorted((ROOT/'outputs/extended_incomplete_recovery').iterdir()):
    if not d.is_dir() or not (d/'recovery_status.json').exists():continue
    s=read(d/'recovery_status.json');problems=[]
    if s.get('failed_check_count')!=0 or not s.get('continuation_state_available'):problems.append('stage2 checks/state gate')
    states=s.get('seeds',[])
    if [r['seed'] for r in states]!=SEEDS:problems.append('seed list')
    for r in states:
        p=d/f"seed_{r['seed']}"/'reconstructed_32_steps.npz'
        if not p.exists() or sha(p)!=r.get('reconstructed_array_sha256'):problems.append(str(p))
    if (d/'reconstructed_data_inventory.csv').exists():
        for r in csvread(d/'reconstructed_data_inventory.csv'):
            p=Path(r['path'])
            if not p.exists() or sha(p)!=r['file_sha256']:problems.append('inventory hash '+str(p))
    else:problems.append('missing inventory')
    candidates.append(dict(path=str(d),eligible=not problems,problems=sorted(set(problems))))
write(OUT/'recovery_version_selection.json',candidates)
eligible=[Path(r['path']) for r in candidates if r['eligible']]
assert len(eligible)==1,'Cannot select a unique verified source; inspect version selection, no generation performed'
REC=eligible[0];expected={};kinds={}
# Protect all baseline files and all actual backup files using stage2's historical hashes.
for r in csvread(REC/'backup_manifest_sha256.csv'):
    for k,label in [('source_path','original_baseline'),('backup_path','independent_backup')]:
        expected[r[k]]=r['source_sha256_before'];kinds[r[k]]=label
for p in REC.rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts:expected.setdefault(str(p),sha(p));kinds[str(p)]='stage2_recovery'
for r in csvread(REC/'reconstructed_data_inventory.csv'):
    expected[r['path']]=r['file_sha256']
manifest=[]
for name,h in sorted(expected.items()):
    p=Path(name);actual=sha(p) if p.exists() else 'MISSING'
    manifest.append(dict(path=name,category=kinds[name],bytes=p.stat().st_size if p.exists() else '',
                         expected_sha256=h,sha256_before=actual,match=actual==h))
csvwrite(OUT/'source_manifest_sha256.csv',manifest)
bad=[r for r in manifest if not r['match']]
if bad:
    write(OUT/'extension_status.json',dict(status='STOPPED_SOURCE_HASH_MISMATCH',affected=bad));raise SystemExit('Source hash gate failed')
statechecks=[]
for seed in SEEDS:
    z=arrays(REC/f'seed_{seed}'/'reconstructed_32_steps.npz')
    required=['latent','noisy','observed','mask','cell','kind','cover','barrier','object_multipliers','exposure','transport','wet',
              'wet_last','crebar_last','damage_last','next_simulation_index','season_phase_last','static','reference','original_object_id','channel_order','noise_sd']
    ok=all(k in z for k in required)
    ok=ok and all(z[k].shape==(500,32,5) for k in ['latent','noisy','observed','mask'])
    ok=ok and all(z[k].dtype==np.float64 for k in ['latent','noisy','observed'])
    ok=ok and exact(z['wet_last'],z['wet'][:,-1]) and exact(z['crebar_last'],z['latent'][:,-1,3]) and exact(z['damage_last'],z['latent'][:,-1,4])
    ok=ok and int(z['next_simulation_index'])==32 and int(z['season_phase_last'])==7
    ok=ok and list(z['channel_order'])==CHANNELS and np.array_equal(z['original_object_id'],np.arange(500))
    ok=ok and np.array_equal(z['cell'],np.arange(500)//10) and np.array_equal(z['kind'],np.tile([0]*4+[1]*6,50))
    statechecks.append(dict(seed=seed,ready=bool(ok)))
write(OUT/'source_state_checks.json',statechecks)
assert all(r['ready'] for r in statechecks),'Missing/inconsistent source state: no continuation'
config=dict(version='monthly-source-v1',frozen_at=datetime.now().astimezone().isoformat(),project_root=str(ROOT),
    recovery_root=str(REC),source_manifest_sha256=sha(OUT/'source_manifest_sha256.csv'),
    source_files=[dict(path=r['path'],sha256=r['sha256_before']) for r in manifest if r['category']=='stage2_recovery'],
    seeds=SEEDS,formal_seeds=SEEDS[1:],historical_development_seed=101,objects=500,cells=50,channels=CHANNELS,
    mapping=dict(initialization_age_months=0,prefix_indices=[0,31],prefix_ages=[1,32],future_indices=[32,719],future_ages=[33,720],new_steps=688,
                 formula='age_months = simulation_step_index + 1',units='conventional model month, not calibrated real calendar time'),
    source_limits='formal five full historical float64 populations unavailable; hidden noisy rebuilt without direct history',
    original_formula_source=dict(path=str(ROOT/'src/run_experiment.py'),sha256=sha(ROOT/'src/run_experiment.py'),lines='30-76'),
    formulas=dict(wet='.78*wet_prev + Normal(0,.15)',season='1+.12*sin(2*pi*t/12)',
        Csurf='.43+.95*exposure[cell]*obj_exp*season',Deff='.095*transport[cell]*obj_trans*barrier*exp(.68*wet[cell])',
        Jcl='Deff*max(Csurf-Crebar_prev,0)*exp(-.55*cover)',Crebar='Crebar_prev+.46*Jcl-.014*Crebar_prev',
        Damage='Damage_prev+.052*max(Crebar_updated-.30,0)*(1-Damage_prev)',noisy='maximum(latent+Gaussian measurement noise,0)'),
    noise_sd=[.0025,.003,.015,.012,.003],dtype='float64',
    rng=dict(algorithm='PCG64',seed_sequence_entropy='[503203, dataset_seed, stream_id]',namespace=503203,
             stream_ids={'wet':1,'observation_noise':2},wet_draw_shape_per_step=[50],noise_draw_shape_per_step=[500,5],
             order='each simulation index ascending: wet cells0..49; object vector0..499; noise object-major/channel-major within step',
             relationship_to_original='new separated deterministic streams; NOT original simulator with larger T'),
    qa=dict(damage_thresholds=[.90,.95,.99],age_bands=[[1,120],[121,240],[241,360],[361,480],[481,600],[601,720]],
            quantiles=[0,.05,.25,.5,.75,.95,1],explosion_abs_threshold=1e6,
            boundary_rule='abs(32->33 change) > 5 * per-object p99(abs(other adjacent changes))',
            near_steady_rule='within-band latent temporal SD <= .1*channel noise_sd AND RMS adjacent latent change <= .1*noise_sd',
            hard_rules='shape/dtype/key/IDs/partitions/parameters/prefix bit-exact; first update/scalar arithmetic; recurrence; chunk consistency; all arrays finite except original observed mask',
            monotonic_damage_tolerance=0,latent_damage_bounds=[0,1],no_repair=True,
            chunk_test=dict(seed=101,indices=[32,35],chunks=[2,2],same_states_and_streams=True)),
    figures=dict(distribution='all six seeds as separate columns, five variables rows; latent p05/p50/p95 plus noisy median; all ages',
                 saturation='all six seeds separate panels, fixed .90/.95/.99 thresholds',
                 representative_objects=[0,4],representative_rule='smallest original A ID0 and B ID4 in cell0, same IDs for every seed',
                 representative_targets=['Crebar','Damage'],local_zoom_ages=[25,40],no_outcome_selection=True),
    units='simulation units for variables; conventional model months for age',
    implementation_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
    environment=dict(python=sys.version,numpy=importlib.metadata.version('numpy'),pandas=importlib.metadata.version('pandas'),matplotlib=importlib.metadata.version('matplotlib')))
write(OUT/'extension_config.json',config)
(OUT/'extension_config.sha256').write_text(sha(OUT/'extension_config.json')+'  extension_config.json\n',encoding='utf-8')
print(json.dumps(dict(source=str(REC),protected_files=len(manifest),config_sha256=sha(OUT/'extension_config.json'),ready=True)),flush=True)

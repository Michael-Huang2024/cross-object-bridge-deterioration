"""Stage4A single entry: no simulator imports, no models, no formal value loads."""
from design_common import *
import precheck as pc
from causal_interface_check import run as causal_run
import sys,importlib.metadata
from datetime import datetime
OUT=output_arg();OUT.mkdir(parents=True,exist_ok=True)
assert not (OUT/'candidate_design_config.json').exists(),'Use a NEW output version; no overwrite'
# Inherit completed audit evidence; only hash bytes of formal numeric sources.
for path in [ROOT/'outputs/extended_incomplete_audit/20261004_175741_ET/audit_status.json',ROOT/'outputs/extended_incomplete_recovery/20261004_182758_ET/recovery_status.json',SOURCE/'extension_status.json']:read(path)
assert read(SOURCE/'extension_status.json')['structurally_ready_for_future_scenario_design']
assert sha(SOURCE/'extension_config.json')==(SOURCE/'extension_config.sha256').read_text().split()[0]
protected={}
for r in pd.read_csv(SOURCE/'source_hash_final_checks.csv').to_dict('records'):protected[r['path']]=r['sha256_after']
for r in pd.read_csv(SOURCE/'output_manifest_sha256.csv').to_dict('records'):protected[r['path']]=r['sha256']
protected[str(SOURCE/'output_manifest_sha256.csv')]=sha(SOURCE/'output_manifest_sha256.csv')
manifest=[]
for p,h in protected.items():
 actual=sha(p);manifest.append(dict(path=p,expected_sha256=h,sha256_before=actual,passed=actual==h))
csvwrite(OUT/'protected_source_manifest.csv',manifest);assert all(r['passed'] for r in manifest),'Source hash mismatch - no masks generated'
cfg=dict(version='stage4a-common-heterogeneous-v1',created_at=datetime.now().astimezone().isoformat(),source_root=str(SOURCE),source_config_sha256=sha(SOURCE/'extension_config.json'),source_manifest_sha256=sha(OUT/'protected_source_manifest.csv'),formal_seeds=SEEDS[1:],development_seed=101,channels=CHANNELS,targets=CHANNELS[2:],horizons_model_months=[1,2,3],candidate_history_months=[5,24,36,60],scenarios=scenarios(),
 research_priority='D00 is ONE common heterogeneous database per population, not separate homogeneous cohorts; explanatory conditions optional. Five seeds are distinct populations.',
 inherited_limits=['synthetic model months, not calibrated bridge ages','formal full source reconstructed with only historical subset verification','hidden complete noisy prefix rebuilt','Stage3 formal long-term generator diagnostics were already viewed; this is not design before any formal data inspection','Damage saturation and annual season aliasing retained; no age selection by outcome'],
 rng=dict(algorithm='PCG64',development_namespace=504101,formal_namespace=504500,entropy='[namespace,dataset_seed,stream_id]',streams={'age':11,'interval':12,'reserved_restricted_pair':13,'channel_count':14,'phase_uniform':15,'point_uniform':16,'block_start_uniform':17,'point_severity':18,'block_presence':19,'wrong_cell':31,'object_channel_permutation':'1000+original_object_id'},coupling='same arrays reused for all explanatory conditions; point thresholds0.2/0.5 nested; first2 subset of first3 in channel permutation; never redraw to ensure donor'),
 allocation=dict(age_bands=[[1,240],[241,480],[481,720]],record_months=240,intervals=[1,6,12],interval_shares='balanced thirds by partition/kind',point_probabilities=[0,.2,.5],point_shares='balanced thirds by partition/kind',block_months=60,block_presence='balanced halves by partition/kind',variable_counts=[2,3],variable_count_shares='balanced halves by partition/kind',variable_combinations='uniform object-wise permutation of five channels, take first k; fixed across all720 months'),
 recommendation_rule='For D00 seed101 only, compute worst measured-channel fraction with >=2 history observations across nonempty interval x point-probability strata, including block losses. Choose shortest candidate within90% of best worst-stratum coverage. No outcome data used.',
 query_rule='B objects; monthly origin age a; [a-L+1,a] and targets a+1,a+2,a+3 all inside object record; do not exclude zero history/donor; identical per-method queries. Retain global query universe a=L..717 plus eligibility and intersections for cross-condition comparisons.',
 input_rule='five variable causal last values within L-month history; observed mask, recency/L, never-in-window flags, age/720, known schedule; no history compression; initial missing values standardized0; no backfill/interpolation',
 reference_rule='all other9 same-cell objects (4A+5B for B target), any actually measured channel; last visible sample per donor/channel in [origin-L+1,origin]; median normalized value,count/9,median staleness/L,missing flag. Wrong-cell same-partition cycle excludes corresponding original B slot for9 potential donors; actual availability not exactly matched.',
 arms=['SELF_AVAILABLE','MATCHED_BASKET','WRONG_PARTITION_SAFE','PERSISTENCE_UNTRAINED'],
 age_input_required=True,training_label_rule='scenario actual visible B target at each horizon only; absent labels never source-filled; zero-label windows excluded from loss only',evaluation_rule='isolated evaluator reads complete noisy only for fixed test queries; cannot feed inputs/train/validation selection',
 loss_recommendation='masked RMSE averaged equally over3 targets x3 horizons, each denominator counts only visible label slots; zero support fails epoch validation metric, not fabricated supervision',
 training_settings='future adaptation only; retain existing hyperparameters/budget unless later explicitly authorized; no training in Stage4A',
 source_reads_allowed=dict(formal=['hash bytes','object_inventory metadata/static','partitions metadata'],development=['same metadata','seed101 noisy for causal preprocessing tests only']),
 environment=dict(python=sys.version,numpy=importlib.metadata.version('numpy'),pandas=importlib.metadata.version('pandas'),pytorch_forecasting=importlib.metadata.version('pytorch-forecasting')))
write(OUT/'candidate_design_config.json',cfg);(OUT/'candidate_design_config.sha256').write_text(sha(OUT/'candidate_design_config.json')+'\n')
csvwrite(OUT/'scenario_matrix.csv',cfg['scenarios'])
df=metadata(101);r=base_random(101,df,cfg);core=build_masks(cfg['scenarios'][0],df,r)
coverage=[]
for L in cfg['candidate_history_months']:
 cov,_=pc.analyze(101,cfg['scenarios'][0],df,core,L,donors=False);coverage.extend(cov)
csvwrite(OUT/'development_window_strata.csv',coverage)
worst={L:min(row['two_plus_fraction_measured_channels'] for row in coverage if row['history_months']==L and row['windows']) for L in cfg['candidate_history_months']}
best=max(worst.values());L=min(k for k,v in worst.items() if v>=.9*best)
recommended=dict(cfg,selected_history_months=L,development_coverage_worst=worst,recommendation_max_coverage=best,frozen_after_development_at=datetime.now().astimezone().isoformat(),formal_masks_generated_yet=False)
recommended['implementation_sha256']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
write(OUT/'recommended_design_config.json',recommended);(OUT/'recommended_design_config.sha256').write_text(sha(OUT/'recommended_design_config.json')+'\n')
print('Frozen recommended L',L,'development worst coverage',worst,flush=True)
checks=causal_run(OUT,recommended,df,core,L);assert all(t['passed'] for t in checks)
decisions=[dict(order=1,decision='Replace initial unexecuted12-independent-scenario draft with common database priority',basis='User highest-priority clarification; no masks/values/results generated under old draft'),dict(order=2,decision='Seven conditions: one core, five explanatory, one long reference',basis='Minimal one-factor-off attribution without all-factor grid; only D00 mandatory for central question'),dict(order=3,decision=f'Unified history {L} months',basis=json.dumps(worst)+'; predefined90%-of-best mask-only rule, no forecast performance'),dict(order=4,decision='All9 other cell objects can donate, A/B identities retained',basis='Core heterogeneous protocols include B measured AB and A measured XYZ; using only old A pool would unnecessarily discard complementary observed records'),dict(order=5,decision='Original task three targets x future1/2/3 MODEL MONTHS',basis='continuity; annual schedules give sparse monthly supervision, not three future inspections'),dict(order=6,decision='Wrong-cell availability differences measured, not claimed exactly controlled',basis='same partition, derangement,9 potential donors and same kind mix; no value-based matching or repeated maps'),dict(order=7,decision='Partial target labels require separate finite input/label-mask transport and loss adaptation',basis='local installed TFT source inspection; no model code changed')]
csvwrite(OUT/'design_decisions.csv',decisions)
for seed in SEEDS:
 df=metadata(seed);r=base_random(seed,df,recommended);qsets={}
 part_by_cell=df.groupby('cell').partition.first()
 csvwrite(OUT/f'wrong_cell_mapping_{seed}.csv',[dict(seed=seed,target_cell=c,source_cell=int(r['wrong_cell'][c]),partition=part_by_cell[c],pool='nine objects excluding same original B slot; actual availability may differ') for c in range(50)])
 for sc in recommended['scenarios']:
  m=build_masks(sc,df,r);plans=pc.export_masks(OUT,seed,sc,df,m,L);pc.validate(seed,sc,df,m);pc.describe_masks(seed,sc,df,m)
  _,q=pc.analyze(seed,sc,df,m,L,donors=True,phase='recommended_development' if seed==101 else 'formal_metadata_only');qsets[sc['id']]=q
  if sc['id']=='D00':
   keys=['partition','kind','record_start','record_end','interval','point_probability','block_months','measured_count','measured_variables']
   g=plans.groupby(keys,dropna=False).size().reset_index(name='objects');g['seed']=seed;pc.TABLES['record_type_summary'].extend(g.to_dict('records'))
   # Common uniforms demonstrate nested severity and channel selections; metadata only.
   pc.TABLES['scenario_checks'].append(dict(seed=seed,scenario='D00',check='nested_point_uniforms_20_within50_and_first2within3',passed=bool(np.all((r['point_u']<.2)<=(r['point_u']<.5)) and all(set(row[:2])<=set(row[:3]) for row in r['channel_order']))))
  print(seed,sc['id'],'mask/window/donor counts complete',flush=True)
 for name,q in qsets.items():
  for part in ['train','validation','test']:
   mask=(df.partition.to_numpy()[:,None]==part);a=q&mask;b=qsets['D00']&mask
   pc.TABLES['query_overlap'].append(dict(seed=seed,scenario=name,control='D00',partition=part,scenario_queries=int(a.sum()),core_queries=int(b.sum()),common_queries=int((a&b).sum()),union_queries=int((a|b).sum()),comparison_warning='Age composition differs; report shared query subset separately, do not compare pooled errors as pure missingness effect' if name in ['E01','R00'] else 'same per-method queries'))
pc.flush(OUT)
write(OUT/'run_checkpoint.json',dict(completed=True,selected_history=L,formal_numeric_values_loaded=False,seed101_preprocessing_checks=len(checks),candidate_sha256=sha(OUT/'candidate_design_config.json'),recommended_sha256=sha(OUT/'recommended_design_config.json')))
print('Mask prechecks finished. Run write_report.py to finalize protected-file checks and reports.',flush=True)

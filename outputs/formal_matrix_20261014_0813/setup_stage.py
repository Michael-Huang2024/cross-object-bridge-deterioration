from common import *
import shutil,subprocess
SOURCE=ROOT/'outputs/unattended_formal_20261013_2235';DIAG=ROOT/'outputs/stability_diagnosis_20261014'
def main():
 assert not (O/'protocol.json').exists(),'Already frozen'
 start=json.loads((O/'stage_start.json').read_text(encoding='utf-8-sig'));cfg=read(SOURCE/'protocol.json')
 prior=read(SOURCE/'final_delivery_review.json')['elapsed_seconds_including_delivery_review']+read(DIAG/'completion.json')['elapsed_seconds'];assert abs(prior-start['prior_active_seconds'])<.001
 manifest=read(SOURCE/'run_manifest.json');assert len(manifest)==54
 hashes=read(SOURCE/'input_hashes.json')
 for name,h in hashes.items():assert sha(name)==h,name
 for name,h in read(SOURCE/'frozen_code_hashes.json').items():assert sha(SOURCE/name)==h
 for name in ['continuation_decision.json','convergence_checks.csv','run_manifest.json','protocol.json','PAPER2_UNATTENDED_TRAINING_REPORT_ZH.md']:
  (O/'provenance').mkdir(exist_ok=True);shutil.copy2(SOURCE/name,O/'provenance'/name);hashes[str(SOURCE/name)]=sha(SOURCE/name)
 for name in ['formal_protocol_proposal.json','completion.json','PAPER2_STABILITY_DIAGNOSIS_AND_FORMAL_PLAN_ZH.md']:
  shutil.copy2(DIAG/name,O/'provenance'/name);hashes[str(DIAG/name)]=sha(DIAG/name)
 for r in manifest:
  if r['status']=='complete':
   assert r['stage']=='precheck';r.update(reused=True,stage='reused',source_run=str(SOURCE/'runs'/r['run']))
   folder=O/'runs'/r['run'];folder.mkdir(parents=True,exist_ok=True)
   for name in ['best.pt','last.pt','state.json','complete.json']:shutil.copy2(SOURCE/'runs'/r['run']/name,folder/name)
   (O/'predictions').mkdir(exist_ok=True);shutil.copy2(SOURCE/'predictions'/(r['run']+'.npz'),O/'predictions'/(r['run']+'.npz'))
   assert sha(folder/'best.pt')==r['best_sha256'] and sha(O/'predictions'/(r['run']+'.npz'))==r['prediction_sha256']
   hashes[str(SOURCE/'runs'/r['run']/'last.pt')]=sha(SOURCE/'runs'/r['run']/'last.pt')
   r['current_stage_training_seconds']=0
  else:assert r['status']=='pending';r.update(reused=False,stage='formal')
 for name,h in read(PILOT/'data_hashes.json').items():
  if any(s in name for s in ['normal07_r1_','normal07_r2_']):assert sha(PILOT/name)==h;hashes[str(PILOT/name)]=h
 for p in (O/'statistics').glob('normal*.json'):hashes[str(p)]=sha(p)
 cfg.update(stage='approved_remaining48',frozen_at=now(),started_epoch=start['started_epoch'],started_at=start['started_at'],prior_active_seconds=prior,budget_seconds=37800,hard_cumulative_seconds=37800,reserve_evaluation_report_seconds=1800,status_interval_seconds=900,management='Explicit user approval after stability audit. Original B failure preserved;1% diagnostic only, no automatic benefit/stability gate.',selection_example_rule='Per scenario/training_seed/model/variable/horizon, first valid point sorted by object_id,forecast_origin,target_time; no error-based selection.',max_transient_retries=1)
 cfg.pop('deadline_epoch',None);cfg['runs']=[{k:r[k] for k in ['run','scenario','noise_seed','training_seed','model','stage','reused']} for r in manifest]
 cfg['historical_gate_rules']=cfg.pop('gates');cfg['convergence']['gate_B']='Diagnostic only in this explicitly approved stage; original failure preserved.'
 cfg['stop_policy']='Budget, numerical/data/protocol error, or repeated transient failure; never stop for negative performance or the historical1% flag.';cfg['min_delta']=0
 write('protocol.json',cfg);write('run_manifest.json',manifest);write('input_hashes.json',hashes)
 shutil.copy2(SOURCE/'training_log.jsonl',O/'training_log.jsonl')
 write('authorization.json',dict(time=now(),remaining48_approved=True,source_diagnosis=str(DIAG),source_precheck=str(SOURCE),prior_B_rewritten=False,original_B_failed=True,training_rule_changed=False,hard_cumulative_seconds=37800,prior_active_seconds=prior,exclude_overnight_idle=True,test_evaluation=False,gpu='physical CUDA device0 RTX4060',approved_combinations=48))
 write('frozen_code_hashes.json',{p.name:sha(p) for p in list(O.glob('*.py'))+[O/'protocol.json',O/'authorization.json',O/'feature_schema.json']})
 print('FROZEN',sum(r['reused'] for r in manifest),'reused;',sum(not r['reused'] for r in manifest),'new')
if __name__=='__main__':main()

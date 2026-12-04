"""Detached single-GPU local controller. This process owns scheduling and finalization."""
from common import *
import subprocess,traceback,msvcrt,shutil
from datetime import timedelta

LOCK=ROOT/'outputs/.paper2_gpu_queue.lock'
CHILD=None;CURRENT='startup';ERROR=None;BOOT=0.;BASE=0.;LAST_STATUS=0.;FINALIZING=False

def append(name,event):
 with (O/name).open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now())|event,ensure_ascii=False)+'\n')
def active():return BASE+time.monotonic()-BOOT
def update_status(force=False):
 global LAST_STATUS
 cfg=read('protocol.json');a=active();cumulative=cfg['prior_active_seconds']+a
 write('budget_ledger.json',dict(time=now(),epoch=time.time(),pid=os.getpid(),stage_active_seconds=a,cumulative_active_seconds=cumulative,hard_seconds=37800,remaining_seconds=max(0,37800-cumulative),phase=CURRENT))
 if not force and time.monotonic()-LAST_STATUS<900:return
 manifest=read('run_manifest.json');done=[r for r in manifest if r['status']=='complete'];pending=[r for r in manifest if r['status']!='complete'];unit=.1869615640000302
 fresh=[r for r in done if not r.get('reused')]
 if fresh:unit=max(unit,max(r['seconds']/r['updates'] for r in fresh))
 remaining_updates=sum(max(0,3000-r.get('updates',0)) for r in pending)
 upper=remaining_updates*unit*1.15+1800
 expected=sum(max(0,{'G0':1550,'G5-noRef':2800,'G5':2700}[r['model']]-r.get('updates',0))*.179 for r in pending)+1800
 state=read('status.json') if (O/'status.json').exists() else {}
 data=dict(time=now(),controller_pid=os.getpid(),training_or_stage_pid=CHILD.pid if CHILD and CHILD.poll() is None else None,phase=CURRENT,current_run=state.get('run'),current_updates=state.get('updates'),planned=54,reused=sum(r.get('reused',False) for r in done),new_complete=sum(not r.get('reused',False) for r in done),complete=len(done),failed=sum(r['status']=='failed' for r in manifest),unfinished=len(pending),cumulative_active_seconds=cumulative,stage_active_seconds=a,remaining_budget_seconds=max(0,37800-cumulative),estimated_remaining_seconds=expected,conservative_remaining_seconds=upper,estimated_finish=(datetime.now(ZoneInfo('America/New_York'))+timedelta(seconds=expected)).isoformat(),conservative_finish=(datetime.now(ZoneInfo('America/New_York'))+timedelta(seconds=upper)).isoformat(),error=ERROR,status_interval_seconds=900)
 write('status_15min.json',data);append('status_history.jsonl',data);LAST_STATUS=time.monotonic()

def run_process(name,args,training=False):
 global CHILD,CURRENT
 CURRENT=name;(O/'logs').mkdir(exist_ok=True);log=O/'logs'/(name+'.log');started=time.monotonic();stopping=None
 with log.open('a',encoding='utf-8') as out:
  CHILD=subprocess.Popen([sys.executable,'-X','utf8','-B',str(O/args[0]),*args[1:]],cwd=O,stdout=out,stderr=subprocess.STDOUT,env=os.environ.copy())
  write('current_process.json',dict(time=now(),controller_pid=os.getpid(),pid=CHILD.pid,phase=name,training=training,log=str(log)))
  append('controller_events.jsonl',dict(event='process_start',phase=name,pid=CHILD.pid,log=str(log)));update_status(True)
  while True:
   try:code=CHILD.wait(timeout=60);break
   except subprocess.TimeoutExpired:
    update_status()
    remaining=37800-read('protocol.json')['prior_active_seconds']-active()
    if training and remaining<=1800 and stopping is None:
     write('stop_requested.json',dict(time=now(),reason='Reserved evaluation/report time reached'));stopping=time.monotonic()
    if (stopping is not None and time.monotonic()-stopping>120) or (not training and remaining<240 and name!='final_report') or (name=='final_report' and remaining<60):
     CHILD.terminate();code=CHILD.wait(timeout=30);append('controller_events.jsonl',dict(event='budget_watchdog_terminate',phase=name,pid=CHILD.pid));break
  append('controller_events.jsonl',dict(event='process_exit',phase=name,pid=CHILD.pid,exit_code=code,seconds=time.monotonic()-started));update_status(True)
  return code

def fallback_report(error):
 manifest=read('run_manifest.json');done=[r for r in manifest if r['status']=='complete']
 text=f'# PAPER2 正式矩阵报告\n\n自动收尾遇到异常，原始产物保留。\n\n计划54，复用6，新完成{sum(not r.get("reused",False) for r in done)}，总完成{len(done)}，失败{sum(r["status"]=="failed" for r in manifest)}，未完成{sum(r["status"] not in ["complete","failed"] for r in manifest)}。\n\n原因：{error}\n\n未能核验的指标不填造。检查run_manifest.json、logs和final_status.json；测试未读取，原B失败未改写。\n'
 (O/'PAPER2_FORMAL_MATRIX_REPORT_ZH.md').write_text(text,encoding='utf-8')

def main():
 global BOOT,BASE,CURRENT,ERROR,FINALIZING
 lock=LOCK.open('a+b')
 if lock.tell()==0:lock.write(b'0');lock.flush()
 lock.seek(0)
 try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 except OSError:print('Another Paper2 controller owns the GPU queue lock',flush=True);return 11
 if (O/'final_status.json').exists():print('Final status exists; no automatic restart',flush=True);lock.close();return 0
 BOOT=time.monotonic();cfg=read('protocol.json')
 if (O/'budget_ledger.json').exists():
  old=read('budget_ledger.json');BASE=old['stage_active_seconds']+60
  append('controller_events.jsonl',dict(event='controller_restart',previous_pid=old['pid'],unclean_shutdown_conservative_seconds=60,excluded_idle_seconds=max(0,time.time()-old['epoch']-60)))
 else:BASE=max(0,time.time()-cfg['started_epoch'])
 write('controller_identity.json',dict(time=now(),pid=os.getpid(),python=sys.executable,lock=str(LOCK),detached=True))
 write('live_limits.json',dict(time=now(),training_stop_epoch=time.time()+max(0,37800-cfg['prior_active_seconds']-BASE-1800),hard_stop_epoch=time.time()+max(0,37800-cfg['prior_active_seconds']-BASE),basis='cumulative active work; old wall-clock deadline is not used'))
 terminal_reason='complete'
 try:
  # The OS lock prevents duplicate controllers; independently detect orphan workers.
  query="$me="+str(os.getpid())+"; Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $me -and $_.Name -match '^python(w)?\\.exe$' -and $_.CommandLine -match 'P2_0927_01|unattended.py|runtime.py' } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
  existing=subprocess.check_output(['powershell','-NoProfile','-Command',query],text=True).strip()
  if existing:raise RuntimeError('Existing project Python process; refusing duplicate GPU queue: '+existing)
  for name,h in read('frozen_code_hashes.json').items():assert sha(O/name)==h,name
  for name,h in read('input_hashes.json').items():assert sha(name)==h,name
  if run_process('gpu_preflight',['gpu_check.py']):raise RuntimeError('RTX4060/CUDA preflight failed; no CPU fallback')
  if not (O/'remaining_preparation_complete.json').exists():
   if run_process('prepare_remaining',['prepare_remaining.py']):raise RuntimeError('Data preparation failed')
  for name,h in read('formal_input_hashes.json').items():assert sha(name)==h,name
  manifest=read('run_manifest.json');groups=[]
  for r in manifest:
   key=(r['scenario'],r['training_seed'])
   if not r.get('reused') and key not in groups:groups.append(key)
  for scenario,seed in groups:
   manifest=read('run_manifest.json');group=[r for r in manifest if r['scenario']==scenario and r['training_seed']==seed]
   if all(r['status']=='complete' for r in group):
    for r in group:assert sha(O/'runs'/r['run']/'best.pt')==r['best_sha256'] and sha(O/'predictions'/(r['run']+'.npz'))==r['prediction_sha256']
    continue
   completed=[r for r in manifest if r['status']=='complete' and not r.get('reused')]
   unit=max([.1869615640000302]+[r['seconds']/r['updates'] for r in completed]);cost=sum(3000-r.get('updates',0) for r in group if r['status']!='complete')*unit*1.15+45
   remaining=37800-cfg['prior_active_seconds']-active()
   if remaining<cost+1800:
    terminal_reason='budget_stop_before_complete_triplet';append('controller_events.jsonl',dict(event=terminal_reason,group=[scenario,seed],remaining_seconds=remaining,group_max_estimate=cost));break
   for attempt in range(2):
    code=run_process(f'train_{scenario}_t{seed}_attempt{attempt+1}',['worker.py',scenario,str(seed)],training=True)
    if code==0:break
    if code==20:terminal_reason='budget_pause_at_validation_boundary';break
    if code==75 and attempt==0:
     archive=O/'transient_failure_archive'/f'{scenario}_t{seed}_attempt1';archive.mkdir(parents=True,exist_ok=True)
     for item in read('run_manifest.json'):
      if item['scenario']==scenario and item['training_seed']==seed:
       for filename in ['failure.pt','failure.json']:
        src=O/'runs'/item['run']/filename
        if src.exists():shutil.copy2(src,archive/(item['model']+'_'+filename))
     if (O/'worker_failure.json').exists():shutil.copy2(O/'worker_failure.json',archive/'worker_failure.json')
     append('controller_events.jsonl',dict(event='single_transient_retry',group=[scenario,seed],attempt=1));continue
    raise RuntimeError(f'Training group {scenario}/{seed} exited {code}; no protocol changes or performance-based retry')
   if code==20:break
 except Exception:
  ERROR=traceback.format_exc();terminal_reason='failure';write('controller_failure.json',dict(time=now(),error=ERROR));print(ERROR,flush=True)
 finally:
  FINALIZING=True;CURRENT='finalizing';write('termination_reason.json',dict(time=now(),reason=terminal_reason,error=ERROR));update_status(True)
  try:
   if run_process('validation_evaluation',['evaluate.py']):raise RuntimeError('Validation evaluation failed')
   if run_process('independent_recompute',['recompute.py']):raise RuntimeError('Independent metric recomputation failed')
   if run_process('final_diagnostics',['final_diagnostics.py']):raise RuntimeError('Diagnostics failed')
  except Exception:
   err=traceback.format_exc();ERROR=(ERROR or '')+'\n'+err;write('evaluation_failure.json',dict(time=now(),error=err))
  try:
   if run_process('final_report',['formal_report.py']):raise RuntimeError('Report generator failed')
  except Exception:
   ERROR=(ERROR or '')+'\n'+traceback.format_exc();fallback_report(ERROR)
  CURRENT='terminal';update_status(True);m=read('run_manifest.json')
  final=dict(time=now(),controller_pid=os.getpid(),planned=54,reused=sum(r.get('reused',False) and r['status']=='complete' for r in m),new_complete=sum(not r.get('reused',False) and r['status']=='complete' for r in m),completed=sum(r['status']=='complete' for r in m),failed=sum(r['status']=='failed' for r in m),unfinished=sum(r['status'] not in ['complete','failed'] for r in m),reason=terminal_reason,error=ERROR,cumulative_active_seconds=cfg['prior_active_seconds']+active(),stage_active_seconds=active(),test_evaluations=0,report=str(O/'PAPER2_FORMAL_MATRIX_REPORT_ZH.md'))
  write('final_status.json',final)
  # Package final status too; cheap packaging runs in this controller, no extra model calls.
  try:
   from formal_report import package
   package()
  except Exception:write('packaging_failure.json',dict(time=now(),error=traceback.format_exc()))
  lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close();print(json.dumps(final,ensure_ascii=False),flush=True)
 return 0 if ERROR is None else 1
if __name__=='__main__':sys.exit(main())

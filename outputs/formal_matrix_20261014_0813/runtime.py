"""GPU execution only. Never imports clean-label preparation or evaluation."""
from train import *
import shutil
class BudgetPause(Exception):pass
ACTIVE_RUN=''
GPU_EVIDENCE=set()

def object_score(p,c):
 e=np.where(c['mask'],p.astype(float)-c['target'],0);result=[]
 for i in np.unique(c['object_id']):
  k=c['object_id']==i;den=c['mask'][k].sum((0,1));result.append(np.divide((e[k]**2).sum((0,1)),den,out=np.full(3,np.nan),where=den>0))
 return float(np.sqrt(np.nanmean(result,axis=0)).mean())

def safe_step(m,opt,c,u,stats,s):
 cycle,pos=divmod(u-1,math.ceil(len(c['object_id'])/128));k=order(len(c['object_id']),cycle,s)[pos*128:(pos+1)*128]
 m.train();x,y,mask,_=pack(batch(c,k),stats)
 assert next(m.parameters()).device.type=='cuda' and x['encoder_cont'].device.type=='cuda' and y.device.type=='cuda'
 assert 'RTX 4060' in torch.cuda.get_device_name(0)
 if ACTIVE_RUN not in GPU_EVIDENCE:
  evidence=dict(time=now(),pid=os.getpid(),run=ACTIVE_RUN,update=u,gpu=torch.cuda.get_device_name(0),model_device=str(next(m.parameters()).device),encoder_device=str(x['encoder_cont'].device),target_device=str(y.device),dtype=str(x['encoder_cont'].dtype),amp=False)
  with (O/'gpu_training_evidence.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(evidence)+'\n')
  GPU_EVIDENCE.add(ACTIVE_RUN)
 opt.zero_grad(set_to_none=True);p=predict(m,x);loss=lossfn(p,y,mask)
 assert mask.any() and torch.isfinite(loss) and torch.isfinite(p).all()
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True);opt.step()
 return float(loss.detach()),len(k),int(mask.sum()),float(norm)

def validate_checkpoint(path,m,opt):
 cp=torch.load(path,map_location='cuda',weights_only=False)
 assert set(cp)>=set(['model','optimizer','rng','state'])
 assert set(cp['rng'])==set(['python','numpy','torch','cuda'])
 assert cp['state']['updates']>=100 and cp['state']['updates']%100==0
 m.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);restore(cp['rng'])
 assert opt.param_groups[0]['lr']==.001 and opt.param_groups[0]['weight_decay']==0
 steps=[]
 for st in opt.state.values():
  for val in st.values():
   if isinstance(val,torch.Tensor):assert torch.isfinite(val).all()
  steps.append(int(st['step']))
 assert steps and min(steps)==max(steps)==cp['state']['updates']
 rr=rng();assert torch.equal(rr['torch'],cp['rng']['torch'].cpu())
 assert all(torch.equal(a,b.cpu()) for a,b in zip(rr['cuda'],cp['rng']['cuda']))
 return cp

def benchmark():
 cfg=read('protocol.json');rows=[];checks=[]
 for row in read('run_manifest.json'):
  if row['stage']!='precheck':continue
  c=cache(row['scenario'],'train',row['model']);v=cache(row['scenario'],'validation',row['model']);stats=read('statistics/'+row['scenario']+'.json');m,opt=build(row['training_seed'])
  try:
   cp=validate_checkpoint(row['resume_source'],m,opt);assert cp['state']['updates']==600
   checks.append(dict(run=row['run'],passed=True,optimizer_min_step=600,optimizer_max_step=600,python_numpy_torch_cuda_rng=True,last_not_best=True))
  except Exception:
   # A damaged checkpoint is never silently repaired or used for warm-start.
   row['resume_rejected']=traceback.format_exc();row['resume_from_update']=0
   raise
  if row['repeat']==1:
   times=[]
   for u in range(601,626):
    torch.cuda.synchronize();t=time.perf_counter();safe_step(m,opt,c,u,stats,row['training_seed']);torch.cuda.synchronize()
    if u>605:times.append(time.perf_counter()-t)
   t=time.perf_counter();p=inference(m,v,stats);torch.cuda.synchronize();vt=time.perf_counter()-t
   assert np.isfinite(p).all()
   rows.append(dict(model=row['model'],median_update_seconds=float(np.median(times)),p90_update_seconds=float(np.quantile(times,.9)),validation_seconds=vt))
  del m,opt,cp;torch.cuda.empty_cache()
 csv('checkpoint_validation.csv',checks);csv('benchmark.csv',rows)
 unit=max(r['p90_update_seconds']+r['validation_seconds']/100 for r in rows)
 remaining=54*3000-6*600;elapsed=time.time()-cfg['started_epoch']
 estimate=elapsed+remaining*unit*cfg['runtime_margin']+cfg['reserve_evaluation_report_seconds']+cfg['reserve_new_cache_seconds']
 write('timing_plan.json',dict(measured_at=now(),seconds_per_update_including_validation=unit,remaining_updates=remaining,precheck_seconds=6*2400*unit,elapsed_seconds=elapsed,estimated_total_seconds=estimate,budget_seconds=36000,margin=cfg['runtime_margin'],initial_E=estimate<=36000,discarded_benchmark_updates=75,benchmark_weights_never_used=True))
 write('environment_runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),numpy=np.__version__,pandas=pd.__version__,threads=torch.get_num_threads(),known_nondeterministic_operator='upsample_linear1d_backward_out_cuda'))
 print('BENCHMARK_COMPLETE',json.dumps(read('timing_plan.json')),flush=True)

def run_one(row,manifest):
 global ACTIVE_RUN
 ACTIVE_RUN=row['run']
 cfg=read('protocol.json');folder=O/'runs'/row['run'];folder.mkdir(parents=True,exist_ok=True)
 if row['status']=='complete':
  assert sha(folder/'best.pt')==row['best_sha256'] and sha(O/'predictions'/(row['run']+'.npz'))==row['prediction_sha256'];return
 c=cache(row['scenario'],'train',row['model']);v=cache(row['scenario'],'validation',row['model']);stats=read('statistics/'+row['scenario']+'.json');m,opt=build(row['training_seed'])
 state=dict(updates=0,best_update=0,best_score=None,bad=0,seconds=0.,presentations=0,label_presentations=0,started=now())
 try:
  if not (folder/'last.pt').exists() and row.get('resume_from_update')==600:
   shutil.copy2(row['resume_source'],folder/'last.pt');shutil.copy2(row['resume_best_source'],folder/'best.pt')
  if (folder/'last.pt').exists():
   cp=validate_checkpoint(folder/'last.pt',m,opt);state=cp['state'];del cp
  else:seed(int(np.random.SeedSequence([row['training_seed'],87]).generate_state(1)[0]))
  row.update(status='training',task_started=now());write('run_manifest.json',manifest)
  print('RUN_START',row['run'],state['updates'],flush=True)
  while state['updates']<3000 and not(state['updates']>=cfg['min_updates'] and state['bad']>=cfg['patience']):
   if (O/'stop_requested.json').exists() or time.time()+60>read('live_limits.json')['training_stop_epoch']:
    raise BudgetPause('Budget reserve reached; retain last validated checkpoint and do not label complete.')
   t=time.perf_counter();losses=[];norms=[]
   for u in range(state['updates']+1,min(state['updates']+100,3000)+1):
    loss,n,nl,norm=safe_step(m,opt,c,u,stats,row['training_seed']);losses.append(loss);norms.append(norm);state['updates']=u;state['presentations']+=n;state['label_presentations']+=nl
   p=inference(m,v,stats);val=score(p,v);oval=object_score(p,v);assert np.isfinite([val,oval]).all();state['seconds']+=time.perf_counter()-t
   if state['best_score'] is None or val<state['best_score']:
    state.update(best_score=val,best_update=state['updates'],bad=0);checkpoint(folder/'best.pt',m,opt,state)
   else:state['bad']+=1
   checkpoint(folder/'last.pt',m,opt,state);write(folder/'state.json',state)
   event=dict(time=now(),pid=os.getpid(),cuda_device=0,run=row['run'],mean_batch_loss=float(np.mean(losses)),gradient_norm_max=float(max(norms)),gradient_norm_mean=float(np.mean(norms)),validation_score=val,object_equal_standardized_score=oval,historical_prefix=False,**state)
   with (O/'training_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')
   write('status.json',dict(time=now(),run=row['run'],completed=sum(x['status']=='complete' for x in manifest),total=54,**state))
  cp=torch.load(folder/'best.pt',map_location='cuda',weights_only=False);m.load_state_dict(cp['model']);p=inference(m,v,stats);assert abs(score(p,v)-state['best_score'])<1e-10
  sc=np.array(stats['target']);dest=O/'predictions';dest.mkdir(exist_ok=True)
  np.savez_compressed(dest/(row['run']+'.npz'),predicted_value=p.astype(float)*sc[:,1]+sc[:,0],observed_value=v['raw_target'],mask=v['mask'],object_id=v['object_id'],group_id=v['cell'],forecast_origin=v['forecast_origin'],horizon=HS)
  row.update(status='complete',**state,finished=now(),best_sha256=sha(folder/'best.pt'),prediction_sha256=sha(dest/(row['run']+'.npz')),task_training_seconds=state['seconds']-row.get('historical_training_seconds',0),stop_reason='max_updates' if state['updates']==3000 else 'patience')
  write(folder/'complete.json',row);write('run_manifest.json',manifest);print('RUN_COMPLETE',row['run'],state['updates'],flush=True)
 except BudgetPause:
  row.update(status='budget_paused',updates=state['updates'],budget_pause_time=now());write('run_manifest.json',manifest)
  if state['updates']>0:checkpoint(folder/'last.pt',m,opt,state);write(folder/'state.json',state)
  raise
 except Exception:
  row.update(status='failed',error=traceback.format_exc());write('run_manifest.json',manifest)
  checkpoint(folder/'failure.pt',m,opt,state);write(folder/'failure.json',dict(time=now(),error=row['error'],state=state))
  raise
 finally:
  del m,opt;torch.cuda.empty_cache()

def run_stage(stage):
 manifest=read('run_manifest.json')
 for row in manifest:
  if row['stage']==stage:run_one(row,manifest)

def formal():
 cfg=read('protocol.json');decision=read('continuation_decision.json');assert decision['continue_formal']
 manifest=read('run_manifest.json');groups={}
 for row in manifest:
  if row['stage']=='formal':groups.setdefault((row['scenario'],row['training_seed']),[]).append(row)
 for key,group in groups.items():
  assert {r['model'] for r in group}=={'G0','G5-noRef','G5'}
  pending=[r for r in manifest if r['status']!='complete'];remaining=sum(3000 for r in pending)
  unit=max([decision['gates']['E']['conservative_unit_seconds']]+[r['task_training_seconds']/(r['updates']-r.get('resume_from_update',0)) for r in manifest if r['status']=='complete'])
  eta=time.time()-cfg['started_epoch']+remaining*unit*cfg['runtime_margin']+cfg['reserve_evaluation_report_seconds']
  if eta>36000:
   write('runtime_budget_stop.json',dict(time=now(),estimated_total_seconds=eta,budget_gap_seconds=eta-36000,reason='Do not start another complete triplet: remaining full matrix cannot fit. No reduced-seed completion claim.'));return
  for row in group:run_one(row,manifest)

if __name__=='__main__':
 if sys.argv[1]=='benchmark':benchmark()
 elif sys.argv[1]=='precheck':run_stage('precheck')
 elif sys.argv[1]=='formal':formal()

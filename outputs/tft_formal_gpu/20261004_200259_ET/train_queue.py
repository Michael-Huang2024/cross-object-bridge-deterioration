import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import time,random,copy,traceback,sys,argparse,subprocess,warnings,hashlib
from common_run import *
import torch
from torch.utils.data import TensorDataset,DataLoader
from adapter import create_model,pack,predict,mapping
from data_access import prepare
from progress_monitor import Monitor,LOCK

def atomic_torch(value,path):
 tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);os.replace(tmp,path)
def state_hash(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def rng_get():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def rng_set(r):random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])
def setup():
 assert torch.cuda.is_available(),'CUDA unavailable; forbidden CPU fallback'
 torch.cuda.set_device(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=True)
def loader(c,method,seed,epoch,training):
 order=np.random.Generator(np.random.PCG64(np.random.SeedSequence([505101,seed,epoch]))).permutation(len(c['target'])) if training else np.arange(len(c['target']))
 g=torch.Generator().manual_seed(int(np.random.SeedSequence([505103,seed,epoch,int(training)]).generate_state(1)[0]))
 dataset=TensorDataset(*[torch.from_numpy(c[k]) for k in ['encoder','decoder','static',method,'target','mask','window_id']])
 return DataLoader(dataset,batch_size=128,sampler=order.tolist(),num_workers=0,pin_memory=True,drop_last=False,generator=g),order
def sums(p,y,m):
 d=torch.where(m,p.double()-y.double(),0.);return (d*d).sum(0),m.sum(0)
def metric(s,n):
 assert np.all(n>0) and np.isfinite(s).all(),'Invalid pooled validation support/metric'
 return float(np.sqrt(s/n).mean())
def best_from_last(last,path):
 atomic_torch(dict(model_state=last['best_model_state'],seed=last['seed'],method=last['method'],epoch=last['best_epoch'],validation_metric=last['best_metric'],config_sha256=last['config_sha256'],feature_mapping=last['feature_mapping']),path)
def train_one(task,cache,stats,schema,monitor,cfg):
 seed=task['seed'];method=task['method'];folder=OUT/f'seed_{seed}'/method;folder.mkdir(parents=True,exist_ok=True)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.cuda.synchronize();start=time.perf_counter();model=create_model(schema);oc=model.configure_optimizers();opt=oc['optimizer'];scheduler=oc['lr_scheduler']['scheduler'];torch.cuda.synchronize()
 initial=state_hash(model);initsecs=time.perf_counter()-start
 seed_init_path=OUT/f'seed_{seed}'/'initialization.json'
 initial_record=dict(seed=seed,model_seed=seed,sha256=initial,parameters=sum(p.numel() for p in model.parameters()),adapter_sha256=sha(OUT/'adapter.py'))
 if seed_init_path.exists():assert read(seed_init_path)==initial_record,'Initial state/architecture mismatch'
 else:write(seed_init_path,initial_record)
 training_seed=int(np.random.SeedSequence([505102,seed]).generate_state(1)[0]);random.seed(training_seed);np.random.seed(training_seed);torch.manual_seed(training_seed);torch.cuda.manual_seed_all(training_seed)
 history=[];start_epoch=1;best=None;best_epoch=0;bad=0;best_weights=None;config_hash=sha(OUT/'formal_config.json');lastpath=folder/'last.pt'
 if lastpath.exists():
  last=torch.load(lastpath,map_location='cpu',weights_only=False)
  assert last['config_sha256']==config_hash and last['seed']==seed and last['method']==method and last['initial_weight_sha256']==initial
  model.load_state_dict(last['model_state']);opt.load_state_dict(last['optimizer_state']);scheduler.load_state_dict(last['scheduler_state']);rng_set(last['rng_state'])
  history=last['history'];start_epoch=last['epoch']+1;best=last['best_metric'];best_epoch=last['best_epoch'];bad=last['bad_epochs'];best_weights=last['best_model_state'];best_from_last(last,folder/'best.pt')
  timing_path=folder/f"epoch_{last['epoch']:03d}.json"
  if timing_path.exists():
   recorded=read(timing_path)['record'];assert recorded['validation_metric']==history[-1]['validation_metric'];history[-1]=recorded
  with (OUT/'recovery_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),seed=seed,method=method,restored_epoch=last['epoch'],rule='restore full committed epoch; replay only incomplete epoch; no selection among retries'))+'\n')
  del last
 with LOCK:task.update(status='running',initial_weight_sha256=initial,parameters=initial_record['parameters'],initialization_seconds=initsecs,training_seed=training_seed,last_completed_epoch=start_epoch-1,best_metric=best,best_epoch=best_epoch,bad_epochs=bad,recent_epoch_seconds=[x['epoch_total_seconds'] for x in history[-5:]])
 monitor.event('task_started_or_resumed');torch.cuda.reset_peak_memory_stats()
 if bad<10:
  for epoch in range(start_epoch,101):
   with LOCK:task['epoch']=epoch
   monitor.save();torch.cuda.synchronize();epochstart=time.perf_counter();model.train();ss=torch.zeros((3,3),device='cuda',dtype=torch.float64);nn=torch.zeros((3,3),device='cuda',dtype=torch.int64);seen=[];batches=[];updates=0;waiting=0.
   dl,order=loader(cache['train'],method,seed,epoch,True);it=iter(dl)
   while True:
    t=time.perf_counter()
    try:b=next(it)
    except StopIteration:break
    waiting+=time.perf_counter()-t;x,y,m,ids=pack(b,stats)
    assert all(p.is_cuda and p.dtype==torch.float32 for p in model.parameters()) and x['encoder_cont'].is_cuda and y.is_cuda and m.is_cuda
    seen.extend(ids.tolist())
    if not bool(m.any()):
     batches.append(dict(samples=len(y),labels=0,skipped=True));continue
    opt.zero_grad(set_to_none=True);p=predict(model,x);assert p.shape==(len(y),3,3) and torch.isfinite(p).all()
    loss,info=masked_rmse(p,y,m);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True);opt.step();updates+=1
    s,n=sums(p.detach(),y,m);ss+=s;nn+=n;batches.append(dict(samples=len(y),labels=int(m.sum()),loss=float(loss.detach()),gradient_norm=float(norm),skipped=False))
   torch.cuda.synchronize();trainseconds=time.perf_counter()-epochstart;train_sse=ss.cpu().numpy();train_n=nn.cpu().numpy()
   assert np.array_equal(seen,cache['train']['window_id'][order]) and len(seen)==len(cache['train']['target']) and updates==len(dl)
   t=time.perf_counter();model.eval();ss.zero_();nn.zero_();predictions=[];val_seen=[]
   with torch.no_grad():
    vd,_=loader(cache['validation'],method,seed,epoch,False)
    for b in vd:
     x,y,m,ids=pack(b,stats);p=predict(model,x);assert torch.isfinite(p).all();s,n=sums(p,y,m);ss+=s;nn+=n;predictions.append(p.cpu().numpy());val_seen.extend(ids.tolist())
   torch.cuda.synchronize();valseconds=time.perf_counter()-t;vs=ss.cpu().numpy();vn=nn.cpu().numpy();vp=np.concatenate(predictions);vm=cache['validation']['mask'];res=np.where(vm,vp.astype(np.float64)-cache['validation']['target'].astype(np.float64),0.)
   assert np.array_equal(val_seen,cache['validation']['window_id']) and np.array_equal(vn,vm.sum(0)) and np.allclose(vs,(res*res).sum(0),atol=1e-8,rtol=1e-12)
   score=metric(vs,vn);improved=best is None or score<best
   if improved:best=score;best_epoch=epoch;bad=0;best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:bad+=1
   scheduler.step(score)
   record=dict(seed=seed,method=method,epoch=epoch,train_samples=len(seen),validation_queries=len(val_seen),batches=len(dl),optimizer_updates=updates,train_label_count=int(train_n.sum()),validation_label_count=int(vn.sum()),training_online_metric=metric(train_sse,train_n),validation_metric=score,best_metric=best,best_epoch=best_epoch,bad_epochs=bad,train_seconds=trainseconds,validation_seconds=valseconds,data_wait_seconds=waiting,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),train_sse=train_sse.tolist(),train_count=train_n.tolist(),validation_sse=vs.tolist(),validation_count=vn.tolist(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_at=now(),checkpoint_seconds=None,epoch_total_seconds=None)
   history.append(record);t=time.perf_counter()
   last=dict(seed=seed,method=method,epoch=epoch,model_state=model.state_dict(),optimizer_state=opt.state_dict(),scheduler_state=scheduler.state_dict(),rng_state=rng_get(),loader_state=dict(next_epoch=epoch+1,permutation_rule='PCG64(SeedSequence([505101,dataset_seed,epoch]))',last_order_sha256=record['order_sha256'],workers=0,epoch_boundary=True),best_metric=best,best_epoch=best_epoch,bad_epochs=bad,best_model_state=best_weights,history=history,config_sha256=config_hash,initial_weight_sha256=initial,feature_mapping=mapping(schema))
   # Timing in checkpoint history is finalized before the next checkpoint; metrics/state are complete now.
   record['epoch_total_seconds']=time.perf_counter()-epochstart
   atomic_torch(last,lastpath)
   if improved:best_from_last(last,folder/'best.pt')
   record['checkpoint_seconds']=time.perf_counter()-t;record['epoch_total_seconds']=time.perf_counter()-epochstart
   write(folder/f'epoch_{epoch:03d}.json',dict(record=record,batches=batches));write(folder/'history.json',history)
   with (folder/'training.log').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
   with LOCK:task.update(epoch=epoch,last_completed_epoch=epoch,best_epoch=best_epoch,bad_epochs=bad,best_metric=best,validation_metric=score,recent_epoch_seconds=[r['epoch_total_seconds'] for r in history[-5:]],peak_allocated_bytes=record['peak_allocated_bytes'],peak_reserved_bytes=record['peak_reserved_bytes'])
   monitor.save();print(json.dumps({k:record[k] for k in ['seed','method','epoch','validation_metric','best_epoch','bad_epochs','epoch_total_seconds']}),flush=True)
   if bad>=10:break
 # Reload authoritative last commit metadata before declaring completed.
 last=torch.load(lastpath,map_location='cpu',weights_only=False);assert last['epoch']>=1 and (last['bad_epochs']>=10 or last['epoch']==100)
 best_from_last(last,folder/'best.pt')
 with LOCK:task.update(status='completed',last_completed_epoch=last['epoch'],epoch=last['epoch'],best_epoch=last['best_epoch'],best_metric=last['best_metric'],bad_epochs=last['bad_epochs'],stop_reason='patience10' if last['bad_epochs']>=10 else 'max100',finished_at=now(),last_sha256=sha(lastpath),best_sha256=sha(folder/'best.pt'))
 monitor.event('task_completed');del model,opt,scheduler,oc,last,best_weights;torch.cuda.empty_cache()

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args();cfg=verify_frozen();setup()
 # Windows advisory process lock is released by the OS even after interruption.
 import msvcrt
 lock=(OUT/'queue.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 counts=pd.read_csv(DATA/'dataset_counts.csv')
 if (OUT/'queue_state.json').exists():
  assert args.resume,'Existing queue requires explicit --resume';state=read(OUT/'queue_state.json')
  if state['status']=='completed':print('Already completed');return
  for task in state['tasks']:
   if task['status']=='completed':assert sha(OUT/f"seed_{task['seed']}"/task['method']/'best.pt')==task['best_sha256']
 else:
  state=dict(status='training',started_unix=time.time(),started_at=now(),timezone='America/New_York',tasks=[dict(seed=s,method=m,status='pending',train_windows=int(counts[(counts.seed==s)&(counts.partition=='train')].windows_with_any_visible_label.iloc[0]),last_completed_epoch=0) for s in SEEDS for m in METHODS])
 state.update(status='training',pid=os.getpid());state.pop('last_exception',None);monitor=Monitor(state)
 write(OUT/'process.json',dict(pid=os.getpid(),started_at=now(),command=[sys.executable,'-B',str(Path(__file__).resolve())]+sys.argv[1:]))
 hw=dict(timestamp=now(),GPU=torch.cuda.get_device_name(0),total_bytes=torch.cuda.get_device_properties(0).total_memory,free_total_bytes=list(torch.cuda.mem_get_info()),current_device=torch.cuda.current_device(),cuda_available=True,torch=torch.__version__,cuda=torch.version.cuda,python=sys.version)
 write(OUT/'hardware_environment.json',hw);monitor.event('queue_started_or_resumed')
 try:
  for seed in SEEDS:
   pending=[t for t in state['tasks'] if t['seed']==seed and t['status']!='completed']
   if not pending:continue
   verify_frozen();cache,stats,schema,secs=prepare(seed);write(OUT/f'cache_preparation_{seed}.json',dict(seconds=secs,train_rows=len(cache['train']['target']),validation_rows=len(cache['validation']['target'])))
   for task in pending:train_one(task,cache,stats,schema,monitor,cfg)
   del cache;torch.cuda.empty_cache()
  assert all(t['status']=='completed' for t in state['tasks'])
  manifest=[dict(seed=t['seed'],method=t['method'],path=str(OUT/f"seed_{t['seed']}"/t['method']/'best.pt'),sha256=t['best_sha256'],best_epoch=t['best_epoch'],best_validation_metric=t['best_metric'],stopped_epoch=t['last_completed_epoch'],stop_reason=t['stop_reason']) for t in state['tasks']]
  path=OUT/'fixed_checkpoint_manifest.csv'
  if path.exists():assert pd.read_csv(path).sha256.tolist()==[r['sha256'] for r in manifest]
  else:csvwrite(path,manifest);(OUT/'fixed_checkpoint_manifest.sha256').write_text(sha(path)+'\n')
  verify_frozen();state['status']='testing';monitor.event('all15_complete_checkpoints_frozen_test_start')
  result=subprocess.run([sys.executable,'-B',str(OUT/'evaluate.py')],cwd=OUT)
  assert result.returncode==0,'Independent evaluation failed; checkpoints remain frozen'
  state['status']='completed';state['finished_at']=now();monitor.event('training_and_test_completed')
 except BaseException:
  state['status']='failed';state['last_exception']=traceback.format_exc();write(OUT/('failure_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json'),dict(timestamp=now(),traceback=state['last_exception'],rule='no automatic config changes; completed-epoch checkpoint retained'))
  monitor.event('task_or_queue_failed');raise
 finally:monitor.stop_event.set();monitor.thread.join(timeout=10)
if __name__=='__main__':main()

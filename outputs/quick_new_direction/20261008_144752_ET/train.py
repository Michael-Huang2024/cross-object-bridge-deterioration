import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from build import *
import torch, random, copy, sys, traceback, threading
from torch.utils.data import DataLoader,TensorDataset
from adapter import create_model,pack,predict,mapping
cfg=json.loads((O/'frozen_config.json').read_text());stats=json.loads((O/'training_statistics.json').read_text());schema=json.loads((O/'feature_schema.json').read_text())
assert json.loads((O/'cache_status.json').read_text())['passed']
assert torch.cuda.is_available(),'CUDA required; stopped'
torch.cuda.set_device(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=True)
START=time.perf_counter();state={};hist=[];done=[];stop=threading.Event();mode=sys.argv[1]
def progress(message):
 d=dict(timestamp=now(),message=message,elapsed_seconds=time.perf_counter()-START,completed=len(done),state=state.copy())
 if (O/'budget_frozen.json').exists():
  b=json.loads((O/'budget_frozen.json').read_text());remaining=max(0,b['expected_comparison_seconds']-d['elapsed_seconds']);d['remaining_reference_seconds']=remaining;d['ETA_basis']='timed maximum update budget; early stop unknown'
 write('progress.json',d);(O/'progress.md').write_text('# Development progress\n\n'+json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
 with (O/'progress_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(d)+'\n')
def monitor():
 while not stop.wait(900):progress('15-minute progress')
threading.Thread(target=monitor,daemon=True).start()
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def mh(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
class Sqrt(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):y=x.sqrt();ctx.save_for_backward(y);return y
 @staticmethod
 def backward(ctx,g):
  y,=ctx.saved_tensors;return torch.where(y>0,g/(2*y.clamp_min(torch.finfo(y.dtype).tiny)),0)
def lossfn(p,y,m):
 r=torch.where(m,p,0)-torch.where(m,y,0);n=m.sum((0,1));s=(r*r).sum((0,1));ok=n>0
 return Sqrt.apply(s/n.clamp_min(1))[ok].mean() if ok.any() else p.sum()*0
def cache(part,arm):return {p.stem:np.load(p,mmap_mode='c') for p in (O/'cache'/f'{part}_{arm}').glob('*.npy')}
C={(p,a):cache(p,a) for p in ['train','validation'] for a in cfg['arms']}
def loader(part,arm,cycle=0):
 c=C[part,arm];ds=TensorDataset(*[torch.from_numpy(c[k]) for k in ['encoder','decoder','static','reference','target','mask','window_id']]);g=torch.Generator().manual_seed(610086+cycle)
 order=np.random.Generator(np.random.PCG64(np.random.SeedSequence([610085,cycle]))).permutation(len(ds)).tolist() if part=='train' else None
 return DataLoader(ds,batch_size=128,sampler=order,shuffle=False,num_workers=0,pin_memory=True,generator=g)
def buildmodel(arm,init):
 seed(init);s=copy.deepcopy(schema);s['target_axis']=cfg['channels'] if arm=='G55' else cfg['channels'][2:]
 model=create_model(s);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
 ss=dict(target=stats['channels'] if arm=='G55' else stats['channels'][2:]);return model,opt,ss
def step(model,opt,b,ss):
 x,y,m,ids=pack(b,ss)
 if not m.any():return None,0
 assert next(model.parameters()).is_cuda and x['encoder_cont'].is_cuda
 opt.zero_grad(set_to_none=True);p=predict(model,x);l=lossfn(p,y,m);assert torch.isfinite(l) and torch.isfinite(p).all()
 l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True);opt.step();return float(l.detach()),len(y)
def evaluate(model,arm,ss):
 model.eval();ps=[];torch.cuda.synchronize();t=time.perf_counter()
 with torch.no_grad():
  for b in loader('validation',arm):
   x,_,_,_=pack(b,ss);p=predict(model,x);assert torch.isfinite(p).all();ps.append(p.cpu().numpy())
 torch.cuda.synchronize();pred=np.concatenate(ps);c=C['validation',arm];r=np.where(c['mask'],pred.astype(float)-c['target'],0);n=c['mask'].sum((0,1));s=(r*r).sum((0,1));assert (n[-3:]>0).all()
 score=float(np.sqrt(s[-3:]/n[-3:]).mean());return score,pred,time.perf_counter()-t
def checks():
 m,opt,ss=buildmodel('G55',610083);b=next(iter(loader('train','G55')));x,y,ma,_=pack(b,ss);m.eval();p=predict(m,x)
 rows=[dict(check='CUDA_float32_five_output',passed=bool(p.is_cuda and p.dtype==torch.float32 and p.shape[1:]==(3,5)))]
 yp=y.clone();yp[~ma]=float('nan');pp=p.detach().requires_grad_(True);l=lossfn(pp,yp,ma);l.backward();rows.append(dict(check='missing_label_zero_gradient',passed=bool(torch.all(pp.grad[~ma]==0) and torch.isfinite(l))))
 manual=torch.sqrt(((torch.where(ma,p,0)-torch.where(ma,y,0))**2).sum((0,1))/ma.sum((0,1)).clamp_min(1));manual=manual[ma.sum((0,1))>0].mean();rows.append(dict(check='loss_manual_equal',passed=bool(torch.allclose(l,manual))))
 m.train();h=mh(m);step(m,opt,b,ss);rows.append(dict(check='actual_parameter_update',passed=mh(m)!=h))
 before=copy.deepcopy(opt.state_dict());h=mh(m);empty=list(b);empty[5]=torch.zeros_like(empty[5]);step(m,opt,empty,ss);rows.append(dict(check='empty_batch_skips_momentum',passed=mh(m)==h and all(torch.equal(before['state'][k][n],opt.state_dict()['state'][k][n]) for k in before['state'] for n in before['state'][k])))
 m.eval();x,y,ma,_=pack(b,ss);p=predict(m,x);b2=list(b);b2[4]=torch.full_like(b2[4],98765);b2[5]=~b2[5];xx,_,_,_=pack(b2,ss);rows.append(dict(check='future_labels_not_inputs',passed=bool(torch.equal(p,predict(m,xx)))))
 m.train() # cuDNN LSTM backward requires training mode; this discarded check model is never reused.
 xx={k:(v.clone() if torch.is_tensor(v) else v) for k,v in x.items()};xx['encoder_cont'].requires_grad_(True);predict(m,xx).sum().backward();rows.append(dict(check='age_computational_path',passed=bool(xx['encoder_cont'].grad[:,:,20].abs().sum()>0)))
 csv('integration_checks.csv',rows);assert all(r['passed'] for r in rows);del m,opt;torch.cuda.empty_cache()
try:
 if mode=='benchmark':
  assert not (O/'budget_frozen.json').exists();write('hardware_environment.json',dict(time=now(),GPU=torch.cuda.get_device_name(0),memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,CUDA=torch.version.cuda,python=sys.version,available=torch.cuda.is_available(),TF32=False,AMP=False))
  checks();rows=[]
  for arm in cfg['arms']:
   state.update(arm=arm,phase='discarded full train+validation benchmark');progress('GPU timing only, comparison weights not retained')
   m,opt,ss=buildmodel(arm,610083);m.train();torch.cuda.synchronize();t=time.perf_counter();n=0;windows=0
   for b in loader('train',arm):
    _,w=step(m,opt,b,ss);n+=bool(w);windows+=w
   torch.cuda.synchronize();sec=time.perf_counter()-t;score,p,vs=evaluate(m,arm,ss)
   rows.append(dict(arm=arm,complete_training_windows=windows,updates=n,train_seconds=sec,seconds_per_update=sec/n,validation_seconds=vs,parameters=sum(x.numel() for x in m.parameters())))
   print('BENCHMARK',rows[-1],flush=True);del m,opt,p;torch.cuda.empty_cache()
  csv('GPU_benchmark.csv',rows)
  # Common update cap targets45min maximum for8 runs, with5min overhead reserve. Never uses timing-model errors.
  perupdate=2*sum(r['seconds_per_update']+r['validation_seconds']/100+.15/100 for r in rows)
  cap=max(100,int((2700-300)/perupdate)//100*100);cap=min(cap,3000)
  expected=perupdate*cap+300;ninit=2 if expected<=3600 else 1
  budget=dict(frozen_at=now(),max_optimizer_updates=cap,validate_every_updates=100,patience_validation_checks=5,min_delta=0.,initializations=cfg['initialization_seeds'][:ninit],expected_comparison_seconds=expected if ninit==2 else expected/2,benchmark_discarded=True,selection='strictly smaller common visible T normalized pooled RMSE',reason='Measured full epochs; target45min cap and5min overhead; no validation performance used')
  write('budget_frozen.json',budget);(O/'budget_frozen.sha256').write_text(sha(O/'budget_frozen.json'));write('execution_sources_sha256.json',{p.name:sha(p) for p in O.glob('*.py')});print('BUDGET',budget,flush=True)
 elif mode=='train':
  budget=json.loads((O/'budget_frozen.json').read_text());assert sha(O/'budget_frozen.json')==(O/'budget_frozen.sha256').read_text();assert not (O/'training_status.json').exists()
  initialhash={};paramrows=[]
  for init in budget['initializations']:
   for arm in cfg['arms']:
    folder=O/f'init_{init}'/arm;folder.mkdir(parents=True,exist_ok=False);state.update(init=init,arm=arm,updates=0,phase='comparison_training')
    m,opt,ss=buildmodel(arm,init);initial=mh(m);params=sum(x.numel() for x in m.parameters())
    if arm!='G55':
     if init in initialhash:assert initial==initialhash[init]
     initialhash[init]=initial
    paramrows.append(dict(init_seed=init,arm=arm,parameters=params,initial_weight_sha256=initial));csv('model_parameters.csv',paramrows)
    seed(int(np.random.SeedSequence([610087,init]).generate_state(1)[0]));best=float('inf');bad=0;beststep=0;cycle=0;iterator=iter(loader('train',arm,cycle));seen=0;local=[];taskstart=time.perf_counter();intervaltime=taskstart;orderhash=hashlib.sha256();batchloss=[];torch.cuda.reset_peak_memory_stats()
    for update in range(1,budget['max_optimizer_updates']+1):
     m.train()
     try:b=next(iterator)
     except StopIteration:cycle+=1;iterator=iter(loader('train',arm,cycle));b=next(iterator)
     loss,n=step(m,opt,b,ss);assert n>0;seen+=n;batchloss.append(loss);orderhash.update(b[-1].numpy().tobytes())
     if update%budget['validate_every_updates']==0 or update==budget['max_optimizer_updates']:
      torch.cuda.synchronize();trainsec=time.perf_counter()-intervaltime;score,pred,vs=evaluate(m,arm,ss);improved=score<best
      if improved:best=score;bad=0;beststep=update
      else:bad+=1
      t=time.perf_counter();cp=dict(model_state=m.state_dict(),optimizer_state=opt.state_dict(),update=update,best_update=beststep,best_metric=best,bad=bad,cycle=cycle,sample_presentations=seen,init_seed=init,arm=arm,config_sha=sha(O/'frozen_config.json'),budget_sha=sha(O/'budget_frozen.json'),rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),order_sha256=orderhash.hexdigest())
      torch.save(cp,folder/'last.pt')
      if improved:torch.save(cp,folder/'best.pt')
      cksec=time.perf_counter()-t
      r=dict(init_seed=init,arm=arm,update=update,cycle=cycle,sample_presentations=seen,mean_train_batch_loss=float(np.mean(batchloss)),validation_metric=score,best_metric=best,best_update=beststep,bad=bad,train_interval_seconds=trainsec,validation_seconds=vs,checkpoint_seconds=cksec,elapsed_seconds=time.perf_counter()-taskstart,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),order_sha256=orderhash.hexdigest())
      hist.append(r);local.append(r);csv('training_history.csv',hist);write(folder.relative_to(O)/'history.json',local)
      with (folder/'training.log').open('a') as f:f.write(json.dumps(r)+'\n')
      state.update(updates=update,best_update=beststep,bad=bad,validation_metric=score,best_metric=best);progress('validation checkpoint completed');print('UPDATE',json.dumps(r),flush=True)
      intervaltime=time.perf_counter();batchloss=[]
      if bad>=budget['patience_validation_checks']:break
    cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['model_state']);score,pred,es=evaluate(m,arm,ss);assert abs(score-best)<1e-12
    c=C['validation',arm];scale=np.array(ss['target']);physical=pred.astype(float)*scale[:,1]+scale[:,0]
    np.savez_compressed(folder/'validation_predictions.npz',prediction=physical,truth=c['raw_target'],label_mask=c['mask'],object_id=c['object_id'],cell=c['cell'],forecast_origin=c['forecast_origin'],window_id=c['window_id'],horizon=np.arange(1,4),targets=np.array(cfg['channels'] if arm=='G55' else cfg['channels'][2:]))
    d=dict(init_seed=init,arm=arm,updates=update,best_update=beststep,best_metric=best,sample_presentations=seen,seconds=time.perf_counter()-taskstart,stop_reason='patience5' if bad>=5 else 'update_cap',best_sha256=sha(folder/'best.pt'));done.append(d);write('queue_state.json',done);progress('one model complete');print('DONE',json.dumps(d),flush=True);del m,opt,cp,pred;torch.cuda.empty_cache()
  write('training_status.json',dict(completed=True,runs=done,elapsed_seconds=time.perf_counter()-START,ended=now()));progress('all authorized comparison models complete')
 else:raise ValueError(mode)
except Exception:
 write('failure_'+mode+'.json',dict(time=now(),state=state,error=traceback.format_exc()));progress('STOPPED: see failure record');raise
finally:stop.set()

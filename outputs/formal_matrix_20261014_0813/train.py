"""TFT pilot. Training imports no clean-data module. Resume at validation boundaries."""
from common import *
import torch, random, math, traceback, functools
from adapter import create_model,pack,predict
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True,warn_only=True)
assert torch.cuda.is_available()
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def build(s):
 seed(s);m=create_model(read('feature_schema.json'));return m,torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0.)
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore(r):random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']])
@functools.lru_cache(maxsize=64)
def order(n,cycle,s):return np.random.default_rng(np.random.SeedSequence([s,85,cycle])).permutation(n)
def batch(c,k):return tuple(torch.from_numpy(np.array(c[key][k],copy=True)) for key in ['encoder','decoder','static','reference','target','mask','window_id'])
def lossfn(p,y,mask):
 e=torch.where(mask,p,0)-torch.where(mask,y,0);n=mask.sum((0,1))
 return torch.sqrt((e.square().sum((0,1))/n.clamp_min(1)).clamp_min(1e-30))[n>0].mean()
def step(m,opt,c,u,stats,s):
 cycle,pos=divmod(u-1,math.ceil(len(c['object_id'])/128));k=order(len(c['object_id']),cycle,s)[pos*128:(pos+1)*128]
 m.train();x,y,mask,_=pack(batch(c,k),stats);opt.zero_grad(set_to_none=True);p=predict(m,x);loss=lossfn(p,y,mask)
 assert mask.any() and torch.isfinite(loss) and torch.isfinite(p).all()
 loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True);opt.step()
 return float(loss.detach()),len(k),int(mask.sum())
def inference(m,c,stats,dropref=False):
 m.eval();pred=[]
 with torch.no_grad():
  for k in range(0,len(c['object_id']),128):
   b=list(batch(c,slice(k,k+128)))
   if dropref:b[3]=torch.zeros_like(b[3])
   x,_,_,_=pack(b,stats);pred.append(predict(m,x).cpu().numpy())
 return np.concatenate(pred)
def score(p,c):
 e=np.where(c['mask'],p.astype(float)-c['target'],0)
 return float(np.sqrt((e*e).sum((0,1))/c['mask'].sum((0,1))).mean())
def checkpoint(path,m,opt,state):
 tmp=path.with_suffix('.tmp');torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=rng(),state=state),tmp);os.replace(tmp,path)
def benchmark():
 cfg=read('protocol.json');rows=[];checks=[]
 for arm in ['G0','G5-noRef','G5']:
  c=cache('uniform05_r1','train',arm);v=cache('uniform05_r1','validation',arm);stats=read('statistics/uniform05_r1.json');m,opt=build(610131)
  x,y,mask,_=pack(batch(c,slice(0,128)),stats);m.eval()
  with torch.no_grad():
   p=predict(m,x);b=list(batch(c,slice(0,128)));b[4].fill_(987654);b[5]=~b[5];xx,_,_,_=pack(b,stats)
   assert torch.equal(p,predict(m,xx));assert p.shape==(128,3,3)
  pp=p.detach().requires_grad_(True);yy=y.clone();yy[~mask]=float('nan');loss=lossfn(pp,yy,mask);loss.backward();assert torch.all(pp.grad[~mask]==0)
  if arm=='G5-noRef':assert not x['encoder_cont'][:,:,25:].any() and not x['decoder_cont'][:,:,25:].any()
  times=[]
  for u in range(1,26):
   torch.cuda.synchronize();t=time.perf_counter();step(m,opt,c,u,stats,610131);torch.cuda.synchronize()
   if u>5:times.append(time.perf_counter()-t)
  t=time.perf_counter();inference(m,v,stats);torch.cuda.synchronize();vt=time.perf_counter()-t
  rows.append(dict(model=arm,parameters=sum(p.numel() for p in m.parameters()),median_update_seconds=float(np.median(times)),p90_update_seconds=float(np.quantile(times,.9)),validation_seconds=vt))
  checks.append(dict(model=arm,dimensions=True,labels_not_inputs=True,missing_zero_gradient=True,reference_markers_disabled=arm=='G5-noRef'))
  del m,opt;torch.cuda.empty_cache()
 csv('benchmark.csv',rows);csv('smoke_checks.csv',checks)
 unit=max(r['p90_update_seconds']+r['validation_seconds']/100 for r in rows)
 write('timing_plan.json',dict(measured_at=now(),total_runs=len(cfg['runs']),max_updates=cfg['max_updates'],estimated_training_seconds=len(cfg['runs'])*cfg['max_updates']*unit,seconds_per_update_including_validation=unit,margin_25pct_seconds=len(cfg['runs'])*cfg['max_updates']*unit*1.25,discarded_smoke_weights=True))
 write('code_hashes.json',{p.name:sha(p) for p in [O/'common.py',O/'train.py',O/'adapter.py',O/'prepare.py',O/'legacy_data_snapshot.py',O/'feature_schema.json',O/'protocol.json']})
 print(json.dumps(read('timing_plan.json')),flush=True)
def run():
 cfg=read('protocol.json')
 for name,h in read('code_hashes.json').items():assert sha(O/name)==h,name
 for name,h in read('data_hashes.json').items():assert sha(O/name)==h,name
 manifest=read('run_manifest.json')
 for row in manifest:
  if row['status']=='complete':continue
  name=row['run'];folder=O/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
  try:
   c=cache(row['scenario'],'train',row['model']);v=cache(row['scenario'],'validation',row['model']);stats=read('statistics/'+row['scenario']+'.json');m,opt=build(row['training_seed'])
   state=dict(updates=0,best_update=0,best_score=None,bad=0,seconds=0.,presentations=0,label_presentations=0,started=now())
   if (folder/'last.pt').exists():
    cp=torch.load(folder/'last.pt',map_location='cuda',weights_only=False);m.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);restore(cp['rng']);state=cp['state'];del cp
   else:seed(int(np.random.SeedSequence([row['training_seed'],87]).generate_state(1)[0]))
   row['status']='training';write('run_manifest.json',manifest)
   while state['updates']<cfg['max_updates'] and not(state['updates']>=cfg['min_updates'] and state['bad']>=cfg['patience']):
    t=time.perf_counter();losses=[]
    for u in range(state['updates']+1,min(state['updates']+100,cfg['max_updates'])+1):
     loss,n,nl=step(m,opt,c,u,stats,row['training_seed']);losses.append(loss);state['updates']=u;state['presentations']+=n;state['label_presentations']+=nl
    p=inference(m,v,stats);val=score(p,v);state['seconds']+=time.perf_counter()-t;better=state['best_score'] is None or val<state['best_score']
    if better:state.update(best_score=val,best_update=state['updates'],bad=0)
    else:state['bad']+=1
    if better:checkpoint(folder/'best.pt',m,opt,state)
    checkpoint(folder/'last.pt',m,opt,state);write(folder/'state.json',state)
    event=dict(time=now(),run=name,mean_batch_loss=float(np.mean(losses)),validation_score=val,**state)
    with (O/'training_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')
    write('status.json',dict(time=now(),run=name,completed=sum(x['status']=='complete' for x in manifest),total=len(manifest),**state));print(json.dumps(event),flush=True)
   cp=torch.load(folder/'best.pt',map_location='cuda',weights_only=False);m.load_state_dict(cp['model']);p=inference(m,v,stats)
   assert abs(score(p,v)-state['best_score'])<1e-12
   sc=np.array(stats['target']);dest=O/'predictions';dest.mkdir(exist_ok=True)
   payload=dict(predicted_value=p.astype(float)*sc[:,1]+sc[:,0],observed_value=v['raw_target'],mask=v['mask'],object_id=v['object_id'],group_id=v['cell'],forecast_origin=v['forecast_origin'],horizon=HS)
   if row['model']=='G5':payload['predicted_no_reference']=inference(m,v,stats,True).astype(float)*sc[:,1]+sc[:,0]
   np.savez_compressed(dest/(name+'.npz'),**payload)
   row.update(status='complete',**state,finished=now(),best_sha256=sha(folder/'best.pt'),prediction_sha256=sha(dest/(name+'.npz')),stop_reason='max_updates' if state['updates']==cfg['max_updates'] else 'patience')
   write(folder/'complete.json',row);write('run_manifest.json',manifest);del m,opt,cp;torch.cuda.empty_cache()
  except Exception:
   err=traceback.format_exc();row.update(status='failed',error=err)
   with (O/'failures.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),run=name,error=err))+'\n')
   write('run_manifest.json',manifest);print(err,flush=True)
 write('training_complete.json',dict(time=now(),complete=sum(x['status']=='complete' for x in manifest),failed=sum(x['status']=='failed' for x in manifest),pending=sum(x['status']=='pending' for x in manifest)))
if __name__=='__main__':
 if sys.argv[1]=='benchmark':benchmark()
 elif sys.argv[1]=='run':run()

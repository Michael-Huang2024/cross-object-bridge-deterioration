"""All fifty-four frozen checkpoints. No true target arrays opened by inference."""
from core import *
import types,gc
def main():
 install_guard();verify_protocol();assert valid_marker(O/'preparation_complete.json');manifest=pd.read_csv(O/'checkpoint_manifest.csv');chunks=js(O/'chunks.json');schema=js(F/'feature_schema.json');total=54*len(chunks);done=0;measured=[]
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=True)
 am=types.ModuleType('unchanged_frozen_adapter');exec(compile((F/'adapter.py').read_text(),str(F/'adapter.py'),'exec'),am.__dict__)
 atomic_json(O/'hardware_runtime.json',dict(time=now(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),gpu_total=torch.cuda.get_device_properties(0).total_memory,device='cuda:0',batch_size=128,threads=4,AMP=False,TF32=False,precision='float32 model, float64 inverse transform',cpu_count=psutil.cpu_count(),memory_total=psutil.virtual_memory().total))
 runrows=[]
 for entry in manifest.to_dict('records'):
  check_time();run=entry['run'];stats=js(entry['scaler']);base='G0' if entry['model']=='G0' else 'G5';folder=O/'predictions'/run;allmarked=all(valid_marker(folder/f'chunk_{c["chunk_id"]:03d}.complete.json') for c in chunks)
  if allmarked:done+=len(chunks);runrows.append(dict(run=run,status='complete',chunks=len(chunks),reused=True));continue
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();model=am.create_model(schema);cp=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(cp['model'],strict=True);del cp;model.eval();model.requires_grad_(False);torch.cuda.synchronize();timing('E_model_load',time.perf_counter()-t,run=run);warmed=False;batchsize=128;retried=False
  for ch in chunks:
   check_time();cid=ch['chunk_id'];marker=folder/f'chunk_{cid:03d}.complete.json';fp=folder/f'chunk_{cid:03d}.npy'
   if valid_marker(marker):done+=1;continue
   cache=O/f'cache/{entry["scenario"]}/chunk_{cid:03d}';cm=js(cache/'complete.json')
   # Verify only input artifacts here; future targets stay outside inference.
   for k in ['encoder','decoder','static','reference']:
    ip=cache/base/(k+'.npy');assert sha(ip)==cm['files'][str(ip.relative_to(O))]
   c={k:np.load(cache/base/(k+'.npy'),mmap_mode='r') for k in ['encoder','decoder','static','reference']};ids=np.load(cache/'query_id.npy');n=len(ids)
   def forward(st,en):
    ref=np.zeros((en-st,20),np.float32) if entry['model']=='G5-noRef' else np.array(c['reference'][st:en],copy=True)
    batch=tuple(torch.from_numpy(x) for x in [np.array(c['encoder'][st:en],copy=True),np.array(c['decoder'][st:en],copy=True),np.array(c['static'][st:en],copy=True),ref,np.zeros((en-st,3,3),np.float32),np.zeros((en-st,3,3),bool),ids[st:en].copy()]);x,_,_,_=am.pack(batch,stats)
    assert x['encoder_cont'].shape[1:]==(60,45) and x['decoder_cont'].shape[1:]==(3,45)
    if entry['model']=='G5-noRef':assert not x['encoder_cont'][:,:,25:].any() and not x['decoder_cont'][:,:,25:].any()
    p=am.predict(model,x);assert p.shape==(en-st,3,3) and torch.isfinite(p).all();return p.cpu().numpy()
   while True:
    try:
     if not warmed:
      torch.cuda.synchronize();t=time.perf_counter()
      with torch.inference_mode():
       for _ in range(3):forward(0,min(batchsize,n))
      torch.cuda.synchronize();timing('F_warmup',time.perf_counter()-t,run=run);warmed=True
     torch.cuda.synchronize();t=time.perf_counter();pred=[]
     with torch.inference_mode():
      for st in range(0,n,batchsize):
       check_time();torch.cuda.synchronize();bt=time.perf_counter();pred.append(forward(st,min(st+batchsize,n)));torch.cuda.synchronize();timing('G_batch',time.perf_counter()-bt,run=run,chunk_id=cid,batch_start=st,queries=min(batchsize,n-st))
     torch.cuda.synchronize();dt=time.perf_counter()-t;measured.append(dt/n);timing('G_chunk',dt,run=run,chunk_id=cid,queries=n,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved());break
    except torch.cuda.OutOfMemoryError:
     if retried:raise
     retried=True;batchsize=64;torch.cuda.empty_cache();log('OOM: one permitted batch128 to64 retry for '+run)
   t=time.perf_counter();ss=np.array(stats['target']);prediction=np.concatenate(pred).astype(np.float64)*ss[:,1]+ss[:,0];assert np.isfinite(prediction).all();save_npy(fp,prediction);mark(marker,[fp],run=run,scenario=entry['scenario'],chunk_id=cid,queries=n,query_ids_sha256=sha(cache/'query_id.npy'),checkpoint_sha256=entry['checkpoint_sha256'],shape=list(prediction.shape),batch_size=batchsize);timing('H_prediction_save',time.perf_counter()-t,run=run,chunk_id=cid,bytes=fp.stat().st_size);done+=1
   eta=(total-done)*np.mean([x['queries'] for x in chunks])*np.median(measured);state('inference',done,total,eta_seconds=float(eta),run=run,chunk_id=cid,completed_checkpoints=len(runrows));log(f'PREDICTION {done}/{total}, {run} chunk {cid}, ETA {eta/60:.1f} min; scores not calculated');del c,pred,prediction;gc.collect()
  mark(folder/'run_complete.json',[folder/f'chunk_{c["chunk_id"]:03d}.complete.json' for c in chunks],run=run,checkpoint=entry['checkpoint_sha256']);runrows.append(dict(run=run,status='complete',chunks=len(chunks),reused=False));atomic_csv(O/'run_completion.csv',runrows);del model;torch.cuda.empty_cache();gc.collect()
 atomic_csv(O/'run_completion.csv',runrows);assert len(runrows)==54
 files=[O/'predictions'/r['run']/f'chunk_{c["chunk_id"]:03d}.complete.json' for r in manifest.to_dict('records') for c in chunks]
 mark(O/'predictions_frozen.json',files,checkpoints=54,complete=True,selection_hash=sha(O/'selection_frozen.json'),effects_computed=False);state('predictions_frozen',total,total);log('ALL PREDICTIONS FROZEN; effects may now be computed centrally')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  import traceback
  atomic_json(O/'exception_inference.json',dict(time=now(),error=repr(e),traceback=traceback.format_exc()));raise

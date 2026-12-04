"""Independent evaluation I/O, strict legacy whitelist, atomic checkpoints."""
from pathlib import Path
import os,sys,json,hashlib,time,datetime,csv,shutil,ast
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
import numpy as np,pandas as pd,psutil
O=Path(__file__).resolve().parent;R=O.parent;F=R/'outputs/formal_matrix_20261014_0813';B=R/'paper2_benchmark_20261015_1708';OLD=R/'outputs/quick_new_direction/20261008_144752_ET'
START=datetime.datetime(2026,10,16,3,35,23,tzinfo=datetime.timezone.utc).timestamp();DEADLINE=START+8*3600
HS=np.array([6,12,24]);TARGETS=['Csurf','Crebar','Damage'];ROOT_ENTROPY=0x8dc7d2f1e90a4b7c8295233520261015
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic_json(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda z:z.item() if hasattr(z,'item') else str(z)),encoding='utf8');os.replace(tmp,p)
def atomic_csv(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');pd.DataFrame(x).to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.17g');os.replace(tmp,p)
def save_npy(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.npy.tmp')
 with open(tmp,'wb') as f:np.save(f,x)
 os.replace(tmp,p)
def rng(stage,*keys):return np.random.default_rng(np.random.SeedSequence(ROOT_ENTROPY,spawn_key=(int(stage),)+tuple(map(int,keys))))
def seed(stage,*keys):return np.random.SeedSequence(ROOT_ENTROPY,spawn_key=(int(stage),)+tuple(map(int,keys)))
def check_time(reserve=180):
 if time.time()>DEADLINE-reserve:raise TimeoutError('8h wall-clock limit reserve reached; safe stop, no scope change')
def log(msg):print(now(),msg,flush=True)
def timing(phase,seconds,**extra):
 with open(O/'timings.jsonl','a',encoding='utf8') as f:f.write(json.dumps(dict(time=now(),phase=phase,seconds=seconds,**extra))+'\n')
def state(phase,done,total,**extra):
 elapsed=time.time()-START;v=psutil.virtual_memory();d=shutil.disk_usage(O);eta=extra.pop('eta_seconds',None)
 obj=dict(time=now(),phase=phase,completed=done,total=total,elapsed_seconds=elapsed,eta_seconds=eta,memory_available_bytes=v.available,process_rss_bytes=psutil.Process().memory_info().rss,disk_free_bytes=d.free,exceptions=[],**extra)
 atomic_json(O/'status.json',obj)
 with open(O/'status_history.jsonl','a',encoding='utf8') as f:f.write(json.dumps(obj)+'\n')
def install_guard():
 allowed={str(Path(x['path']).resolve()).lower() for x in js(O/'read_whitelist.json')}
 seen=set()
 def guard(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve();s=str(p).lower()
   if p.is_relative_to(R) and not p.is_relative_to(O):
    if s not in allowed:raise PermissionError('Unlisted original project read: '+str(p))
    mode=args[1] if len(args)>1 else 'r';flags=args[2] if len(args)>2 else 0
    if (isinstance(mode,str) and any(c in mode for c in 'wa+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):raise PermissionError('Original write blocked')
    if s not in seen:
     seen.add(s)
     with open(O/'original_read_access.jsonl','a',encoding='utf8') as f:f.write(json.dumps(dict(time=now(),path=str(p)))+'\n')
 sys.addaudithook(guard)
def verify_protocol():
 seal=js(O/'protocol_frozen.json')
 for p,h in seal['hashes'].items():assert sha(O/p)==h,p
 for row in pd.read_csv(O/'checkpoint_manifest.csv').to_dict('records'):
  assert sha(row['checkpoint'])==row['checkpoint_sha256'];assert sha(row['scaler'])==row['scaler_sha256']
 return js(O/'protocol.json')
def extract(path,name,klass=False):
 tree=ast.parse(Path(path).read_text(encoding='utf8'));body=next(x for x in tree.body if isinstance(x,ast.ClassDef)).body if klass else tree.body
 return ast.unparse(next(x for x in body if isinstance(x,ast.FunctionDef) and x.name==name))
def valid_marker(marker):
 if not Path(marker).exists():return False
 m=js(marker)
 for p,h in m['files'].items():
  if not (O/p).is_file() or sha(O/p)!=h:raise RuntimeError('Completed artifact hash mismatch: '+p)
 return True
def mark(marker,files,**extra):atomic_json(marker,dict(time=now(),files={str(Path(p).relative_to(O)):sha(p) for p in files},**extra))

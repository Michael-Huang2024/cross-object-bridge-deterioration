import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib, time, sys
from datetime import datetime
from zoneinfo import ZoneInfo
O=Path(__file__).resolve().parent
ROOT=O.parents[1]
PRIOR=ROOT/'outputs/original_scheme_horizon_noise_20261012'
OLD=ROOT/'outputs/quick_new_direction/20261008_144752_ET'
CH=['Deff','Jcl','Csurf','Crebar','Damage']; TGT=CH[2:]; HS=np.array([6,12,24])
def now(): return datetime.now(ZoneInfo('America/New_York')).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()
def write(p,x):
 p=O/p; p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)
def read(p): return json.loads((O/p).read_text(encoding='utf-8'))
def csv(p,x):
 p=O/p;p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(x).to_csv(p,index=False,encoding='utf-8-sig',float_format='%.17g')
def save(p,d):
 p=O/p;p.mkdir(parents=True,exist_ok=True)
 for k,v in d.items(): np.save(p/(k+'.npy'),v)
def cache(scenario,part,arm):
 base='G0' if arm=='G0' else 'G5'
 directory=O/f'cache/{scenario}_{part}_{base}'
 if not directory.exists(): directory=PILOT/f'cache/{scenario}_{part}_{base}'
 a={p.stem:np.load(p,mmap_mode='r') for p in directory.glob('*.npy')}
 assert a, str(directory)
 if arm=='G5-noRef': a['reference']=np.zeros_like(a['reference'])
 return a
PILOT=ROOT/'outputs/audit_noise_pilot_20261013'
def observations(scenario):
 p=O/f'observations/{scenario}/values.npy'
 if not p.exists():p=PILOT/f'observations/{scenario}/values.npy'
 return np.load(p,mmap_mode='r')

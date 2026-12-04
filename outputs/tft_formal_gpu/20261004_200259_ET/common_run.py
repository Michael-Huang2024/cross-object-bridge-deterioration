from pathlib import Path
import sys, json, hashlib, os, time, datetime, csv
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=Path(r'D:\P2_0927_01')
DATA=ROOT/'outputs/incomplete_dataset_build/20261004_192231_ET'
DEV=ROOT/'outputs/tft_gpu_development/20261004_194320_ET'
SEEDS=[613,827,1031,1217,1459]
METHODS=['self_only','matched_basket','wrong_basket']
TARGETS=['Csurf','Crebar','Damage']
sys.path.insert(0,str(DATA))
from interfaces import VisibleStore,InputReader,SupervisionReader
from masked_loss import masked_rmse
sys.path.pop(0)
def now():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def csvwrite(p,rows):pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def expected_data():
 m=pd.read_csv(DATA/'dataset_manifest.csv');return dict(zip(m.path,m.sha256))
def verify_paths(paths):
 expected=expected_data();rows=[]
 for p in paths:
  h=sha(p)
  if str(p) in expected:assert h==expected[str(p)],f'4B hash mismatch: {p}'
  rows.append(dict(path=str(p),sha256=h,bytes=Path(p).stat().st_size))
 return rows
def protected_files():
 paths=[DATA/n for n in ['build_config.json','feature_schema.json','interfaces.py','common.py','masked_loss.py','method_comparison_protocol.md','dataset_counts.csv','dataset_manifest.csv']]
 for seed in SEEDS:
  f=DATA/f'seed_{seed}';paths.extend([f/'visible/common_visible.npz',f/'training_statistics.json'])
  for part in ['train','validation']:
   paths.extend([f/'queries'/f'{part}.npz',f/'supervision'/f'{part}.npz'])
   paths.extend(f/'donor_provenance'/f'{part}_{m}.npz' for m in METHODS[1:])
 paths.extend(DEV/n for n in ['adapter.py','run.py','support.py','development_config.json','run_status.json','output_manifest_sha256.csv'])
 return paths
def verify_frozen():
 cfg=read(OUT/'formal_config.json');assert sha(OUT/'formal_config.json')==(OUT/'formal_config.sha256').read_text().strip()
 for name,h in cfg['implementation_sha256'].items():assert sha(OUT/name)==h, f'Frozen implementation changed: {name}'
 for r in pd.read_csv(OUT/'source_manifest_sha256.csv').itertuples():assert sha(r.path)==r.sha256,f'Protected source changed: {r.path}'
 return cfg

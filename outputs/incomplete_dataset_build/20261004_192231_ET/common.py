from pathlib import Path
import json,hashlib,argparse
import numpy as np
import pandas as pd
ROOT=Path(r'D:\P2_0927_01');DESIGN=ROOT/'outputs/incomplete_experiment_design/20261004_190145_ET';SOURCE=ROOT/'outputs/extended_monthly_source/20261004_184616_ET'
SEEDS=[101,613,827,1031,1217,1459];CHANNELS=['Deff','Jcl','Csurf','Crebar','Damage'];STATIC=['EnvironmentClass','CoverThickness','MaterialClass'];PARTS=['train','validation','test'];METHODS=['self_only','matched_basket','wrong_basket']
def output_arg():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).parent);out=p.parse_args().output.resolve();assert out.is_relative_to(ROOT/'outputs/incomplete_dataset_build');return out
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csvwrite(p,rows):pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def exact(a,b):
 if a.shape!=b.shape or a.dtype!=b.dtype:return False
 if a.dtype.kind=='f':return np.array_equal(a,b,equal_nan=True) and a[np.isfinite(a)].tobytes()==b[np.isfinite(b)].tobytes()
 return np.array_equal(a,b)
def frozen(out):
 assert sha(out/'build_config.json')==(out/'build_config.sha256').read_text().strip();return read(out/'build_config.json')

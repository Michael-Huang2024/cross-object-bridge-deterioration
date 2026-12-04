from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
ROOT=Path(r'D:\P2_0927_01').resolve()
SEEDS=[101,613,827,1031,1217,1459]
CHANNELS=['Deff','Jcl','Csurf','Crebar','Damage']
def output_arg():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).parent);a=p.parse_args()
    out=a.output.resolve();assert out.is_relative_to(ROOT/'outputs/extended_monthly_source');return out
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csvread(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def exact(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if np.issubdtype(a.dtype,np.floating):
        if not np.array_equal(np.isnan(a),np.isnan(b)):return False
        finite=np.isfinite(a)&np.isfinite(b)
        return np.array_equal(a,b,equal_nan=True) and a[finite].tobytes()==b[finite].tobytes()
    return a.tobytes()==b.tobytes()
def verify_config(out):
    expected=(out/'extension_config.sha256').read_text().split()[0]
    assert sha(out/'extension_config.json')==expected,'Frozen config changed'
    return read(out/'extension_config.json')
def role(seed):return 'historical_development' if seed==101 else 'formal_source_diagnostics_only'

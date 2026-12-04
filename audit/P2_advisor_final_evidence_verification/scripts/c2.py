"""Shared paths for the final advisor evidence verification (read-only)."""
from pathlib import Path
import numpy as np, pandas as pd, os, hashlib
ROOT=Path(os.environ.get('P2_ROOT','/mnt/user-data/uploads/P2_0927_01'))
OUT=Path(os.environ.get('P2_AUDIT2_OUT',Path(__file__).resolve().parents[1]/'out'))
PRIOR_AUDIT=Path(os.environ.get('P2_AUDIT1',Path(__file__).resolve().parents[2]/'audit/out'))  # first-round audit CSVs
FM=ROOT/'outputs/formal_matrix_20261014_0813'
NS=ROOT/'outputs/original_scheme_horizon_noise_20261012/review_data'
IE=ROOT/'paper2_independent_evaluation_20261015_2335'
TGT=['Csurf','Crebar','Damage'];CH=['Deff','Jcl','Csurf','Crebar','Damage'];HS=np.array([6,12,24])
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def band(age):
    age=np.asarray(age);return np.where(age<=240,'1-240',np.where(age<=480,'241-480','481-720'))

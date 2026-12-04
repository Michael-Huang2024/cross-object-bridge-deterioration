"""Shared loaders for the P2 advisor-aligned five-case audit (read-only; no training/inference)."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib, os
# ROOT points at a copy of D:\P2_0927_01 (read-only). Override with env P2_ROOT.
ROOT=Path(os.environ.get('P2_ROOT','/mnt/user-data/uploads/P2_0927_01'))
OUTDIR=Path(os.environ.get('P2_AUDIT_OUT',Path(__file__).resolve().parents[1]/'out'))
B4=ROOT/'outputs/incomplete_dataset_build/20261004_192231_ET'
B5=ROOT/'outputs/tft_formal_gpu/20261004_200259_ET'
B6=ROOT/'outputs/stage6_d00_results/20261005_081948_ET'
B7=ROOT/'outputs/stage7_basket_evidence/20261005_091809_ET'
SRC=ROOT/'outputs/extended_monthly_source/20261004_184616_ET'
SEEDS=[613,827,1031,1217,1459]
METHODS=['self_only','matched_basket','wrong_basket']
CH=['Deff','Jcl','Csurf','Crebar','Damage']
TARGETS=['Csurf','Crebar','Damage']
TCH={'Csurf':2,'Crebar':3,'Damage':4}
BANDS=[(1,240),(241,480),(481,720)]
BAND_LABEL={1:'1-240',241:'241-480',481:'481-720'}
SCOPES=['full_noisy','age_scheduled','age_scheduled_measured','actual_visible']
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pred(seed,method):return load(B5/'evaluation'/f'seed_{seed}_{method}_predictions.npz')
def masks(seed):return load(B4/f'seed_{seed}/visible/frozen_masks.npz')
def plans(seed):return pd.read_csv(B4/f'seed_{seed}/visible/object_plans.csv')
def source(seed):return load(SRC/f'seed_{seed}/monthly_source.npz')
def scope_mask(seed,ref,m=None):
    """Boolean [N,3h,3t] scoring masks at target month index t=origin+h (0-based)."""
    m=m or masks(seed);obj=ref['object_id'];o=ref['forecast_origin']
    t=o[:,None]+np.array([1,2,3])[None,:]           # (N,3)
    out={}
    out['full_noisy']=np.ones((len(obj),3,3),bool)
    sch=(m['within_age_range'][obj[:,None],t]&m['scheduled_observation'][obj[:,None],t])  # (N,3)
    out['age_scheduled']=np.repeat(sch[:,:,None],3,axis=2)
    vm=m['variable_measured'][obj][:,[2,3,4]]        # (N,3t)
    out['age_scheduled_measured']=out['age_scheduled']&vm[:,None,:]
    out['actual_visible']=m['final_observed'][obj[:,None,None],t[:,:,None],np.array([2,3,4])[None,None,:]]
    return out,t
def rmse(r):return float(np.sqrt(np.mean(r*r))) if r.size else np.nan
def gain(c,m):return 100*(c-m)/c if (c and np.isfinite(c) and np.isfinite(m)) else np.nan

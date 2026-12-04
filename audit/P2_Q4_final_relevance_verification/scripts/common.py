"""Shared loaders / frozen-model inference for the P2 Damage frozen-model counterfactual test.
Read-only on all inputs; writes only under audit/P2_damage_frozen_counterfactual."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import sys, json, hashlib
import numpy as np, pandas as pd

ROOT = Path(r'D:\P2_0927_01')
D5 = ROOT / 'outputs/tft_formal_gpu/20261004_200259_ET'
D4 = ROOT / 'outputs/incomplete_dataset_build/20261004_192231_ET'
SRC = ROOT / 'outputs/extended_monthly_source/20261004_184616_ET'
OUT = ROOT / 'audit/P2_Q4_final_relevance_verification'
PREV = ROOT / 'audit/P2_damage_frozen_counterfactual'
SUP = OUT / 'supporting'
CF = OUT / 'predictions'
SEEDS = [613, 827, 1031, 1217, 1459]
METHODS = ['self_only', 'matched_basket', 'wrong_basket']
TARGETS = ['Csurf', 'Crebar', 'Damage']
TCH = {'Csurf': 2, 'Crebar': 3, 'Damage': 4}
DAMAGE_SLOTS = [4, 9, 14, 19]
NO_DONOR = [0.0, 0.0, 1.0, 1.0]  # value, count/9, staleness/60, missing indicator
# condition -> (model method, checkpoint file, reference key, damage-slot override)
CONDITIONS = {
    'S': ('self_only', 'best.pt', 'self_only', False),
    'A': ('matched_basket', 'best.pt', 'matched_basket', False),
    'B': ('matched_basket', 'best.pt', 'self_only', False),
    'C': ('matched_basket', 'best.pt', 'matched_basket', True),
    'D': ('matched_basket', 'best.pt', 'wrong_basket', False),
    'W': ('wrong_basket', 'best.pt', 'wrong_basket', False),
    'E': ('matched_basket', 'last.pt', 'matched_basket', False),
    'F': ('self_only', 'last.pt', 'self_only', False),
}

def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def manifest():
    return pd.read_csv(D5 / 'fixed_checkpoint_manifest.csv', encoding='utf-8-sig')

def stats(seed): return read(D4 / f'seed_{seed}/training_statistics.json')
def schema(): return read(D4 / 'feature_schema.json')
def test_cache(seed): return load(D5 / f'cache/seed_{seed}/test.npz')
def formal(seed, method): return load(D5 / f'evaluation/seed_{seed}_{method}_predictions.npz')
def masks(seed): return load(D4 / f'seed_{seed}/visible/frozen_masks.npz')
def source(seed): return load(SRC / f'seed_{seed}/monthly_source.npz')

def reference(cache, cond):
    _, _, key, override = CONDITIONS[cond]
    ref = cache[key].copy()
    if override:
        ref[:, DAMAGE_SLOTS] = np.array(NO_DONOR, np.float32)
    return ref

def setup_torch():
    import torch
    assert torch.cuda.is_available()
    torch.cuda.set_device(0); torch.set_num_threads(4); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch

def infer(seed, cond, cache, st, sch):
    """Same data path as D5/evaluate.py: TensorDataset order, batch 128, shuffle False, adapter.pack/predict."""
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapter import create_model, pack, predict
    method, ck, _, _ = CONDITIONS[cond]
    path = D5 / f'seed_{seed}/{method}/{ck}'
    model = create_model(sch)
    chk = torch.load(path, map_location='cpu', weights_only=(ck == 'best.pt'))
    model.load_state_dict(chk['model_state']); model.eval()
    ref = reference(cache, cond)
    ds = TensorDataset(*[torch.from_numpy(a) for a in [cache['encoder'], cache['decoder'], cache['static'], ref, cache['target'], cache['mask'], cache['window_id']]])
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    out, seen = [], []
    with torch.no_grad():
        for b in dl:
            x, _, _, ids = pack(b, st); p = predict(model, x)
            assert torch.isfinite(p).all(); out.append(p.cpu().numpy()); seen.extend(ids.tolist())
    torch.cuda.synchronize(); assert np.array_equal(seen, cache['window_id'])
    scale = np.array(st['target'])
    pred = np.concatenate(out).astype(np.float64) * scale[:, 1] + scale[:, 0]
    epoch = int(chk['epoch'])
    del model, chk; torch.cuda.empty_cache()
    return pred, epoch, str(path)

def load_model(seed, method='matched_basket', ck='best.pt'):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapter import create_model
    path = D5 / f'seed_{seed}/{method}/{ck}'
    model = create_model(schema())
    chk = torch.load(path, map_location='cpu', weights_only=(ck == 'best.pt'))
    model.load_state_dict(chk['model_state']); model.eval()
    return model, str(path), int(chk['epoch'])

def infer_ref(model, cache, ref, st):
    """Same batching/packing as D5/evaluate.py with an arbitrary 20-dim reference array (float32)."""
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    from adapter import pack, predict
    assert ref.shape == cache['matched_basket'].shape and ref.dtype == np.float32 and np.isfinite(ref).all()
    ds = TensorDataset(*[torch.from_numpy(a) for a in [cache['encoder'], cache['decoder'], cache['static'], ref, cache['target'], cache['mask'], cache['window_id']]])
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    out, seen = [], []
    with torch.no_grad():
        for b in dl:
            x, _, _, ids = pack(b, st); p = predict(model, x)
            assert torch.isfinite(p).all(); out.append(p.cpu().numpy()); seen.extend(ids.tolist())
    torch.cuda.synchronize(); assert np.array_equal(seen, cache['window_id'])
    scale = np.array(st['target'])
    return np.concatenate(out).astype(np.float64) * scale[:, 1] + scale[:, 0]

def save_pred(seed, cond, pred, cache, **extra):
    CF.mkdir(exist_ok=True)
    np.savez_compressed(CF / f'seed_{seed}_{cond}.npz', prediction=pred, object_id=cache['object_id'], forecast_origin=cache['forecast_origin'],
                        window_id=cache['window_id'], cell=cache['cell'], condition=np.array(cond), **extra)

"""CPU forward pass with the UNCHANGED frozen adapter logic (device moved cuda->cpu only)."""
import numpy as np, torch, json, types, sys, re
from pathlib import Path
F=Path("/mnt/user-data/uploads/P2_0927_1113/outputs/formal_matrix_20261014_0813")
torch.set_num_threads(2); torch.use_deterministic_algorithms(True,warn_only=True)
src=(F/'adapter.py').read_text()
src_cpu=src.replace(".cuda(0,non_blocking=True)","").replace(".cuda(0)","").replace(",device='cuda'","")
assert "cuda" not in src_cpu.replace("CUDA",""), "cuda left"
am=types.ModuleType('frozen_adapter_cpu'); exec(compile(src_cpu,'adapter_cpu.py','exec'),am.__dict__)
schema=json.loads((F/'feature_schema.json').read_text(encoding='utf-8-sig'))
def load(ckpt):
    m=am.create_model(schema); cp=torch.load(ckpt,map_location='cpu',weights_only=False); m.load_state_dict(cp['model'],strict=True); m.eval(); m.requires_grad_(False); return m
def run(model,enc,dec,sta,ref,stats,noref=False,bs=128):
    n=len(enc); out=[]; ss=np.array(stats['target'])
    with torch.inference_mode():
        for st in range(0,n,bs):
            en=min(st+bs,n); r=np.zeros((en-st,20),np.float32) if noref else np.array(ref[st:en],copy=True)
            batch=tuple(torch.from_numpy(x) for x in [np.array(enc[st:en]),np.array(dec[st:en]),np.array(sta[st:en]),r,np.zeros((en-st,3,3),np.float32),np.zeros((en-st,3,3),bool),np.arange(st,en)])
            x,_,_,_=am.pack(batch,stats); out.append(am.predict(model,x).numpy())
    return np.concatenate(out).astype(np.float64)*ss[:,1]+ss[:,0]

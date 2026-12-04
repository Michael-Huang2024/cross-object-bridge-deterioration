from common import *
import traceback
def main():
 import torch
 assert torch.cuda.is_available(),'CUDA unavailable; CPU fallback prohibited'
 torch.cuda.set_device(0);assert 'RTX 4060' in torch.cuda.get_device_name(0)
 from runtime import run_one,BudgetPause
 manifest=read('run_manifest.json');scenario=sys.argv[1];s=int(sys.argv[2]);group=[r for r in manifest if r['scenario']==scenario and r['training_seed']==s]
 assert [r['model'] for r in group]==['G0','G5-noRef','G5']
 try:
  for r in group:run_one(r,manifest)
 except BudgetPause as e:print(str(e),flush=True);return 20
 except Exception as e:
  err=traceback.format_exc();temporary=isinstance(e,OSError) and (getattr(e,'winerror',None) in [32,33] or getattr(e,'errno',None) in [11,16])
  write('worker_failure.json',dict(time=now(),pid=os.getpid(),scenario=scenario,training_seed=s,temporary=temporary,error=err));print(err,flush=True);return 75 if temporary else 1
 return 0
if __name__=='__main__':sys.exit(main())

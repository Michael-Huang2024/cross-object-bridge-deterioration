from common import *
import torch,subprocess
assert torch.cuda.is_available(),'CUDA unavailable; CPU fallback is prohibited'
torch.cuda.set_device(0)
name=torch.cuda.get_device_name(0);assert 'RTX 4060' in name,name
free,total=torch.cuda.mem_get_info(0)
data=dict(time=now(),pid=os.getpid(),python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],device=0,gpu=name,free_bytes=free,total_bytes=total,available=True,nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader'],text=True))
write('gpu_preflight.json',data);print(json.dumps(data),flush=True)

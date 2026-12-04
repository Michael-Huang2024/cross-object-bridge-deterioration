"""Equal 1/9 target x horizon RMSE; no model, no optimizer."""
import torch
class _ZeroSafeSqrt(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):
  y=torch.sqrt(x);ctx.save_for_backward(y);return y
 @staticmethod
 def backward(ctx,gradient):
  (y,)=ctx.saved_tensors;g=torch.zeros_like(y);positive=y>0;g[positive]=gradient[positive]/(2*y[positive]);return g
def components(pred,target,mask):
 if pred.shape!=target.shape or mask.shape!=pred.shape or pred.ndim!=3 or pred.shape[1:]!=(3,3):raise ValueError('Expected [batch,horizon3,target3]')
 m=mask.bool()
 if not torch.isfinite(pred[m]).all() or not torch.isfinite(target[m]).all():raise ValueError('Nonfinite observed residual')
 # Replace ignored operands BEFORE subtraction, so hidden NaN/Inf cannot propagate.
 diff=torch.where(m,pred,torch.zeros_like(pred))-torch.where(m,target,torch.zeros_like(target))
 return (diff*diff).sum(dim=0),m.sum(dim=0)
def masked_rmse(pred,target,mask):
 sse,n=components(pred,target,mask);rmse=_ZeroSafeSqrt.apply(sse/n.clamp_min(1));loss=rmse.sum()/9
 return loss,dict(count=n,sse=sse,rmse=rmse,skip_update=not bool(n.any()),zero_support=n==0)
class EpochAccumulator:
 def __init__(self):self.sse=torch.zeros((3,3),dtype=torch.float64);self.count=torch.zeros((3,3),dtype=torch.int64)
 def update(self,pred,target,mask):
  s,n=components(pred.detach().double().cpu(),target.detach().double().cpu(),mask.detach().cpu());self.sse+=s;self.count+=n
 def compute(self,require_all=True):
  if require_all and (self.count==0).any():raise ValueError('Epoch target/horizon has zero support; invalid selection metric')
  if not self.count.any():return None
  return (torch.sqrt(self.sse/self.count.clamp_min(1)).sum()/9).item()

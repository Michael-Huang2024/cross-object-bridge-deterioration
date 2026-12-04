import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import MultiLoss,RMSE
class NormalizedTFT(TemporalFusionTransformer):
 """Unchanged official TFT forward; output boundary deliberately stays standardized."""
 def transform_output(self,prediction,target_scale,**kwargs):
  #4B already normalizes targets. No dataset normalizer/refit or inverse-transform here.
  return prediction
def mapping(schema):
 enc=schema['encoder_features'];static=schema['static_features']+['basket_'+x for x in schema['basket_features']]
 return dict(x_reals=enc+static,encoder_variables=enc,decoder_variables=schema['decoder_features'],static_variables=static,age_encoder_index=20,age_decoder_x_reals_index=20,basket_start_index=25,output_order=schema['target_axis'],output_scale='4B standardized target space',target_scale='frozen training center/scale supplied as metadata, identity output boundary avoids double transform',decoder_forbidden_slots=list(range(20)),architecture='official pytorch_forecasting.TemporalFusionTransformer; only transform_output overridden')
def create_model(schema):
 m=mapping(schema)
 return NormalizedTFT(hidden_size=32,hidden_continuous_size=16,attention_head_size=4,lstm_layers=1,dropout=.1,learning_rate=.001,max_encoder_length=60,output_size=[1]*len(schema['target_axis']),loss=MultiLoss([RMSE() for _ in schema['target_axis']]),static_reals=m['static_variables'],time_varying_reals_encoder=m['encoder_variables'],time_varying_reals_decoder=m['decoder_variables'],x_reals=m['x_reals'],x_categoricals=[],static_categoricals=[],time_varying_categoricals_encoder=[],time_varying_categoricals_decoder=[],embedding_sizes={},logging_metrics=torch.nn.ModuleList([]),optimizer='adam',weight_decay=0.,reduce_on_plateau_patience=1000,log_interval=-1).float().cuda(0)
def pack(batch,stats):
 encoder,decoder,static,ref,target,mask,ids=batch
 encoder=encoder.cuda(0,non_blocking=True);decoder=decoder.cuda(0,non_blocking=True);context=torch.cat([static,ref],dim=-1).cuda(0,non_blocking=True);b=len(encoder)
 ec=torch.cat([encoder,context[:,None,:].expand(-1,60,-1)],dim=-1)
 dc=torch.cat([torch.zeros((b,3,20),device='cuda'),decoder,context[:,None,:].expand(-1,3,-1)],dim=-1)
 x=dict(encoder_cont=ec,decoder_cont=dc,encoder_cat=torch.empty((b,60,0),dtype=torch.long,device='cuda'),decoder_cat=torch.empty((b,3,0),dtype=torch.long,device='cuda'),encoder_lengths=torch.full((b,),60,dtype=torch.long,device='cuda'),decoder_lengths=torch.full((b,),3,dtype=torch.long,device='cuda'),target_scale=[torch.tensor(z,dtype=torch.float32,device='cuda')[None,:].expand(b,-1) for z in stats['target']])
 return x,target.cuda(0,non_blocking=True),mask.cuda(0,non_blocking=True),ids
def predict(model,x):return torch.cat(model(x).prediction,dim=-1)

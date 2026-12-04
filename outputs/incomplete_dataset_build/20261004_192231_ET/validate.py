from common import *
from interfaces import VisibleStore,InputReader,SupervisionReader,QueryDataset,fit_statistics
from evaluation_only import EvaluationReader
from masked_loss import masked_rmse,EpochAccumulator
import torch,copy
OUT=output_arg();cfg=frozen(OUT);checks=[];samples=[]
def ck(seed,name,ok,detail=''):checks.append(dict(seed=seed,check=name,passed=bool(ok),detail=detail))
def rejects(fn):
 try:fn();return False
 except (ValueError,KeyError):return True
prevlabels=pd.read_csv(DESIGN/'label_availability.csv');prevlabels=prevlabels[prevlabels.stage.isin(['recommended_development','formal_metadata_only'])&(prevlabels.scenario=='D00')]
prevdon=pd.read_csv(DESIGN/'donor_availability.csv');prevdon=prevdon[prevdon.scenario=='D00'];nowlabels=pd.read_csv(OUT/'label_counts.csv');nowdon=pd.read_csv(OUT/'donor_availability.csv')
for seed in SEEDS:
 folder=OUT/f'seed_{seed}';store=VisibleStore(folder/'visible/common_visible.npz');a=store.a;m=a['observed_mask'];statistics=read(folder/'training_statistics.json');frozenm=load(DESIGN/f'masks/seed_{seed}/D00.npz')
 with np.load(SOURCE/f'seed_{seed}/monthly_source.npz') as z:
  noisy=z['noisy'];ck(seed,'persisted_visible_values_exact_and_hidden_NaN',exact(a['values'][m],noisy[m]) and np.isnan(a['values'][~m]).all())
  ev=EvaluationReader(OUT/f'isolated_evaluation/seed_{seed}/test_truth.npz',purpose='offline_test_evaluation').a
  expected=np.stack([noisy[ev['object_id'],ev['forecast_origin']+h,2:] for h in [1,2,3]],axis=1);ck(seed,'isolated_test_truth_exact_no_performance_computed',exact(expected,ev['y_true']))
 ck(seed,'mask_ID_partition_age_exact',all(np.array_equal(a[k],frozenm['final_observed'] if k=='observed_mask' else frozenm[k]) for k in ['observed_mask','original_object_id','cell','kind','partition','age_months']))
 # Roundtrip visible CSV checks; no masks or values adjusted on failure.
 frame=pd.read_csv(folder/'visible/visible_monthly.csv.gz',float_precision='round_trip');ck(seed,'long_table720_rows_per_object_no_duplicates',len(frame)==360000 and not frame.duplicated(['dataset_seed','original_object_id','simulation_step_index']).any() and frame.groupby('original_object_id').age_months.nunique().eq(720).all());ck(seed,'long_table_values_exact',exact(frame[CHANNELS].to_numpy().reshape(500,720,5),a['values']));del frame
 for part in PARTS:
  q=store.queries(folder/'queries'/f'{part}.npz',part);ii,oo=np.where(frozenm['query_eligible']&(a['partition'][:,None]==part));ck(seed,'query_indices_match4A_'+part,np.array_equal(ii,q['object_id']) and np.array_equal(oo,q['forecast_origin']))
  if part!='test':
   sup=SupervisionReader(folder/'supervision'/f'{part}.npz',statistics,part);raw=np.stack([a['values'][ii,oo+h,2:] for h in [1,2,3]],axis=1);mm=np.isfinite(raw);ck(seed,'supervision_only_visible_'+part,np.array_equal(mm,sup.a['target_observed_mask']) and exact(raw[mm],sup.a['target_values'][mm]) and np.all(sup.a['target_values'][~mm]==0))
   active=mm.any(axis=(1,2));ck(seed,'zero_label_exclusions_exact_'+part,np.array_equal(np.flatnonzero(active),sup.indices()))
  rowids=[0,len(ii)//2,len(ii)-1]
  for method in METHODS:
   reader=InputReader(store,statistics,part)
   provenance=load(folder/'donor_provenance'/f'{part}_{method}.npz') if method!='self_only' else None
   for r in rowids:
    features=reader.get(int(ii[r]),int(oo[r]),method);base=reader.get(int(ii[r]),int(oo[r]),'self_only')
    ck(seed,f'shared_own_input_age_shapes_{part}_{method}_{r}',all(np.array_equal(features[k],base[k]) for k in ['encoder_cont','decoder_known','static_configuration','own_observed_mask']) and features['encoder_cont'].shape==(60,22) and features['decoder_known'].shape==(3,2) and np.array_equal(features['encoder_cont'][:,20],np.arange(oo[r]-58,oo[r]+2)/720) and np.array_equal(features['decoder_known'][:,0],(oo[r]+np.arange(2,5))/720) and all(np.isfinite(features[k]).all() for k in ['encoder_cont','decoder_known','basket_context','static_configuration']))
    if provenance is not None:ck(seed,f'ondemand_provenance_exact_{part}_{method}_{r}',np.array_equal(features['source_object_ids'],provenance['source_object_ids'][r]) and np.array_equal(features['source_step_indices'],provenance['source_step_indices'][r]) and np.array_equal(features['basket_count'],provenance['count'][r]))
   ds=QueryDataset(folder,part,method);first=ds[0];ck(seed,'shared_supervision_query_rows_'+part+'_'+method,np.array_equal(ds.rows,np.flatnonzero(load(folder/'supervision'/f'{part}.npz')['target_observed_mask'].any(axis=(1,2))) if part!='test' else np.arange(len(ii))) and (first[1] is None if part=='test' else first[1][0].shape==(3,3)))
  # Find actual empty-history and empty-basket queries, and retain them in every dataset.
  if part=='test':
   source_count=load(folder/'donor_provenance/test_matched_basket.npz')['count'];empty=np.flatnonzero((source_count==0).all(axis=1));ck(seed,'empty_donor_queries_retained',all(len(QueryDataset(folder,'test',method))==len(ii) for method in METHODS),str(len(empty))+' all-channel empty queries')
   if len(empty):
    r=int(empty[0]);f=InputReader(store,statistics,'test').get(int(ii[r]),int(oo[r]),'matched_basket');ck(seed,'empty_donor_fallback_flags',np.all(f['basket_context'][:10]==0) and np.all(f['basket_context'][10:]==1))
  samples.append(dict(seed=seed,partition=part,object_id=int(ii[0]),forecast_origin=int(oo[0]),history_first_age=int(oo[0]-58),history_last_age=int(oo[0]+1),encoder_age_column=20,encoder_first_age_scaled=(oo[0]-58)/720,encoder_last_age_scaled=(oo[0]+1)/720,decoder_ages_scaled=[(int(oo[0])+h+1)/720 for h in [1,2,3]],shapes={'encoder':[60,22],'decoder':[3,2],'static':[3],'basket':[20]}))
 for _,row in nowlabels[nowlabels.seed==seed].iterrows():
  p=prevlabels[(prevlabels.seed==seed)&(prevlabels.partition==row.partition)&(prevlabels.target==row.target)&(prevlabels.horizon==row.horizon)].iloc[0]
  ck(seed,f'4A_label_counts_{row.partition}_{row.target}_H{row.horizon}',all(int(row[k])==int(p[k]) for k in ['candidate_windows','available_label_slots','windows_any_valid_label','windows_no_valid_label']))
 for _,row in nowdon[nowdon.seed==seed].iterrows():
  p=prevdon[(prevdon.seed==seed)&(prevdon.partition==row.partition)&(prevdon.variable==row.variable)].iloc[0];cols=[k for k in nowdon.columns if k not in ['seed','partition','variable']]
  ck(seed,f'4A_donor_counts_staleness_{row.partition}_{row.variable}',all(np.isclose(row[k],p[k],atol=2e-14,rtol=0,equal_nan=True) for k in cols),'2e-14 only for CSV floating representation; discrete indices/masks exact')
 ck(seed,'input_and_supervision_reject_test_evaluation_package',rejects(lambda:VisibleStore(OUT/f'isolated_evaluation/seed_{seed}/test_truth.npz')) and rejects(lambda:SupervisionReader(OUT/f'isolated_evaluation/seed_{seed}/test_truth.npz',statistics,'train')))
 if seed==101:
  q=store.queries(folder/'queries/train.npz','train')
  altered=copy.deepcopy(a);altered['values'][a['partition']!='train']=777777.
  ck(seed,'heldout_values_do_not_change_training_statistics',fit_statistics(altered,q)==statistics)
  altered=copy.deepcopy(a);altered['values'][~m]=-777777.
  ck(seed,'hidden_values_do_not_change_training_statistics',fit_statistics(altered,q)==statistics)
  qt=store.queries(folder/'queries/test.npz','test')
  for r in [0,len(qt['object_id'])//2,len(qt['object_id'])-1]:
   i=int(qt['object_id'][r]);o=int(qt['forecast_origin'][r]);reader=InputReader(store,statistics,'test')
   for mode in ['hidden','future']:
    altered=copy.deepcopy(a)
    if mode=='hidden':altered['values'][~m]=np.nan_to_num(altered['values'][~m],nan=123456.)
    else:altered['values'][:,o+1:]=-987654.;altered['observed_mask'][:,o+1:]=~m[:,o+1:]
    proxy=object.__new__(VisibleStore);proxy.a=altered;other=InputReader(proxy,statistics,'test')
    for method in METHODS:
     x=reader.get(i,o,method);y=other.get(i,o,method);ck(seed,f'{mode}_perturbation_invariance_{r}_{method}',all(np.array_equal(x[k],y[k]) for k in x))
 print('Validated D00 seed',seed,flush=True)
# Hand tensors only: these are loss fixtures, not model predictions or performance results.
pred=torch.arange(27,dtype=torch.float64).reshape(3,3,3).div(10).requires_grad_();target=torch.ones_like(pred);mask=torch.ones_like(pred,dtype=torch.bool);mask[0,0,:]=False;mask[1,1,1:]=False;mask[2,2,0]=False
loss,info=masked_rmse(pred,target,mask);manual=sum(float(torch.sqrt(((pred.detach()[:,h,j][mask[:,h,j]]-target[:,h,j][mask[:,h,j]])**2).mean())) for h in range(3) for j in range(3))/9
ck(101,'loss_hand_equal_nine_component_RMSE',abs(loss.item()-manual)<1e-12)
loss.backward();g=pred.grad.clone();ck(101,'missing_labels_zero_gradient',torch.equal(g[~mask],torch.zeros_like(g[~mask])))
changed=target.clone();changed[~mask]=float('nan');p2=pred.detach().clone().requires_grad_();l2,_=masked_rmse(p2,changed,mask);l2.backward();ck(101,'missing_label_nan_value_irrelevant',l2.item()==loss.item() and torch.equal(p2.grad,g))
empty=torch.zeros_like(mask);p3=pred.detach().clone().requires_grad_();le,ie=masked_rmse(p3,torch.full_like(p3,float('nan')),empty);le.backward();ck(101,'all_empty_loss_zero_gradients_skip_update',le.item()==0 and ie['skip_update'] and torch.equal(p3.grad,torch.zeros_like(p3)))
perfect=target.detach().clone().requires_grad_();lp,_=masked_rmse(perfect,target,mask);lp.backward();ck(101,'perfect_prediction_zero_loss_finite_zero_subgradient',lp.item()==0 and torch.equal(perfect.grad,torch.zeros_like(perfect)))
acc=EpochAccumulator();acc.update(pred[:1],target[:1],mask[:1]);acc.update(pred[1:],target[1:],mask[1:]);ck(101,'epoch_SSE_count_matches_full_not_batch_mean',abs(acc.compute()-manual)<1e-12)
none=EpochAccumulator();none.update(pred,target,empty);ck(101,'unsupported_epoch_metric_rejected',rejects(lambda:none.compute()) and none.compute(require_all=False) is None)
# A real seed101 visible supervision sample, with arbitrary fixed residual fixture.
sup=SupervisionReader(OUT/'seed_101/supervision/train.npz',read(OUT/'seed_101/training_statistics.json'),'train');yy,mm=sup.get(sup.indices()[:32]);y=torch.tensor(yy,dtype=torch.float64);m=torch.tensor(mm);p=(y+.25).requires_grad_();ls,ins=masked_rmse(p,y,m);ls.backward();ck(101,'seed101_visible_sample_loss_gradient_mask',np.isfinite(ls.item()) and torch.equal(p.grad[~m],torch.zeros_like(p.grad[~m])) and not ins['skip_update'])
write(OUT/'loss_fixture_results.json',dict(hand_loss=loss.item(),manual_loss=manual,epoch_loss=acc.compute(),empty_loss=le.item(),seed101_fixture_loss=ls.item(),interpretation='arbitrary residual fixtures only, no model performance; no optimizer or TFT instantiated'))
csvwrite(OUT/'validation_checks.csv',pd.read_csv(OUT/'build_checks.csv').to_dict('records')+checks);write(OUT/'age_feature_samples.json',samples)
print('Validation checks',len(checks),'failures',sum(not r['passed'] for r in checks),flush=True)

from build import *
cfg=json.loads((O/'frozen_config.json').read_text());plan=pd.read_csv(O/'object_plan.csv')
with np.load(O/'visible/database.npz') as z:v={k:z[k] for k in z.files}
checks=[];records=[]
for part in ['train','validation','test']:
 ids=v['partition']==part
 for j,ch in enumerate(cfg['channels']):
  observed=int(v['mask'][ids,:,j].sum());grid=int(ids.sum()*720);inage=int(v['in_age'][ids].sum())
  records.append(dict(partition=part,channel=ch,objects=int(ids.sum()),visible_values=observed,full_grid_denominator=grid,full_grid_missing_fraction=1-observed/grid,assigned_range_denominator=inage,assigned_range_missing_fraction=1-observed/inage))
csv('missingness_counts.csv',records)
expected=v['in_age'][:,:,None]&v['scheduled'][:,:,None]&~v['point_deleted'][:,:,None]&~v['block_deleted'][:,:,None]&v['measured'][:,None,:]
assert np.array_equal(expected,v['mask']);checks.append(dict(check='layered_mask_exact',passed=True))
assert v['values'].shape==(500,720,5) and np.array_equal(np.isfinite(v['values']),v['mask']);checks.append(dict(check='visible_values_finite_iff_mask',passed=True))
stats=json.loads((O/'training_statistics.json').read_text());tr=v['partition']=='train';E3=v['measured'][:,2:].all(1)
alt=v['values'].copy();alt[~tr]=987654;alt[~v['mask']]=123456
for j,ch in enumerate(cfg['channels']):
 ids=tr&(E3 if j>=2 else True);x=alt[ids,:,j][v['mask'][ids,:,j]];computed=[float(x.mean()),float(x.std()) or 1.];assert computed==stats['channels'][j]
checks.append(dict(check='validation_test_hidden_perturbation_does_not_change_training_statistics',passed=True))
for part in ['train','validation']:
 for arm in cfg['arms']:
  path=O/'cache'/f'{part}_{arm}';ii=np.load(path/'object_id.npy');oo=np.load(path/'forecast_origin.npy');src=np.load(path/'source_object.npy');tt=np.load(path/'source_time.npy');mask=src>=0
  assert np.all(v['partition'][ii]==part)
  assert np.all(v['partition'][src[mask]]==part)
  assert np.all(np.where(mask,v['cell'][np.maximum(src,0)]==v['cell'][ii,None,None],True))
  assert np.all(np.where(mask,src!=ii[:,None,None],True))
  assert np.all(np.where(mask,(tt>=oo[:,None,None]-59)&(tt<=oo[:,None,None]),True))
  rr,don,ch=np.where(mask);assert v['mask'][src[mask],tt[mask],ch].all()
  if arm=='G2':assert v['measured'][src[mask],:2].all() and not mask[:,:,2:].any()
  checks.append(dict(check=f'{part}_{arm}_all_donor_records_same_cell_part_visible_causal',passed=True))
for part in ['train','validation']:
 a=O/'cache'/f'{part}_G0';b=O/'cache'/f'{part}_G2'
 for k in ['encoder','decoder','static','target','mask','window_id']:
  assert np.array_equal(np.load(a/f'{k}.npy'),np.load(b/f'{k}.npy'))
checks.append(dict(check='G0_G2_all_common_inputs_labels_queries',passed=True))
for k in ['encoder','decoder','static','reference','source_object','source_time']:
 assert np.array_equal(np.load(O/'cache/validation_G5'/f'{k}.npy'),np.load(O/'cache/validation_G55'/f'{k}.npy'))
checks.append(dict(check='G5_G55_same_validation_input_and_reference',passed=True))
csv('additional_data_checks.csv',checks)
# Counts are actual unique visible object/month labels, and separately overlapping query-label appearances.
rows=[]
for part in ['train','validation']:
 for arm in cfg['arms']:
  p=O/'cache'/f'{part}_{arm}';ii=np.load(p/'object_id.npy');o=np.load(p/'forecast_origin.npy');m=np.load(p/'mask.npy');chs=cfg['channels'] if arm=='G55' else cfg['channels'][2:]
  for j,ch in enumerate(chs):
   r,h=np.where(m[:,:,j]);keys=ii[r].astype(np.int64)*720+o[r]+h+1
   rows.append(dict(partition=part,arm=arm,target=ch,label_appearances=len(keys),unique_object_month_labels=len(np.unique(keys)),objects_with_labels=len(np.unique(ii[r]))))
csv('unique_label_counts.csv',rows)
write('mask_probability_realization.json',dict(block_selection='independent Bernoulli0.5 fixed before generation; not an exact250 quota',actual_block_objects=int((plan.block_start>=0).sum()),total_objects=500,probability=.5,source_age_full_count=int((plan.age_type=='full').sum()),zero_dimensional_objects=int((plan.dimension==0).sum())))
print('ADDITIONAL_CHECKS',len(checks),flush=True)

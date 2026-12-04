"""SHA-256 of every input read in this verification round."""
from c2 import *
files=[NS/'latent.npz',NS/'visible.npz',FM/'protocol.json',FM/'prepare.py',FM/'common.py',FM/'legacy_data_snapshot.py']
files+=[FM/f'cache/normal07_r3_train_{a}/{k}.npy' for a in ['G0','G5'] for k in ['object_id','forecast_origin','mask']]+[FM/f'cache/normal07_r3_train_G5/{k}.npy' for k in ['source_object','source_time']]
files+=[IE/f for f in ['protocol.json','analyze_independent.py','summary_metrics.csv','run_metrics.csv','object_error_summaries.csv','bootstrap_intervals.csv','bootstrap_group_weights.npy','bootstrap_group_index.csv','input_descriptors.csv','selection_manifest.csv','query_manifest.csv']]
files+=[IE/f'source/block_{b:02d}/{k}.npy' for b in range(13) for k in ['latent','mask']]+[IE/'source/block_00/object_metadata.csv']
pd.DataFrame([dict(windows_path='D:\\P2_0927_01\\'+str(f.relative_to(ROOT)).replace('/','\\'),bytes=f.stat().st_size,sha256=sha(f)) for f in files]).to_csv(OUT/'input_manifest_sha256.csv',index=False)
print(len(files))

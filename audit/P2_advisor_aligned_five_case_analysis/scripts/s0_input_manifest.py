"""Record SHA-256 of every input read by this audit (read-only copies of D:\\P2_0927_01)."""
from common import *
files=[]
for s in SEEDS:
    files+=[SRC/f'seed_{s}/monthly_source.npz']+[B5/'evaluation'/f'seed_{s}_{m}_predictions.npz' for m in METHODS]
    base=B4/f'seed_{s}';files+=[base/'visible/object_plans.csv',base/'visible/frozen_masks.npz',base/'visible/common_visible.npz',base/'queries/test.npz',base/'supervision/train.npz',base/'donor_provenance/test_matched_basket.npz',base/'donor_provenance/test_wrong_basket.npz']
files+=[B6/'main_metrics.csv',B6/'paired_improvements.csv',B6/'subgroup_paired_improvements.csv',ROOT/'Paper2_Supplementary_Material_20261020_v74.docx']
rows=[dict(windows_path='D:\\P2_0927_01\\'+str(f.relative_to(ROOT)).replace('/','\\'),bytes=f.stat().st_size,sha256=sha(f)) for f in files]
pd.DataFrame(rows).to_csv(OUTDIR/'input_manifest_sha256.csv',index=False);print(len(rows),'inputs hashed')

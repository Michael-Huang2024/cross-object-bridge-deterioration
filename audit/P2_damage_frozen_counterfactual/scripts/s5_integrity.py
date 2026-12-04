"""Step 6: confirm read-only inputs are unchanged (formal predictions vs D5 prediction_manifest; checkpoints vs frozen manifest)."""
from common import *
pm = pd.read_csv(D5 / 'evaluation/prediction_manifest.csv', encoding='utf-8-sig')
rows = [dict(path=r.path, expected=r.sha256, now=sha(r.path)) for r in pm.itertuples()]
rows += [dict(path=r.path, expected=r.sha256, now=sha(r.path)) for r in manifest().itertuples()]
d = pd.DataFrame(rows); d['unchanged'] = d.expected == d.now; d.to_csv(SUP / 's5_input_integrity.csv', index=False)
print(len(d), 'files checked; all unchanged:', bool(d.unchanged.all()))

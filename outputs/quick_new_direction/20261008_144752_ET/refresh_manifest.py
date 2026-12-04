"""Run after all redirected logs finish; avoids hashing an actively growing console log."""
from build import *
rows=[]
for p in O.rglob('*'):
 if p.is_file() and p.name!='output_manifest_sha256.csv':rows.append(dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)))
csv('output_manifest_sha256.csv',rows)
print('Output manifest refreshed:',len(rows))

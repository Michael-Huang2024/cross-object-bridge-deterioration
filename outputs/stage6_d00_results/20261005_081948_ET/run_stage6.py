"""Single entry, saved-array analysis then report/figures, final hash verification."""
from analyze import *
import subprocess,sys
for name in ['analyze.py','report_and_figures.py']:
 subprocess.run([sys.executable,'-X','utf8','-B',str(OUT/name)],check=True,cwd=OUT)
inputs=pd.read_csv(OUT/'input_manifest.csv');assert all(sha(r.path)==r.sha256 for r in inputs.itertuples())
save('output_manifest_sha256.csv',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='output_manifest_sha256.csv'])
write(OUT/'delivery_status.json',dict(completed=True,source_files_unchanged=True,analysis=read(OUT/'analysis_status.json'),figures=3,PNG=3,vector_PDF=3,visual_review='pending',inference=False,training=False))
print('Stage6 numerical analysis and artifacts complete; inspect PNG/PDF previews before delivery.')

"""Single entry for Stage7. Run in a new directory, never reuse completed output."""
from pathlib import Path
import subprocess,sys,time,json
OUT=Path(__file__).resolve().parent
assert not (OUT/'analysis_status.json').exists(),'Completed directory protected: copy scripts to a new directory'
start=time.perf_counter()
for script in ['analyze_stage7.py','report_and_figures.py']:
    subprocess.run([sys.executable,'-X','utf8','-B',str(OUT/script)],check=True,cwd=OUT)
(OUT/'pipeline_runtime.json').write_text(json.dumps({'pipeline_seconds':time.perf_counter()-start,'manual_visual_review':'required before packaging'}),encoding='utf-8')
print('Analysis and figures complete; review PNG and rendered PDF previews, then run finalize_stage7.py.')

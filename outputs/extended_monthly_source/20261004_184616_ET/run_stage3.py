"""Single entry; existing output/config is never reused or overwritten."""
from common import *
import subprocess,sys
OUT=output_arg()
assert not (OUT/'extension_config.json').exists(),'Existing frozen version: use a NEW output directory'
if OUT.exists():assert not any(p.is_file() and p.suffix not in ['.py','.md'] for p in OUT.iterdir()),'Output must be empty or contain scripts/docs only'
for name in ['prepare.py','extend.py','diagnose.py','plot_diagnostics.py','finalize.py']:
    subprocess.run([sys.executable,'-B',str(Path(__file__).parent/name),'--output',str(OUT)],check=True)

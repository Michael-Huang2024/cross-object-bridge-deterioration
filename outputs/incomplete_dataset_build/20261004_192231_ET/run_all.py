from common import *
import subprocess,sys
OUT=output_arg();assert not (OUT/'build_config.json').exists(),'Use a new output directory'
for name in ['build.py','validate.py','finalize.py']:
 subprocess.run([sys.executable,'-B',str(Path(__file__).parent/name),'--output',str(OUT)],check=True)

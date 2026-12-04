from design_common import *
import subprocess,sys
OUT=output_arg();assert not (OUT/'candidate_design_config.json').exists(),'Use a fresh output directory'
for name in ['run_design.py','write_report.py']:
 subprocess.run([sys.executable,'-B',str(Path(__file__).parent/name),'--output',str(OUT)],check=True)

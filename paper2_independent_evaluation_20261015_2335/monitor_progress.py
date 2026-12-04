"""Read-only progress observation, includes elapsed I/O/model-load overhead."""
from core import *
s=js(O/'status.json');rows=[json.loads(x) for x in (O/'status_history.jsonl').read_text().splitlines()];rows=[x for x in rows if x['phase']=='inference']
if s['phase']=='inference' and len(rows)>43:
 old=rows[-43];recent=rows[-1];per=(recent['elapsed_seconds']-old['elapsed_seconds'])/(recent['completed']-old['completed']);s['eta_seconds_including_recent_overhead']=(s['total']-s['completed'])*per;s['eta_basis']='last 42 completed chunks wall-clock, including I/O/loading; excludes later analysis/report'
atomic_json(O/'status_wallclock_eta.json',s)
print(json.dumps({k:v for k,v in s.items() if k in ['phase','completed','total','completed_checkpoints','elapsed_seconds','eta_seconds','eta_seconds_including_recent_overhead','exceptions']}))

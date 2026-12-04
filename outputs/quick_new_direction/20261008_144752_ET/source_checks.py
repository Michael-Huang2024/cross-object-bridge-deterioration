from build import *
cfg=json.loads((O/'frozen_config.json').read_text())
with np.load(O/'source/complete_source.npz') as a:z={k:a[k] for k in a.files}
rows=[]
for name in ['latent','noisy']:
 for j,ch in enumerate(cfg['channels']):
  x=z[name][:,:,j];rows.append(dict(layer=name,channel=ch,shape=str(x.shape),dtype=str(x.dtype),finite=bool(np.isfinite(x).all()),negative_values=int((x<0).sum()),minimum=float(x.min()),maximum=float(x.max())))
csv('new_source_quality.csv',rows)
checks=[];x=z['latent'];cp=np.c_[np.full(500,.015),x[:,:-1,3]];dp=np.c_[np.zeros(500),x[:,:-1,4]]
for name,a,b in [('Jcl_uses_previous_Crebar',x[:,:,1],x[:,:,0]*np.maximum(x[:,:,2]-cp,0)*np.exp(-.55*z['static'][:,0,None])),('Crebar_recursion',x[:,:,3],cp+.46*x[:,:,1]-.014*cp),('Damage_recursion',x[:,:,4],dp+.052*np.maximum(x[:,:,3]-.30,0)*(1-dp))]:
 checks.append(dict(check=name,exact=bool(np.array_equal(a,b)),max_abs_difference=float(np.max(abs(a-b)))))
assert all(r['exact'] for r in checks)
assert (np.diff(x[:,:,4],axis=1)>=0).all() and (x[:,:,4]>=0).all() and (x[:,:,4]<=1).all()
checks.append(dict(check='latent_Damage_monotone_in_0_1',exact=True,max_abs_difference=0))
csv('new_source_formula_checks.csv',checks)
write('source/initial_state.json',dict(age_months=0,Crebar=.015,Damage=0,Deff=None,Jcl=None,Csurf=None,reason='Only Crebar/Damage defined before updates; no complete noisy observation',static_parameters_file='complete_source.npz::static',monthly_calibration='not physically calibrated'))
print('SOURCE_CHECKS',len(checks),flush=True)

"""Post-training descriptive diagnostics only; no gate, training, or test access."""
from common import *
from decision import stability,attribution
def main():
 stability();attribution()
 p=pd.read_csv(O/'point_predictions.csv.gz');assert set(p['split'])=={'validation'};v=p[p.evaluation_mask].copy()
 keys=['scenario','training_seed','model','variable','horizon'];sort=keys+['object_id','forecast_origin','target_time']
 examples=v.sort_values(sort).groupby(keys,sort=True).head(1);csv('fixed_point_examples.csv',examples)
 summaries=[]
 for key,g in v.groupby(keys[:-1]):
  for h,b in [('all',g)]+[(str(k),x) for k,x in g.groupby('horizon')]:
   for col in ['observed_value','predicted_value','clean_value']:
    q=b[col];summaries.append(dict(zip(keys[:-1],key))|dict(horizon=h,quantity=col,n=len(q),mean=float(q.mean()),std=float(q.std()),minimum=float(q.min()),q25=float(q.quantile(.25)),median=float(q.median()),q75=float(q.quantile(.75)),maximum=float(q.max())))
 csv('value_summary_simulation_units.csv',summaries)
 m=pd.read_csv(O/'metrics.csv',dtype={'horizon':str});g=pd.read_csv(O/'paired_improvements.csv',dtype={'horizon':str});main=m[m.scope=='all'].copy();gain=g[g.scope=='all'].copy()
 for frame in [main,gain]:frame['noise_level']=frame.scenario.str.extract(r'(normal\d+)')
 summary=main.groupby(['noise_level','model','variable','horizon','actual','weighting']).agg(combinations=('RMSE','size'),RMSE_mean=('RMSE','mean'),RMSE_sd=('RMSE','std'),RMSE_min=('RMSE','min'),RMSE_max=('RMSE','max'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std'),MAE_min=('MAE','min'),MAE_max=('MAE','max')).reset_index();csv('cross_combination_metric_summary.csv',summary)
 sg=gain.groupby(['noise_level','variable','horizon','actual','weighting','contrast']).agg(combinations=('RMSE_gain_pct','size'),gain_mean=('RMSE_gain_pct','mean'),gain_sd=('RMSE_gain_pct','std'),gain_min=('RMSE_gain_pct','min'),gain_max=('RMSE_gain_pct','max'),positive=('RMSE_gain_pct',lambda a:int((a>0).sum())),negative=('RMSE_gain_pct',lambda a:int((a<0).sum()))).reset_index();csv('cross_combination_gain_summary.csv',sg)
 csv('negative_results_all_scopes.csv',g[g.RMSE_gain_pct<0]);csv('negative_results_overall_and_horizons.csv',gain[gain.RMSE_gain_pct<0])
 csv('validation_support.csv',main[['scenario','training_seed','model','variable','horizon','n_pairs','n_unique_labels','n_objects','n_groups']].drop_duplicates())
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 events=pd.DataFrame([json.loads(line) for line in (O/'training_log.jsonl').read_text().splitlines()]);manifest=read('run_manifest.json')
 groups=sorted({(r['scenario'],r['training_seed']) for r in manifest});fig,axes=plt.subplots(6,3,figsize=(17,25),constrained_layout=True)
 for ax,(scenario,seed) in zip(axes.flat,groups):
  for arm,color in [('G0','gray'),('G5-noRef','tab:orange'),('G5','tab:blue')]:
   name=f'{scenario}_t{seed}_{arm}';e=events[events.run==name].drop_duplicates('updates',keep='last').sort_values('updates')
   if not e.empty:ax.plot(e.updates,e.validation_score,label=arm,c=color);ax.plot(e.updates,e.best_score,c=color,linestyle=':',alpha=.6)
  ax.set_title(f'{scenario} / train {seed}');ax.set_xlabel('updates');ax.set_ylabel('noisy standardized pooled score');ax.legend(fontsize=7)
 (O/'figures').mkdir(exist_ok=True);fig.savefig(O/'figures/learning_curves.png',dpi=140);plt.close(fig)
 assert all(sha(path)==h for path,h in read('formal_input_hashes.json').items())
 for name,h in read('frozen_code_hashes.json').items():assert sha(O/name)==h,name
 write('final_diagnostics_complete.json',dict(time=now(),point_rows=len(p),valid_rows=len(v),examples=len(examples),full_main_metrics=len(main),negative_main_comparisons=int((gain.RMSE_gain_pct<0).sum()),source_and_code_hashes_unchanged=True,test_evaluations=0))
if __name__=='__main__':main()

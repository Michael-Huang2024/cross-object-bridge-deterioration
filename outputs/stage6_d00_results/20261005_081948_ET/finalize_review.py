"""Record visual review and recheck all read-only source hashes."""
from analyze import *
for name in ['report_and_figures.py','stage6_results_report.md']:
    p=OUT/name
    content=p.read_text(encoding='utf-8')
    content=content.replace('NPZ预测与独立test noisy真值逐值相同','预测NPZ中保存的truth与独立test noisy评价包真值逐值相同')
    p.write_text(content,encoding='utf-8')
inputs=pd.read_csv(OUT/'input_manifest.csv')
assert all(sha(r.path)==r.sha256 for r in inputs.itertuples()),'Protected source changed'
write(OUT/'visual_review.json',dict(reviewed_at=datetime.datetime.now().astimezone().isoformat(),reviewed_files=[str(OUT/'figs'/f) for f in ['figure1_overall_improvement.png','figure2_horizon_rmse.png','figure3_assigned_age_improvement.png','figure1_overall_improvement_pdf_preview.png','figure2_horizon_rmse_pdf_preview.png','figure3_assigned_age_improvement_pdf_preview.png']],result='passed',checks=['All labels, legends and axes visible','All five seed points and negative values retained','Horizon SD is identified as sample SD, not CI','PNG and rendered vector PDF agree'],protected_inputs_rechecked=len(inputs)))
status=read(OUT/'delivery_status.json')
status['visual_review']='passed'
status['source_files_unchanged']=True
write(OUT/'delivery_status.json',status)
save('output_manifest_sha256.csv',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='output_manifest_sha256.csv'])
print('Final visual review passed; all '+str(len(inputs))+' input SHA-256 values unchanged.')

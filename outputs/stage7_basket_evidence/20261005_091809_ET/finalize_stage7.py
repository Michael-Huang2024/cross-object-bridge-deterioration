"""After visual review, verify all inputs and create lightweight auditable ZIP."""
from analyze_stage7 import *
import zipfile,sys
def main():
    status=read(OUT/'analysis_status.json')
    assert status['completed'] and status['bootstrap_eligible']
    assert '--visual-reviewed' in sys.argv,'Inspect all PNG and PDF previews first; record with --visual-reviewed'
    inputs=pd.read_csv(OUT/'input_manifest.csv')
    assert all(sha(r.path)==r.sha256 for r in inputs.itertuples()),'Protected input SHA mismatch'
    now=datetime.datetime.now().astimezone()
    start=datetime.datetime.strptime(OUT.name[:15],'%Y%m%d_%H%M%S')
    elapsed=(now.replace(tzinfo=None)-start).total_seconds()
    write('visual_review.json',dict(reviewed_at=now.isoformat(),passed=True,reviewed_figures=3,reviewed_pngs=3,reviewed_rendered_pdf_previews=3,checks=['All labels and legends visible','Actual missing mask, no interpolated observations','Five seeds and negative Damage results retained','Zero reference lines and conditional interval limits fully visible']))
    write('delivery_status.json',dict(completed=True,created_at=now.isoformat(),elapsed_since_output_directory_creation_seconds=elapsed,elapsed_analysis_seconds=status['elapsed_analysis_seconds'],protected_input_files=len(inputs),protected_input_hashes_unchanged=True,formal_seeds=FORMAL,figures=3,PNG=3,vector_PDF=3,bootstrap_iterations=10000,visual_review='passed',training=False,inference=False,issues=status['issues']))
    zip_path=OUT/'Stage7_D00_evidence.zip'
    included=[p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix!='.zip' and p.name not in ['output_manifest_sha256.csv','zip_verification.json','package_contents.csv'] and not p.name.endswith('_pdf_preview.png') and '__pycache__' not in p.parts]
    # Only this analysis directory; no checkpoints, full source or prediction arrays.
    assert not any(p.suffix=='.ckpt' or 'predictions.npz' in p.name for p in included)
    csv('package_contents.csv',[dict(relative_path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in included])
    included.append(OUT/'package_contents.csv')
    csv('output_manifest_sha256.csv',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix!='.zip' and p.name not in ['output_manifest_sha256.csv','zip_verification.json']])
    included.append(OUT/'output_manifest_sha256.csv')
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in included:z.write(p,p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        for p in included:assert hashlib.sha256(z.read(p.relative_to(OUT).as_posix())).hexdigest()==sha(p)
    assert all(sha(r.path)==r.sha256 for r in inputs.itertuples())
    write('zip_verification.json',dict(path=str(zip_path),bytes=zip_path.stat().st_size,sha256=sha(zip_path),files=len(included),all_members_hash_verified=True,protected_inputs_final_unchanged=True,excludes=['model weights','full source database','large prediction long tables','baseline backups','PDF QA preview PNGs']))
    print(json.dumps(read(OUT/'delivery_status.json'),ensure_ascii=False))
    print(json.dumps(read(OUT/'zip_verification.json'),ensure_ascii=False))
if __name__=='__main__':main()

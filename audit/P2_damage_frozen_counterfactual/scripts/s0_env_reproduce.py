"""Step 1: environment, sha256 verification, S/A/W reproduction gate. Exits 2 if the gate fails."""
import platform, datetime
from common import *
torch = setup_torch()
import pytorch_forecasting, lightning

env = dict(timestamp=datetime.datetime.now().astimezone().isoformat(), python=sys.version, executable=sys.executable,
           platform=platform.platform(), torch=torch.__version__, torch_cuda=torch.version.cuda,
           cudnn=torch.backends.cudnn.version(), pytorch_forecasting=pytorch_forecasting.__version__,
           lightning=lightning.__version__, numpy=np.__version__, pandas=pd.__version__,
           gpu=torch.cuda.get_device_name(0), training_environment=read(D5 / 'hardware_environment.json'))
print(json.dumps({k: v for k, v in env.items() if k != 'training_environment'}, indent=1))

# sha256: manifest file itself, all 15 best.pt, adapter copy, and last.pt (recorded; no frozen hash exists for last.pt)
man = manifest()
assert sha(D5 / 'fixed_checkpoint_manifest.csv') == (D5 / 'fixed_checkpoint_manifest.sha256').read_text().strip()
shas = []
for r in man.itertuples():
    h = sha(r.path); shas.append(dict(seed=r.seed, method=r.method, file='best.pt', path=r.path, sha256=h, manifest_sha256=r.sha256, match=h == r.sha256))
    lp = Path(r.path).with_name('last.pt'); shas.append(dict(seed=r.seed, method=r.method, file='last.pt', path=str(lp), sha256=sha(lp), manifest_sha256='(not in manifest)', match=None))
shas = pd.DataFrame(shas); shas.to_csv(SUP / 's0_checkpoint_sha256.csv', index=False)
assert shas[shas.file == 'best.pt'].match.all(), 'best.pt sha256 mismatch'
assert sha(Path(__file__).with_name('adapter.py')) == sha(D5 / 'adapter.py')
for s in SEEDS:
    assert (D5 / f'cache/seed_{s}/test.npz').exists(), f'missing cache seed {s}'

rows, ok = [], True
CF.mkdir(exist_ok=True)
sch = schema()
for seed in SEEDS:
    c = test_cache(seed); st = stats(seed)
    for cond, method in [('S', 'self_only'), ('A', 'matched_basket'), ('W', 'wrong_basket')]:
        f = formal(seed, method)
        for k in ['object_id', 'forecast_origin', 'window_id']: assert np.array_equal(f[k], c[k])
        pred, epoch, path = infer(seed, cond, c, st, sch)
        np.savez_compressed(CF / f'seed_{seed}_{cond}.npz', prediction=pred, object_id=c['object_id'], forecast_origin=c['forecast_origin'],
                            window_id=c['window_id'], cell=c['cell'], condition=np.array(cond), checkpoint=np.array(path), checkpoint_epoch=np.array(epoch))
        y = f['truth']
        for j, t in enumerate(TARGETS):
            r_new = pred[:, :, j] - y[:, :, j]; r_old = f['prediction'][:, :, j] - y[:, :, j]
            rm_new = float(np.sqrt(np.mean(r_new ** 2))); rm_old = float(np.sqrt(np.mean(r_old ** 2)))
            mx = float(np.abs(pred[:, :, j] - f['prediction'][:, :, j]).max())
            passed = abs(rm_new - rm_old) < 1e-6 and mx < 1e-4; ok &= passed
            rows.append(dict(seed=seed, condition=cond, method=method, target=t, formal_RMSE_complete=rm_old, rerun_RMSE_complete=rm_new,
                             abs_RMSE_diff=abs(rm_new - rm_old), max_abs_pointwise_diff=mx, passed=passed))
        print(seed, cond, 'max diff', max(r['max_abs_pointwise_diff'] for r in rows[-3:]), flush=True)
rep = pd.DataFrame(rows); rep.to_csv(SUP / 's0_reproduction.csv', index=False)
env['reproduction_passed'] = bool(ok)
(SUP / 's0_environment.json').write_text(json.dumps(env, indent=1, ensure_ascii=False), encoding='utf-8')
print('REPRODUCTION', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 2)

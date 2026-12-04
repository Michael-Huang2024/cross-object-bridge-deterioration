"""Q4 step 1: reproduce A (Matched + matched ref) and D (Matched + wrong ref) pointwise vs previous counterfactual run and formal predictions."""
from common import *
torch = setup_torch()
import pytorch_forecasting, platform
rows, ok = [], True
for seed in SEEDS:
    c = test_cache(seed); st = stats(seed); model, path, ep = load_model(seed)
    assert sha(path) == manifest().query(f'seed=={seed} and method=="matched_basket"').sha256.iloc[0]
    fm = formal(seed, 'matched_basket')
    for cond, key in [('A', 'matched_basket'), ('D', 'wrong_basket')]:
        pred = infer_ref(model, c, c[key].copy(), st); save_pred(seed, cond, pred, c, checkpoint=np.array(path), checkpoint_epoch=np.array(ep))
        prev = load(PREV / f'counterfactual_predictions/seed_{seed}_{cond}.npz')
        assert all(np.array_equal(prev[k], c[k]) for k in ['object_id', 'forecast_origin', 'window_id'])
        refs = [('previous_counterfactual_run', prev['prediction'])] + ([('formal_predictions', fm['prediction'])] if cond == 'A' else [])
        for name, other in refs:
            for j, t in enumerate(TARGETS):
                y = fm['truth'][:, :, j]
                r1 = float(np.sqrt(np.mean((pred[:, :, j] - y) ** 2))); r0 = float(np.sqrt(np.mean((other[:, :, j] - y) ** 2)))
                mx = float(np.abs(pred[:, :, j] - other[:, :, j]).max()); p_ = abs(r1 - r0) < 1e-6 and mx < 1e-4; ok &= p_
                rows.append(dict(seed=seed, condition=cond, compared_with=name, target=t, RMSE_rerun=r1, RMSE_reference=r0, abs_RMSE_diff=abs(r1 - r0), max_abs_pointwise_diff=mx, passed=p_))
    del model; torch.cuda.empty_cache(); print(seed, 'done', flush=True)
pd.DataFrame(rows).to_csv(SUP / 'q0_reproduction.csv', index=False)
env = dict(python=sys.version, executable=sys.executable, torch=torch.__version__, cuda=torch.version.cuda, pytorch_forecasting=pytorch_forecasting.__version__,
           numpy=np.__version__, pandas=pd.__version__, gpu=torch.cuda.get_device_name(0), platform=platform.platform(), reproduction_passed=bool(ok))
(SUP / 'q0_environment.json').write_text(json.dumps(env, indent=1), encoding='utf-8')
print('REPRODUCTION', 'PASSED' if ok else 'FAILED'); sys.exit(0 if ok else 2)

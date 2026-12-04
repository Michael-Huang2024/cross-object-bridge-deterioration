"""Q4 step 3: frozen Matched best.pt inference with X-real and X-slot references."""
from common import *
torch = setup_torch()
assert json.loads((SUP / 'q0_environment.json').read_text())['reproduction_passed']
assert (OUT / '00_preregistered_rules.md').exists()
for seed in SEEDS:
    c = test_cache(seed); st = stats(seed); model, path, ep = load_model(seed)
    x = load(OUT / f'donor_indices/seed_{seed}_X.npz'); assert np.array_equal(x['window_id'], c['window_id'])
    for cond, key in [('Xreal', 'X_real_ref'), ('Xslot', 'X_slot_ref')]:
        save_pred(seed, cond, infer_ref(model, c, x[key].astype(np.float32), st), c, checkpoint=np.array(path), checkpoint_epoch=np.array(ep))
    del model; torch.cuda.empty_cache(); print(seed, flush=True)

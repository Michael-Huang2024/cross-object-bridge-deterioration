"""Step 3: run counterfactual conditions B, C, D (Matched best.pt) and E, F (last.pt). Inference only."""
from common import *
torch = setup_torch()
assert json.loads((SUP / 's0_environment.json').read_text(encoding='utf-8'))['reproduction_passed'], 'S/A/W reproduction gate not passed'
assert (OUT / '00b_preregistered_interpretation_rules.md').exists(), 'rules must be written first'
sch = schema(); rows = []
for seed in SEEDS:
    c = test_cache(seed); st = stats(seed)
    for cond in ['B', 'C', 'D', 'E', 'F']:
        pred, epoch, path = infer(seed, cond, c, st, sch)
        np.savez_compressed(CF / f'seed_{seed}_{cond}.npz', prediction=pred, object_id=c['object_id'], forecast_origin=c['forecast_origin'],
                            window_id=c['window_id'], cell=c['cell'], condition=np.array(cond), checkpoint=np.array(path), checkpoint_epoch=np.array(epoch))
        rows.append(dict(seed=seed, condition=cond, model=CONDITIONS[cond][0], checkpoint=path, checkpoint_epoch=epoch,
                         reference=CONDITIONS[cond][2], damage_slots_forced_no_donor=CONDITIONS[cond][3], checkpoint_sha256=sha(path)))
        print(seed, cond, epoch, flush=True)
pd.DataFrame(rows).to_csv(SUP / 's2_counterfactual_runs.csv', index=False)

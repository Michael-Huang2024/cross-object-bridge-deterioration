"""Step 4: decomposition (RMSE + SSE), Damage stage strata, key objects, training dynamics. Reads only saved predictions."""
from common import *
CONDS = ['S', 'A', 'B', 'C', 'D', 'W', 'E', 'F']
B_OOD = {}  # seed -> all-5 no-donor fraction in actual training rows
dist = pd.read_csv(SUP / 's1_training_distribution.csv')
for r in dist[(dist.partition == 'train') & (dist.scope == 'cache_rows')].itertuples(): B_OOD[r.seed] = r.all5_no_donor_frac

def stat(p, y, sel):
    r = (p - y)[sel]
    n = int(r.size)
    return dict(n=n, SSE=float(np.sum(r * r)), RMSE=float(np.sqrt(np.mean(r * r))) if n else np.nan, bias=float(np.mean(r)) if n else np.nan)

def judge(model, donor):
    if not (np.isfinite(model) and np.isfinite(donor)): return ''
    if abs(model) >= 2 * abs(donor): return '主要随模型差异改变'
    if abs(donor) >= 2 * abs(model): return '主要随测试时donor输入改变'
    return '两者共同作用'

def decompose(st, base):
    R = {c: st[c]['RMSE'] for c in CONDS}; S_ = {c: st[c]['SSE'] for c in CONDS}
    d = dict(base)
    for c in CONDS:
        d[f'n'] = st[c]['n']; d[f'RMSE_{c}'] = R[c]; d[f'SSE_{c}'] = S_[c]; d[f'bias_{c}'] = st[c]['bias']
    d.update(total_RMSE=R['A'] - R['S'], model_diff_RMSE=R['B'] - R['S'], donor_direct_RMSE=R['A'] - R['B'],
             damage_channel_RMSE=R['A'] - R['C'], relevance_fixed_model_RMSE=R['D'] - R['A'],
             last_vs_best_matched_RMSE=R['E'] - R['A'], last_vs_best_self_RMSE=R['F'] - R['S'],
             total_SSE=S_['A'] - S_['S'], model_diff_SSE=S_['B'] - S_['S'], donor_direct_SSE=S_['A'] - S_['B'],
             damage_channel_SSE=S_['A'] - S_['C'], relevance_fixed_model_SSE=S_['D'] - S_['A'])
    t = d['total_SSE']
    d['model_diff_share_of_total_SSE'] = d['model_diff_SSE'] / t if t else np.nan
    d['donor_direct_share_of_total_SSE'] = d['donor_direct_SSE'] / t if t else np.nan
    d['judgement_RMSE_rule'] = judge(d['model_diff_RMSE'], d['donor_direct_RMSE'])
    return d

dec, stg, keys = [], [], []
KEY = {613: [387], 1217: [275, 298], 1459: [35, 36]}
for seed in SEEDS:
    c = test_cache(seed); f = formal(seed, 'self_only'); y = f['truth']
    for k in ['object_id', 'forecast_origin', 'window_id']: assert np.array_equal(f[k], c[k])
    P = {}
    for cond in CONDS:
        z = load(CF / f'seed_{seed}_{cond}.npz'); assert np.array_equal(z['window_id'], c['window_id']); P[cond] = z['prediction']
    m = masks(seed); src = source(seed)
    obj, org = c['object_id'], c['forecast_origin']; t = org[:, None] + np.array([1, 2, 3])[None, :]
    vis = m['final_observed'][obj[:, None, None], t[:, :, None], np.array([2, 3, 4])[None, None, :]]  # (N,3h,3t)
    latD = src['latent'][obj[:, None], t, 4]  # (N,3h)
    cov = load(SUP / f's1_coverage_matched_subset_seed_{seed}.npz'); assert np.array_equal(cov['window_id'], c['window_id'])
    covm = np.repeat(cov['coverage_matched'][:, None], 3, axis=1)
    ones = np.ones((len(obj), 3), bool)
    for j, tg in enumerate(TARGETS):
        scopes = {'Complete': ones, 'Visible': vis[:, :, j], 'Complete_coverage_matched': covm, 'Visible_coverage_matched': vis[:, :, j] & covm}
        for sc, sel in scopes.items():
            st_ = {cd: stat(P[cd][:, :, j], y[:, :, j], sel) for cd in CONDS}
            dec.append(decompose(st_, dict(seed=seed, target=tg, scope=sc, B_train_all5_no_donor_frac=B_OOD[seed],
                                            B_possibly_out_of_training_distribution=B_OOD[seed] < 0.01)))
    # Damage stages
    j = 2
    stage = np.where(latD <= 0, 'S0_not_activated', np.where(latD < 0.99, 'S1_0<D<0.99', 'S2_D>=0.99'))
    for sc, base in [('Complete', ones), ('Visible', vis[:, :, j])]:
        for sg in ['S0_not_activated', 'S1_0<D<0.99', 'S2_D>=0.99']:
            sel = base & (stage == sg)
            if not sel.any(): continue
            st_ = {cd: stat(P[cd][:, :, j], y[:, :, j], sel) for cd in CONDS}
            stg.append(decompose(st_, dict(seed=seed, target='Damage', scope=sc, stage=sg, B_possibly_out_of_training_distribution=B_OOD[seed] < 0.01)))
    # key objects
    groups = [(f'object_{o}', np.repeat((obj == o)[:, None], 3, 1)) for o in KEY.get(seed, [])]
    if seed == 1031: groups.append(('S2_near_saturated_all_objects', stage == 'S2_D>=0.99'))
    for name, gsel in groups:
        for sc, base in [('Complete', ones), ('Visible', vis[:, :, j])]:
            sel = gsel & base
            if not sel.any(): continue
            st_ = {cd: stat(P[cd][:, :, j], y[:, :, j], sel) for cd in CONDS}
            row = decompose(st_, dict(seed=seed, group=name, target='Damage', scope=sc))
            row['stage_mix_S1_frac'] = float((stage[sel] == 'S1_0<D<0.99').mean()); row['stage_mix_S2_frac'] = float((stage[sel] == 'S2_D>=0.99').mean())
            row['cell'] = int(np.unique(c['cell'][gsel.any(1)])[0]) if name.startswith('object') else -1
            keys.append(row)

dec = pd.DataFrame(dec); dec.to_csv(OUT / '02_decomposition_by_seed.csv', index=False)
stg = pd.DataFrame(stg); stg.to_csv(OUT / '03_damage_stage_decomposition.csv', index=False)
keys = pd.DataFrame(keys); keys.to_csv(OUT / '04_key_objects.csv', index=False)

# training dynamics
man = manifest(); vc = pd.read_csv(D5 / 'validation_components.csv', encoding='utf-8-sig')
vd = vc[vc.target == 'Damage'].groupby(['seed', 'method', 'epoch'])[['validation_SSE_standardized', 'validation_count']].sum().reset_index()
vd['damage_val_RMSE_std'] = np.sqrt(vd.validation_SSE_standardized / vd.validation_count)
dyn = []
for seed in SEEDS:
    row = dict(seed=seed)
    for method, tag in [('self_only', 'self'), ('matched_basket', 'matched')]:
        r = man[(man.seed == seed) & (man.method == method)].iloc[0]; v = vd[(vd.seed == seed) & (vd.method == method)].set_index('epoch').damage_val_RMSE_std
        row.update({f'{tag}_best_epoch': int(r.best_epoch), f'{tag}_stopped_epoch': int(r.stopped_epoch),
                    f'{tag}_damage_val_at_best': float(v[r.best_epoch]), f'{tag}_damage_val_min': float(v.min()), f'{tag}_damage_val_argmin_epoch': int(v.idxmin()),
                    f'{tag}_damage_val_at_last': float(v[r.stopped_epoch]),
                    f'{tag}_damage_val_best_minus_min': float(v[r.best_epoch] - v.min())})
    row['matched_minus_self_best_epoch'] = row['matched_best_epoch'] - row['self_best_epoch']
    d = dec[(dec.seed == seed) & (dec.target == 'Damage') & (dec.scope == 'Complete')].iloc[0]
    for k in ['RMSE_S', 'RMSE_A', 'RMSE_B', 'RMSE_C', 'RMSE_E', 'RMSE_F', 'total_RMSE', 'model_diff_RMSE', 'donor_direct_RMSE', 'damage_channel_RMSE', 'last_vs_best_matched_RMSE', 'last_vs_best_self_RMSE', 'judgement_RMSE_rule']:
        row[f'Damage_Complete_{k}'] = d[k]
    neg = d['total_RMSE'] > 0
    row['damage_negative_transfer'] = bool(neg)
    row['E_rule_supports_checkpoint_effect'] = (bool((d['RMSE_A'] - d['RMSE_E']) >= 0.5 * d['total_RMSE']) if neg else '')
    row['E_fraction_of_negative_transfer_removed'] = float((d['RMSE_A'] - d['RMSE_E']) / d['total_RMSE']) if neg else np.nan
    dyn.append(row)
dyn = pd.DataFrame(dyn); dyn.to_csv(OUT / '05_training_dynamics_vs_decomposition.csv', index=False)

pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda x: f'{x:.5f}')
cols = ['seed', 'target', 'scope', 'RMSE_S', 'RMSE_A', 'RMSE_B', 'RMSE_C', 'RMSE_D', 'RMSE_E', 'RMSE_F', 'total_RMSE', 'model_diff_RMSE', 'donor_direct_RMSE', 'damage_channel_RMSE', 'relevance_fixed_model_RMSE', 'model_diff_share_of_total_SSE', 'judgement_RMSE_rule']
print(dec[cols].to_string())
print(stg[['seed', 'scope', 'stage', 'n', 'RMSE_S', 'RMSE_A', 'RMSE_B', 'RMSE_C', 'RMSE_D', 'RMSE_E', 'RMSE_F', 'bias_S', 'bias_A', 'bias_B', 'bias_C', 'bias_D', 'bias_E', 'total_SSE', 'model_diff_SSE', 'donor_direct_SSE', 'damage_channel_SSE']].to_string())
print(keys[['seed', 'group', 'scope', 'n', 'stage_mix_S2_frac', 'RMSE_S', 'RMSE_A', 'RMSE_B', 'RMSE_C', 'RMSE_D', 'RMSE_E', 'RMSE_F', 'bias_S', 'bias_A', 'bias_B', 'bias_C', 'bias_D', 'bias_E', 'bias_F']].to_string())
print(dyn.T.to_string())

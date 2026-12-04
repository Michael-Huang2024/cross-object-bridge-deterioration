"""Q4 step 5: paired dSSE, cell-cluster bootstrap, preregistered evidence classes, similarity (Y1/Y3), Y2, stratification, Z tables."""
from common import *
from sim import Sim, basket
from scipy.stats import spearmanr, rankdata
CH = ['Deff', 'Jcl', 'Csurf', 'Crebar', 'Damage']
RNG_BOOT = 20261028; NBOOT = 2000

def load_all(seed):
    c = test_cache(seed); f = formal(seed, 'self_only'); y = f['truth']
    P = {'S': f['prediction'], 'B': load(PREV / f'counterfactual_predictions/seed_{seed}_B.npz')['prediction']}
    for k in ['A', 'D', 'Xreal', 'Xslot', 'Y2hist_high', 'Y2hist_low', 'Y2cfg_high', 'Y2cfg_low']:
        z = load(CF / f'seed_{seed}_{k}.npz'); assert np.array_equal(z['window_id'], c['window_id']); P[k] = z['prediction']
    m = masks(seed); obj, org = c['object_id'], c['forecast_origin']; t = org[:, None] + np.array([1, 2, 3])[None]
    vis = m['final_observed'][obj[:, None, None], t[:, :, None], np.array([2, 3, 4])[None, None, :]]
    x = load(OUT / f'donor_indices/seed_{seed}_X.npz')
    yh = load(OUT / f'donor_indices/seed_{seed}_Y2_hist.npz'); yc = load(OUT / f'donor_indices/seed_{seed}_Y2_cfg.npz')
    sets = {'ALL': np.ones(len(obj), bool), 'XM': x['query_status'] != 'unmatched', 'XE': x['query_status'] == 'exact',
            'XM_informative': (x['query_status'] != 'unmatched') & x['informative'], 'XS': ~x['x_slot_incomplete'],
            'Y2hist': yh['valid'], 'Y2cfg': yc['valid']}
    sets['Z_common'] = sets['Y2hist'] & sets['XS']
    latD = source(seed)['latent'][obj[:, None], t, 4]
    return c, y, P, vis, sets, m, x, t, latD

def boot(cell_d, cell_n, rng):
    """cell_d/cell_n: list over seeds of arrays per cell (dSSE sum, positions). Returns (point, lo, hi) of mean-over-seeds dMSE."""
    point = np.mean([d.sum() / n.sum() for d, n in zip(cell_d, cell_n)])
    reps = np.empty(NBOOT)
    for b in range(NBOOT):
        vals = []
        for d, n in zip(cell_d, cell_n):
            k = rng.integers(0, len(d), len(d)); vals.append(d[k].sum() / n[k].sum())
        reps[b] = np.mean(vals)
    lo, hi = np.percentile(reps, [2.5, 97.5]); return float(point), float(lo), float(hi)

def evidence(pos, lo, point, retention=None):
    if pos <= 2 or point <= 0 or retention == 'Disappeared/reversed': return 'No consistent advantage'
    if pos >= 4 and lo > 0: return 'Strong directional support'
    return 'Mixed evidence'

def retention(R, ref, pos, point):
    if not np.isfinite(ref) or ref <= 0: return 'no original advantage on this subset'
    if R >= 0.67 and pos >= 4: return 'Retained'
    if point > 0 and R >= 0.25: return 'Attenuated'
    return 'Disappeared/reversed'

if __name__ == '__main__':
    data = {s: load_all(s) for s in SEEDS}
    per_seed, pooled_rows = [], []
    rng = np.random.default_rng(RNG_BOOT)
    # comparisons: (name, counterfactual, baseline, query set); dSSE = SSE(cf) - SSE(base)
    COMPS = [('D_vs_A', 'D', 'A', s) for s in ['ALL', 'XM', 'XE', 'XM_informative', 'XS', 'Y2hist', 'Y2cfg', 'Z_common']] + \
            [('Xreal_vs_A', 'Xreal', 'A', s) for s in ['XM', 'XE', 'XM_informative', 'Z_common']] + \
            [('Xslot_vs_A', 'Xslot', 'A', s) for s in ['XS', 'Z_common']] + \
            [('Y2hist_low_vs_high', 'Y2hist_low', 'Y2hist_high', 'Y2hist'), ('Y2hist_high_vs_A', 'Y2hist_high', 'A', 'Y2hist'), ('Y2hist_low_vs_A', 'Y2hist_low', 'A', 'Y2hist'),
             ('Y2cfg_low_vs_high', 'Y2cfg_low', 'Y2cfg_high', 'Y2cfg'), ('Y2cfg_high_vs_A', 'Y2cfg_high', 'A', 'Y2cfg'), ('Y2cfg_low_vs_A', 'Y2cfg_low', 'A', 'Y2cfg')]
    COND_ALL = ['S', 'B', 'A', 'D', 'Xreal', 'Xslot', 'Y2hist_high', 'Y2hist_low', 'Y2cfg_high', 'Y2cfg_low']
    for comp, cf, base, setname in COMPS:
        for j, tg in enumerate(TARGETS):
            for scope in ['Complete', 'Visible']:
                cd, cn, rows_s = [], [], []
                for seed in SEEDS:
                    c, y, P, vis, sets, *_ = data[seed]
                    pos = np.repeat(sets[setname][:, None], 3, 1) & (vis[:, :, j] if scope == 'Visible' else True)
                    e = {k: (P[k][:, :, j] - y[:, :, j]) ** 2 for k in COND_ALL}
                    d = np.where(pos, e[cf] - e[base], 0.0); n = int(pos.sum())
                    cells = np.unique(c['cell'])
                    cd.append(np.array([d[c['cell'] == cc].sum() for cc in cells])); cn.append(np.array([pos[c['cell'] == cc].sum() for cc in cells], float))
                    r = dict(comparison=comp, counterfactual=cf, baseline=base, query_set=setname, target=tg, scope=scope, seed=seed,
                             queries=int(sets[setname].sum()), queries_pct=100 * float(sets[setname].mean()), positions=n)
                    for k in COND_ALL: r[f'RMSE_{k}'] = float(np.sqrt(e[k][pos].mean())) if n else np.nan
                    r.update(dSSE=float(d.sum()), dMSE=float(d.sum() / n) if n else np.nan, RMSE_reduction=r[f'RMSE_{cf}'] - r[f'RMSE_{base}'],
                             positive=bool(d.sum() > 0), queries_cf_better=int(((d.sum(1) < 0) & sets[setname]).sum()), queries_base_better=int(((d.sum(1) > 0) & sets[setname]).sum()))
                    rows_s.append(r)
                ok = [i for i in range(5) if cn[i].sum() > 0]
                point, lo, hi = boot([cd[i] for i in ok], [cn[i] for i in ok], rng)
                pos_n = int(sum(r['positive'] for r in rows_s))
                pr = dict(comparison=comp, counterfactual=cf, baseline=base, query_set=setname, target=tg, scope=scope, seed='pooled_mean_of_5',
                          positions=int(sum(r['positions'] for r in rows_s)), dMSE=point, boot_lo=lo, boot_hi=hi, positive_seeds=pos_n,
                          **{f'RMSE_{k}': float(np.mean([r[f'RMSE_{k}'] for r in rows_s])) for k in COND_ALL})
                per_seed.extend(rows_s); pooled_rows.append(pr)
    ps = pd.DataFrame(per_seed); po = pd.DataFrame(pooled_rows)
    # preregistered classes
    for i, r in po.iterrows():
        if r.comparison in ('Xreal_vs_A', 'Xslot_vs_A'):
            ref = po[(po.comparison == 'D_vs_A') & (po.query_set == r.query_set) & (po.target == r.target) & (po.scope == r.scope)].dMSE.iloc[0]
            R = r.dMSE / ref if ref > 0 else np.nan
            po.loc[i, 'reference_D_vs_A_dMSE_same_set'] = ref; po.loc[i, 'R_ratio'] = R
            po.loc[i, 'retention_class'] = retention(R, ref, r.positive_seeds, r.dMSE)
            po.loc[i, 'evidence_class'] = evidence(r.positive_seeds, r.boot_lo, r.dMSE, po.loc[i, 'retention_class'])
        else:
            po.loc[i, 'evidence_class'] = evidence(r.positive_seeds, r.boot_lo, r.dMSE)
    allr = pd.concat([ps, po], ignore_index=True)
    allr[allr.comparison.isin(['Xreal_vs_A']) | ((allr.comparison == 'D_vs_A') & allr.query_set.isin(['ALL', 'XM', 'XE', 'XM_informative']))].to_csv(OUT / '03_X_real_results.csv', index=False)
    allr[allr.comparison.isin(['Xslot_vs_A']) | ((allr.comparison == 'D_vs_A') & (allr.query_set == 'XS'))].to_csv(OUT / '04_X_slot_results.csv', index=False)
    allr.to_csv(SUP / 'q4_all_paired_results.csv', index=False)

    # ---------- Y1 / Y3 similarity and Y2 summaries ----------
    yrows, strat, cellrows, rep = [], [], [], []
    for seed in SEEDS:
        c, y, P, vis, sets, m, x, t, latD = data[seed]; S = Sim(seed); rows = c['raw_query_rows']; obj = c['object_id']; org = c['forecast_origin']; N = len(obj)
        pm = load(D4 / f'seed_{seed}/donor_provenance/test_matched_basket.npz'); pw = load(D4 / f'seed_{seed}/donor_provenance/test_wrong_basket.npz')
        sim = {f'{b}_{k}': np.full(N, np.nan) for b in ['A', 'D', 'X'] for k in ['hist', 'cfg', 'latent']}
        for q in range(N):
            i, o = int(obj[q]), int(org[q])
            for b, ids in [('A', basket(np.where(pm['valid'][rows[q]].any(1), pm['source_object_ids'][rows[q]], -1))),
                           ('D', basket(np.where(pw['valid'][rows[q]].any(1), pw['source_object_ids'][rows[q]], -1))),
                           ('X', basket(x['donor_object_ids'][q]) if sets['XM'][q] else np.array([], int))]:
                if len(ids) == 0: continue
                h = S.hist(i, ids, o)
                if np.isfinite(h).any(): sim[f'{b}_hist'][q] = np.nanmean(h)
                sim[f'{b}_cfg'][q] = S.cfg(i, ids).mean(); sim[f'{b}_latent'][q] = S.latent(i, ids, o).mean()
        np.savez_compressed(SUP / f'q4_basket_similarity_seed_{seed}.npz', window_id=c['window_id'], **sim)
        cnt_d = np.abs(pw['count'][rows].astype(int) - pm['count'][rows].astype(int)).sum(1)
        st_d = np.nansum(np.abs(pw['median_staleness_months'][rows] - pm['median_staleness_months'][rows]), 1)
        cnt_x = np.zeros(N); st_x = np.nansum(np.abs(x['x_median_staleness'] - x['a_median_staleness']), 1)
        for j, tg in enumerate(TARGETS):
            e = {k: ((P[k][:, :, j] - y[:, :, j]) ** 2).sum(1) for k in ['S', 'B', 'A', 'D', 'Xreal']}
            base_sse = e['S']
            analyses = [('Y1_D_vs_A', 'hist', sim['A_hist'] - sim['D_hist'], e['D'] - e['A'], sets['ALL'], [base_sse, cnt_d, st_d]),
                        ('Y1_D_vs_A', 'cfg', sim['A_cfg'] - sim['D_cfg'], e['D'] - e['A'], sets['ALL'], [base_sse, cnt_d, st_d]),
                        ('Y1_Xreal_vs_A', 'hist', sim['A_hist'] - sim['X_hist'], e['Xreal'] - e['A'], sets['XM_informative'], [base_sse, cnt_x, st_x]),
                        ('Y1_Xreal_vs_A', 'cfg', sim['A_cfg'] - sim['X_cfg'], e['Xreal'] - e['A'], sets['XM_informative'], [base_sse, cnt_x, st_x]),
                        ('Y1_A_donor_benefit_B_minus_A', 'hist', sim['A_hist'], e['B'] - e['A'], pm['count'][rows].sum(1) > 0, [base_sse, pm['count'][rows].sum(1).astype(float), np.nan_to_num(np.nanmean(pm['median_staleness_months'][rows], 1))]),
                        ('Y1_A_donor_benefit_B_minus_A', 'cfg', sim['A_cfg'], e['B'] - e['A'], pm['count'][rows].sum(1) > 0, [base_sse, pm['count'][rows].sum(1).astype(float), np.nan_to_num(np.nanmean(pm['median_staleness_months'][rows], 1))]),
                        ('Y3_POSTHOC_D_vs_A', 'latent', sim['A_latent'] - sim['D_latent'], e['D'] - e['A'], sets['ALL'], [base_sse, cnt_d, st_d]),
                        ('Y3_POSTHOC_Xreal_vs_A', 'latent', sim['A_latent'] - sim['X_latent'], e['Xreal'] - e['A'], sets['XM_informative'], [base_sse, cnt_x, st_x]),
                        ('Y3_POSTHOC_A_donor_benefit_B_minus_A', 'latent', sim['A_latent'], e['B'] - e['A'], pm['count'][rows].sum(1) > 0, [base_sse, pm['count'][rows].sum(1).astype(float), np.nan_to_num(np.nanmean(pm['median_staleness_months'][rows], 1))])]
            for name, kind, xs, ys, sel, ctrl in analyses:
                ok = sel & np.isfinite(xs) & np.isfinite(ys)
                rho = spearmanr(xs[ok], ys[ok]).statistic if ok.sum() > 10 else np.nan
                Z = np.column_stack([np.ones(ok.sum())] + [rankdata(cc[ok]) for cc in ctrl])
                rx = rankdata(xs[ok]); ry = rankdata(ys[ok])
                res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
                prho = float(np.corrcoef(res(rx), res(ry))[0, 1]) if ok.sum() > 10 else np.nan
                q5 = pd.qcut(rankdata(xs[ok]), 5, labels=False)
                yrows.append(dict(analysis=name, similarity=kind, seed=seed, target=tg, scope='Complete', queries_in_set=int(sel.sum()),
                                  similarity_available_pct=100 * float((sel & np.isfinite(xs)).sum() / max(sel.sum(), 1)), n=int(ok.sum()), spearman=float(rho),
                                  partial_spearman_ctrl_selfSSE_countdiff_staldiff=prho,
                                  **{f'mean_dSSE_simQ{k+1}': float(ys[ok][q5 == k].mean()) for k in range(5)},
                                  note='positive rho: larger similarity advantage of A <-> larger SSE(cf)-SSE(A)' if 'benefit' not in name else 'positive rho: more similar A donors <-> larger benefit SSE(B)-SSE(A)'))
            # stratification by target self-observation
            ch = TCH[tg]; meas = m['variable_measured'][obj, ch]
            win = (S.cn[obj, org + 1, ch] - S.cn[obj, org - 59, ch]) > 0
            band = np.select([t <= 240, t <= 480], ['1-240', '241-480'], '481-720')
            for scope in ['Complete', 'Visible']:
                vm = vis[:, :, j] if scope == 'Visible' else np.ones_like(vis[:, :, j])
                full = {k: (P[k][:, :, j] - y[:, :, j]) ** 2 for k in ['S', 'A', 'D', 'Xreal', 'Xslot']}
                for sname, lab in [('target_variable_measured', meas), ('target_observed_in_60m_window', win)]:
                    for val in [True, False]:
                        for setname, cf in [('ALL', 'D'), ('XM', 'D'), ('XM', 'Xreal'), ('XS', 'Xslot')]:
                            pos = (lab == val)[:, None] & sets[setname][:, None] & vm
                            if not pos.any(): continue
                            strat.append(dict(seed=seed, target=tg, scope=scope, stratifier=sname, stratum=bool(val), query_set=setname, counterfactual=cf, positions=int(pos.sum()),
                                              RMSE_S=float(np.sqrt(full['S'][pos].mean())), RMSE_A=float(np.sqrt(full['A'][pos].mean())), RMSE_cf=float(np.sqrt(full[cf][pos].mean())),
                                              dSSE_cf_minus_A=float((full[cf] - full['A'])[pos].sum()), dMSE_cf_minus_A=float((full[cf] - full['A'])[pos].mean())))
                for b in ['1-240', '241-480', '481-720']:
                    for setname, cf in [('ALL', 'D'), ('XM', 'Xreal')]:
                        pos = (band == b) & sets[setname][:, None] & vm
                        if pos.any(): strat.append(dict(seed=seed, target=tg, scope=scope, stratifier='target_age_band', stratum=b, query_set=setname, counterfactual=cf, positions=int(pos.sum()),
                                                        RMSE_S=float(np.sqrt(full['S'][pos].mean())), RMSE_A=float(np.sqrt(full['A'][pos].mean())), RMSE_cf=float(np.sqrt(full[cf][pos].mean())),
                                                        dSSE_cf_minus_A=float((full[cf] - full['A'])[pos].sum()), dMSE_cf_minus_A=float((full[cf] - full['A'])[pos].mean())))
                for cc in np.unique(c['cell']):
                    for setname, cf in [('ALL', 'D'), ('XM', 'Xreal')]:
                        pos = (c['cell'] == cc)[:, None] & sets[setname][:, None] & vm
                        if pos.any(): cellrows.append(dict(seed=seed, target=tg, scope=scope, cell=int(cc), query_set=setname, counterfactual=cf, positions=int(pos.sum()),
                                                            RMSE_A=float(np.sqrt(full['A'][pos].mean())), RMSE_cf=float(np.sqrt(full[cf][pos].mean())), dSSE_cf_minus_A=float((full[cf] - full['A'])[pos].sum())))
        # representativeness of X-real matched subset
        for setname in ['ALL', 'XM', 'XE']:
            for lab, sel in [(setname, sets[setname]), (setname + '_complement', ~sets[setname])] if setname != 'ALL' else [('ALL', sets['ALL'])]:
                if not sel.any(): continue
                r = dict(seed=seed, subset=lab, queries=int(sel.sum()), queries_pct=100 * float(sel.mean()), origin_mean=float(org[sel].mean()),
                         origin_band_1_240_pct=100 * float((org[sel] < 240).mean()), origin_band_481_720_pct=100 * float((org[sel] >= 480).mean()),
                         damage_S2_pct=100 * float((latD[sel] >= 0.99).mean()), cells=int(len(np.unique(c['cell'][sel]))), A_total_donors_mean=float(pm['count'][rows][sel].sum(1).mean()))
                for j, tg in enumerate(TARGETS):
                    e = {k: (P[k][:, :, j] - y[:, :, j]) ** 2 for k in ['S', 'A', 'D']}
                    r[f'{tg}_RMSE_S'] = float(np.sqrt(e['S'][sel].mean())); r[f'{tg}_RMSE_A'] = float(np.sqrt(e['A'][sel].mean())); r[f'{tg}_dMSE_D_minus_A'] = float((e['D'] - e['A'])[sel].mean())
                rep.append(r)
        print(seed, 'similarity/strata done', flush=True)
    yr = pd.DataFrame(yrows)
    y2 = allr[allr.comparison.str.startswith('Y2')].copy(); y2.insert(0, 'analysis', 'Y2_' + y2.comparison)
    pd.concat([yr, y2], ignore_index=True).to_csv(OUT / '05_continuous_similarity_results.csv', index=False)
    pd.DataFrame(strat).to_csv(SUP / 'q4_stratification.csv', index=False)
    pd.DataFrame(cellrows).to_csv(SUP / 'q4_cell_level_descriptive.csv', index=False)
    rp = pd.DataFrame(rep); rp.to_csv(SUP / 'q4_xreal_subset_representativeness.csv', index=False)
    # 02 matching quality = query + channel + representativeness
    q1 = pd.read_csv(SUP / 'q1_matching_query_level.csv'); q1c = pd.read_csv(SUP / 'q1_matching_channel_level.csv'); q1c.insert(1, 'level', 'channel')
    rp.insert(1, 'level', 'representativeness'); ts = pd.read_csv(SUP / 'q1_training_support.csv'); ts.insert(1, 'level', 'training_support')
    pd.concat([q1, q1c, rp, ts], ignore_index=True).to_csv(OUT / '02_donor_matching_quality.csv', index=False)
    pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40); pd.set_option('display.float_format', lambda v: f'{v:.5g}')
    print(po[['comparison', 'query_set', 'target', 'scope', 'dMSE', 'boot_lo', 'boot_hi', 'positive_seeds', 'R_ratio', 'retention_class', 'evidence_class']].to_string())

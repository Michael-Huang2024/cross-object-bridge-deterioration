"""Q4 step 4: Y2 high- vs low-similarity donor sets under identical coverage (X-real matched queries only), sufficiency gate, inference.
Similarity = S_hist (primary) and S_cfg (auxiliary); fixed before any Y2 inference. Never uses truth or test error."""
from common import *
from sim import Sim
from q1_build_x import visible
SUFF_Q, SUFF_CELLS = 500, 3

def build(seed, kind, S, v, latest, c, x, scale):
    rows = c['raw_query_rows']; obj = c['object_id']; org = c['forecast_origin']; N = len(obj)
    testobj = np.flatnonzero(v['partition'] == 'test'); cellv = v['cell']
    ok_q = np.isin(x['query_status'], ['exact', 'tolerance']) & x['informative']
    H = x['X_real_ref'].copy(); L = x['X_real_ref'].copy(); valid = np.zeros(N, bool)
    simH = np.full(N, np.nan); simL = np.full(N, np.nan)
    idH = np.full((N, 5, 9), -1, np.int16); idL = np.full((N, 5, 9), -1, np.int16); tH = np.full((N, 5, 9), -1, np.int16)
    for q in np.flatnonzero(ok_q):
        rng = np.random.default_rng(seed * 100000 + int(rows[q]) + (7 if kind == 'hist' else 11))
        i = int(obj[q]); o = int(org[q]); cand = testobj[cellv[testobj] != cellv[i]]
        sc_all = S.hist(i, cand, o) if kind == 'hist' else S.cfg(i, cand).astype(float)
        sc_all = sc_all + rng.uniform(0, 1e-9, len(cand))  # random tie-break only
        good = True; hs, ls = [], []; hr = H[q].copy(); lr = L[q].copy()
        for j in range(5):
            ids0 = x['donor_object_ids'][q, j]; tt = x['donor_step_indices'][q, j]; k = int((ids0 >= 0).sum())
            if k == 0: continue
            lat_j = latest[cand, o, j]
            usedH, usedL, hv, lv = set(), set(), [], []
            for slot in range(k):
                t = int(tt[slot]); alt = np.flatnonzero((lat_j == t) & np.isfinite(sc_all))
                aH = [a for a in alt if a not in usedH]; aL = [a for a in alt if a not in usedL]
                if not aH or not aL: good = False; break
                bh = max(aH, key=lambda a: sc_all[a]); bl = min(aL, key=lambda a: sc_all[a]); usedH.add(bh); usedL.add(bl)
                for b, lst, idarr in [(bh, hv, idH), (bl, lv, idL)]:
                    d = int(cand[b]); assert v['observed_mask'][d, t, j] and cellv[d] != cellv[i] and o - t <= 59
                    lst.append((v['values'][d, t, j] - scale[j, 0]) / scale[j, 1])
                idH[q, j, slot] = cand[bh]; idL[q, j, slot] = cand[bl]; tH[q, j, slot] = t
                hs.append(sc_all[bh]); ls.append(sc_all[bl])
            if not good: break
            hr[j] = np.float32(np.median(hv)); lr[j] = np.float32(np.median(lv))
        if good and np.mean(hs) > np.mean(ls):
            valid[q] = True; H[q] = hr; L[q] = lr; simH[q] = np.mean(hs); simL[q] = np.mean(ls)
    H[~valid] = x['X_real_ref'][~valid]; L[~valid] = x['X_real_ref'][~valid]
    assert np.array_equal(H[:, 5:20], x['X_real_ref'][:, 5:20]) and np.array_equal(L[:, 5:20], x['X_real_ref'][:, 5:20])
    return H, L, valid, simH, simL, idH, idL, tH

if __name__ == '__main__':
    torch = setup_torch(); rows_out = []
    built = {}
    for seed in SEEDS:
        S = Sim(seed); v, latest = visible(seed); c = test_cache(seed); x = load(OUT / f'donor_indices/seed_{seed}_X.npz')
        scale = np.array(stats(seed)['input'])
        for kind in ['hist', 'cfg']:
            H, L, valid, sh, sl, idH, idL, tH = build(seed, kind, S, v, latest, c, x, scale)
            cells = int(len(np.unique(c['cell'][valid])))
            elig = np.isin(x['query_status'], ['exact', 'tolerance']) & x['informative']
            suff = bool(valid.sum() >= SUFF_Q and cells >= 3)
            rows_out.append(dict(seed=seed, similarity=kind, xreal_matched_informative_queries=int(elig.sum()), valid_Y2_queries=int(valid.sum()),
                                 valid_pct_of_all_queries=100 * float(valid.mean()), valid_pct_of_eligible=100 * float(valid.sum() / elig.sum()),
                                 cells_covered=cells, sufficient=suff, mean_sim_high=float(np.nanmean(sh)), mean_sim_low=float(np.nanmean(sl))))
            np.savez_compressed(OUT / f'donor_indices/seed_{seed}_Y2_{kind}.npz', window_id=c['window_id'], valid=valid, high_ref=H, low_ref=L, sim_high=sh, sim_low=sl,
                                donor_ids_high=idH, donor_ids_low=idL, donor_step_indices=tH, rng_rule=np.array(f'default_rng(seed*100000+raw_query_row+{7 if kind=="hist" else 11}) uniform(0,1e-9) tie-break'))
            built[(seed, kind)] = (H, L, suff)
            print(rows_out[-1], flush=True)
    g = pd.DataFrame(rows_out); g.to_csv(SUP / 'q3_y2_sufficiency.csv', index=False)
    for kind in ['hist', 'cfg']:
        insufficient = int((~g[g.similarity == kind].sufficient).sum())
        if insufficient >= 3: print(f'Y2-{kind}: {insufficient} seeds insufficient -> Y2-{kind} stopped (no inference)'); continue
        for seed in SEEDS:
            H, L, suff = built[(seed, kind)]
            if not suff: print(seed, kind, 'insufficient, skipped'); continue
            c = test_cache(seed); st = stats(seed); model, path, ep = load_model(seed)
            save_pred(seed, f'Y2{kind}_high', infer_ref(model, c, H, st), c, checkpoint=np.array(path))
            save_pred(seed, f'Y2{kind}_low', infer_ref(model, c, L, st), c, checkpoint=np.array(path))
            del model; torch.cuda.empty_cache()
    print('done')

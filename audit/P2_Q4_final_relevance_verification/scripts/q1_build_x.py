"""Q4 step 2: build X-real (coverage-matched real different-cell donors) and X-slot (A coverage + different-cell medians) references.
Selection uses only donor counts / staleness from A and visible pre-origin observations; never similarity, truth or test error."""
import warnings
from common import *
CH = ['Deff', 'Jcl', 'Csurf', 'Crebar', 'Damage']
TOL = 3  # months, |median staleness difference| for tolerance match

def visible(seed):
    v = load(D4 / f'seed_{seed}/visible/common_visible.npz')
    latest = np.maximum.accumulate(np.where(v['observed_mask'], np.arange(720)[None, :, None], -1), axis=1).astype(np.int16)
    return v, latest

def pick(pool, target, allowed, rng):
    """pool: list of (stale, id); pick the available element with stale nearest to target among allowed(stale); random tie-break."""
    idx = [i for i, (s, _) in enumerate(pool) if allowed(s)]
    if not idx: return None
    d = np.array([abs(pool[i][0] - target) for i in idx]); best = [idx[i] for i in np.flatnonzero(d == d.min())]
    return pool.pop(best[int(rng.integers(len(best)))])

def exact_select(s, pool0, rng):
    k = len(s); s = sorted(s)
    if k % 2 == 1:
        mid = k // 2; m = s[mid]; options = [(m, m)]
    else:
        a, b = s[k // 2 - 1], s[k // 2]; two = a + b
        vals = sorted({x for x, _ in pool0})
        options = sorted([(x, two - x) for x in vals if x <= two - x and (two - x) in vals], key=lambda xy: abs(xy[0] - a) + abs(xy[1] - b))
    for x, y in options:
        pool = list(pool0); chosen = []
        c1 = pick(pool, x, lambda v: v == x, rng)
        if c1 is None: continue
        chosen.append(c1)
        if k % 2 == 0:
            c2 = pick(pool, y, lambda v: v == y, rng)
            if c2 is None: continue
            chosen.append(c2)
        lower = s[:k // 2] if k % 2 == 1 else s[:k // 2 - 1]; upper = s[k // 2 + 1:]
        ok = True
        for t in lower:
            c = pick(pool, t, lambda v: v <= x, rng)
            if c is None: ok = False; break
            chosen.append(c)
        if ok:
            for t in upper:
                c = pick(pool, t, lambda v: v >= y, rng)
                if c is None: ok = False; break
                chosen.append(c)
        if ok: return chosen
    return None

def greedy_select(s, pool0, rng):
    pool = list(pool0); chosen = []
    for t in sorted(s):
        c = pick(pool, t, lambda v: True, rng)
        if c is None: return None
        chosen.append(c)
    return chosen

if __name__ == '__main__':
    qrows, chrows, dist = [], [], []
    for seed in SEEDS:
        v, latest = visible(seed); st = stats(seed); scale = np.array(st['input'])
        c = test_cache(seed); rows = c['raw_query_rows']; obj = c['object_id']; org = c['forecast_origin']
        pm = load(D4 / f'seed_{seed}/donor_provenance/test_matched_basket.npz'); pw = load(D4 / f'seed_{seed}/donor_provenance/test_wrong_basket.npz')
        for p in (pm, pw): assert np.array_equal(p['window_id'][rows], c['window_id'])
        A = c['matched_basket']; Dref = c['wrong_basket']
        testobj = np.flatnonzero(v['partition'] == 'test'); cellv = v['cell']
        N = len(obj); X = A.copy(); XS = A.copy()
        status_ch = np.full((N, 5), 'no_donor_in_A', dtype=object); xstale = np.full((N, 5), np.nan)
        don_id = np.full((N, 5, 9), -1, np.int16); don_t = np.full((N, 5, 9), -1, np.int16)
        xslot_src = np.full((N, 5), '', dtype=object)
        for q in range(N):
            rng = np.random.default_rng(seed * 100000 + int(rows[q]))
            o = int(org[q]); cand = testobj[cellv[testobj] != cellv[obj[q]]]
            for j in range(5):
                val = pm['valid'][rows[q], :, j]; k = int(val.sum())
                assert k == int(pm['count'][rows[q], j])
                if k == 0: continue
                s = (o - pm['source_step_indices'][rows[q], val, j]).astype(int).tolist(); med = float(np.median(s))
                t = latest[cand, o, j].astype(int); ok = (t >= 0) & (o - t <= 59)
                pool0 = [(o - int(tt), int(d)) for tt, d in zip(t[ok], cand[ok])]
                chosen = exact_select(s, pool0, rng) if len(pool0) >= k else None
                status = 'exact' if chosen is not None else None
                if chosen is None and len(pool0) >= k:
                    g = greedy_select(s, pool0, rng)
                    if g is not None and abs(np.median([x for x, _ in g]) - med) <= TOL: chosen, status = g, 'tolerance'
                    else: status = 'unmatched_staleness'
                if chosen is None:
                    status_ch[q, j] = status or 'unmatched_insufficient_candidates'; continue
                ids = np.array([d for _, d in chosen]); tt = o - np.array([x for x, _ in chosen])
                # source audit: different cell, test partition, observed, pre-origin, within 60 months
                assert np.all(cellv[ids] != cellv[obj[q]]) and np.all(v['partition'][ids] == 'test') and np.all(v['observed_mask'][ids, tt, j])
                assert np.all(tt <= o) and np.all(o - tt <= 59) and len(set(ids.tolist())) == k
                vals = (v['values'][ids, tt, j] - scale[j, 0]) / scale[j, 1]; assert np.isfinite(vals).all()
                xm = float(np.median(o - tt)); xstale[q, j] = xm
                X[q, j] = np.float32(np.median(vals)); X[q, j + 5] = np.float32(k / 9); X[q, j + 10] = np.float32(xm / 60); X[q, j + 15] = 0
                status_ch[q, j] = status; don_id[q, j, :k] = ids; don_t[q, j, :k] = tt
            # X-slot: keep A's 15 coverage slots, replace medians only
            for j in range(5):
                if pm['count'][rows[q], j] == 0: continue
                if pw['count'][rows[q], j] > 0: XS[q, j] = Dref[q, j]; xslot_src[q, j] = 'D_wrong_basket_median'
                elif status_ch[q, j] in ('exact', 'tolerance'): XS[q, j] = X[q, j]; xslot_src[q, j] = 'X_real_median'
                else: xslot_src[q, j] = 'incomplete'
        has = A[:, 15:20] == 0
        chs = np.where(has, status_ch, 'no_donor_in_A')
        q_unmatched = np.any(np.char.startswith(chs.astype(str), 'unmatched'), axis=1)
        q_exact = ~q_unmatched & np.all((chs == 'exact') | (chs == 'no_donor_in_A'), axis=1)
        q_status = np.where(q_unmatched, 'unmatched', np.where(q_exact, 'exact', 'tolerance'))
        informative = has.any(1)
        X[q_unmatched] = A[q_unmatched]  # unmatched queries keep A input and are excluded from X-real results
        xs_incomplete = np.any(xslot_src == 'incomplete', axis=1); XS[xs_incomplete] = A[xs_incomplete]
        # 20-dim consistency checks
        exm = q_status == 'exact'
        assert np.array_equal(X[exm][:, 5:20], A[exm][:, 5:20]), 'exact X-real must equal A on count/staleness/missing'
        assert np.array_equal(XS[:, 5:20], A[:, 5:20]), 'X-slot must keep A coverage slots'
        tolm = q_status == 'tolerance'; assert np.array_equal(X[tolm][:, 5:10], A[tolm][:, 5:10]) and np.array_equal(X[tolm][:, 15:20], A[tolm][:, 15:20])
        np.savez_compressed(OUT / f'donor_indices/seed_{seed}_X.npz', window_id=c['window_id'], object_id=obj, forecast_origin=org,
                            X_real_ref=X, X_slot_ref=XS, query_status=q_status, informative=informative, x_slot_incomplete=xs_incomplete,
                            channel_status=chs.astype(str), x_slot_source=xslot_src.astype(str), donor_object_ids=don_id, donor_step_indices=don_t,
                            x_median_staleness=xstale, a_median_staleness=pm['median_staleness_months'][rows], rng_rule=np.array('default_rng(seed*100000+raw_query_row)'))
        # quality rows
        n = N
        qrows.append(dict(seed=seed, level='query', queries=n, exact_pct=100 * float((q_status == 'exact').mean()), tolerance_pct=100 * float((q_status == 'tolerance').mean()),
                          unmatched_pct=100 * float(q_unmatched.mean()), informative_pct=100 * float(informative.mean()),
                          informative_exact_pct=100 * float((informative & (q_status == 'exact')).sum() / informative.sum()),
                          informative_tolerance_pct=100 * float((informative & (q_status == 'tolerance')).sum() / informative.sum()),
                          informative_unmatched_pct=100 * float((informative & q_unmatched).sum() / informative.sum()),
                          trivially_matched_all_channels_no_donor=int((~informative).sum()), x_slot_incomplete_pct=100 * float(xs_incomplete.mean()),
                          x_slot_channels_from_D=int((xslot_src == 'D_wrong_basket_median').sum()), x_slot_channels_from_Xreal=int((xslot_src == 'X_real_median').sum())))
        for j in range(5):
            h = has[:, j]; sj = chs[:, j]; mt = h & np.isin(sj, ['exact', 'tolerance'])
            d = np.abs(xstale[mt, j] - pm['median_staleness_months'][rows][mt, j])
            chrows.append(dict(seed=seed, channel=CH[j], queries_with_A_donor=int(h.sum()), exact=int((sj == 'exact').sum()), tolerance=int((sj == 'tolerance').sum()),
                               unmatched_staleness=int((sj == 'unmatched_staleness').sum()), unmatched_insufficient_candidates=int((sj == 'unmatched_insufficient_candidates').sum()),
                               count_abs_diff_mean_matched=float(np.abs(X[mt, j + 5] - A[mt, j + 5]).mean() * 9) if mt.any() else np.nan,
                               median_staleness_abs_diff_mean=float(d.mean()) if mt.any() else np.nan, median_staleness_abs_diff_max=float(d.max()) if mt.any() else np.nan,
                               D_vs_A_count_abs_diff_mean=float(np.abs(Dref[h, j + 5] - A[h, j + 5]).mean() * 9),
                               D_vs_A_median_staleness_abs_diff_mean=float(np.nanmean(np.abs(pw['median_staleness_months'][rows][h, j] - pm['median_staleness_months'][rows][h, j])))))
        # training distribution support
        tr = load(D5 / f'cache/seed_{seed}/train.npz')['matched_basket']
        from scipy.spatial import cKDTree
        tree = cKDTree(tr.astype(np.float64)); dA, _ = tree.query(A.astype(np.float64)); thr = np.percentile(dA, 99)
        for name, R, sel in [('A', A, np.ones(N, bool)), ('D', Dref, np.ones(N, bool)), ('X_real', X, ~q_unmatched), ('X_slot', XS, ~xs_incomplete)]:
            dd, _ = tree.query(R[sel].astype(np.float64)); row = dict(seed=seed, reference=name, queries=int(sel.sum()), nn_dist_gt_A_P99_pct=100 * float((dd > thr).mean()))
            for j in range(5):
                tv = tr[tr[:, j + 15] == 0, j]; lo, hi = np.percentile(tv, [0.5, 99.5]); rv = R[sel][R[sel][:, j + 15] == 0, j]
                row[f'{CH[j]}_median_outside_train_P0.5_P99.5_pct'] = 100 * float(((rv < lo) | (rv > hi)).mean()) if len(rv) else np.nan
            dist.append(row)
        print(seed, qrows[-1], flush=True)
    pd.DataFrame(qrows).to_csv(SUP / 'q1_matching_query_level.csv', index=False)
    pd.DataFrame(chrows).to_csv(SUP / 'q1_matching_channel_level.csv', index=False)
    pd.DataFrame(dist).to_csv(SUP / 'q1_training_support.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(pd.DataFrame(chrows).to_string()); print(pd.DataFrame(dist).to_string())

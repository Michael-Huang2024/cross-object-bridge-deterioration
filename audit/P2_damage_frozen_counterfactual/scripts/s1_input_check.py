"""Step 2: no-donor encoding check on the saved training cache, training-distribution frequencies, and
matched-vs-wrong Damage coverage comparison on test (for condition D's coverage-matched subset)."""
from common import *
CH = ['Deff', 'Jcl', 'Csurf', 'Crebar', 'Damage']
enc_rows, dist_rows, cov_rows = [], [], []
for seed in SEEDS:
    for part in ['train', 'validation', 'test']:
        cache = load(D5 / f'cache/seed_{seed}/{part}.npz'); rows = cache['raw_query_rows']
        for method in ['matched_basket', 'wrong_basket']:
            p = load(D4 / f'seed_{seed}/donor_provenance/{part}_{method}.npz')
            assert np.array_equal(p['window_id'][rows], cache['window_id'])
            cnt = p['count'][rows].astype(int); ref = cache[method]; none = cnt == 0
            # encoding check: count==0 -> (0,0,1,1); count>0 -> count/9, indicator 0, staleness/60
            for j in range(5):
                n0 = none[:, j]
                enc_rows.append(dict(seed=seed, partition=part, method=method, channel=CH[j], queries=len(rows), no_donor_queries=int(n0.sum()),
                    no_donor_encoding_is_0_0_1_1=bool(np.all(ref[n0][:, [j, j + 5, j + 10, j + 15]] == np.array(NO_DONOR, np.float32))),
                    with_donor_count_slot_ok=bool(np.allclose(ref[~n0, j + 5], cnt[~n0, j] / 9, atol=1e-6)),
                    with_donor_indicator_zero=bool(np.all(ref[~n0, j + 15] == 0)),
                    with_donor_staleness_ok=bool(np.allclose(ref[~n0, j + 10], p['median_staleness_months'][rows][~n0, j] / 60, atol=1e-6))))
            if method == 'matched_basket':
                for scope, sel in [('cache_rows', rows), ('all_provenance_queries', np.arange(len(p['count'])))]:
                    c = p['count'][sel].astype(int)
                    dist_rows.append(dict(seed=seed, partition=part, scope=scope, queries=len(sel),
                        all5_no_donor_frac=float((c == 0).all(1).mean()), damage_no_donor_frac=float((c[:, 4] == 0).mean()),
                        damage_only_no_donor_frac=float(((c[:, 4] == 0) & (c[:, :4] > 0).any(1)).mean()),
                        any_no_donor_frac=float((c == 0).any(1).mean()),
                        **{f'{CH[j]}_no_donor_frac': float((c[:, j] == 0).mean()) for j in range(5)},
                        damage_count_mean=float(c[:, 4].mean())))
        # self_only constant check
        assert np.all(cache['self_only'] == np.r_[np.zeros(10), np.ones(10)].astype(np.float32))
    # test coverage comparison matched vs wrong (Damage channel)
    c = test_cache(seed); rows = c['raw_query_rows']
    pm = load(D4 / f'seed_{seed}/donor_provenance/test_matched_basket.npz'); pw = load(D4 / f'seed_{seed}/donor_provenance/test_wrong_basket.npz')
    cm, cw = pm['count'][rows, 4].astype(int), pw['count'][rows, 4].astype(int)
    sm, sw = pm['median_staleness_months'][rows, 4], pw['median_staleness_months'][rows, 4]
    same = cm == cw
    stale_ok = np.where((cm == 0) & (cw == 0), True, np.abs(np.nan_to_num(sm, nan=1e9) - np.nan_to_num(sw, nan=-1e9)) <= 6)
    sub = same & stale_ok
    np.savez_compressed(SUP / f's1_coverage_matched_subset_seed_{seed}.npz', window_id=c['window_id'], coverage_matched=sub,
                        matched_count=cm, wrong_count=cw, matched_staleness=sm, wrong_staleness=sw)
    cov_rows.append(dict(seed=seed, queries=len(rows), matched_damage_count_mean=float(cm.mean()), wrong_damage_count_mean=float(cw.mean()),
        matched_damage_no_donor_frac=float((cm == 0).mean()), wrong_damage_no_donor_frac=float((cw == 0).mean()),
        matched_damage_staleness_median=float(np.nanmedian(sm)) if np.isfinite(sm).any() else np.nan,
        wrong_damage_staleness_median=float(np.nanmedian(sw)) if np.isfinite(sw).any() else np.nan,
        same_count_frac=float(same.mean()), coverage_matched_queries=int(sub.sum()), coverage_matched_frac=float(sub.mean()),
        coverage_matched_both_zero=int((sub & (cm == 0)).sum())))
enc = pd.DataFrame(enc_rows); enc.to_csv(SUP / 's1_no_donor_encoding_check.csv', index=False)
dist = pd.DataFrame(dist_rows); dist.to_csv(SUP / 's1_training_distribution.csv', index=False)
cov = pd.DataFrame(cov_rows); cov.to_csv(SUP / 's1_test_damage_coverage_matched_vs_wrong.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(enc.groupby(['partition', 'method'])[['no_donor_encoding_is_0_0_1_1', 'with_donor_count_slot_ok', 'with_donor_indicator_zero', 'with_donor_staleness_ok']].all())
print(dist); print(cov)

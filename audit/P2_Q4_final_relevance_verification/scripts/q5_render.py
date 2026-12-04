"""Q4 step 6: render 01_reproduction_audit.md, 06_five_seed_three_target_summary.md tables, and the input file map (sha256)."""
from common import *

def table(df):
    cols = list(df.columns); out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for r in df.itertuples(index=False): out.append('| ' + ' | '.join((f'{v:.5g}' if isinstance(v, float) else str(v)) for v in r) + ' |')
    return '\n'.join(out)

env = json.loads((SUP / 'q0_environment.json').read_text()); rep = pd.read_csv(SUP / 'q0_reproduction.csv')
q1 = pd.read_csv(SUP / 'q1_matching_query_level.csv'); ts = pd.read_csv(SUP / 'q1_training_support.csv'); y2s = pd.read_csv(SUP / 'q3_y2_sufficiency.csv')
txt = ['# 01 复现与质量控制审计', '',
 f"环境：{env['executable']}；Python {env['python'].split()[0]}；torch {env['torch']}（CUDA {env['cuda']}）；pytorch_forecasting {env['pytorch_forecasting']}；numpy {env['numpy']}；pandas {env['pandas']}；{env['gpu']}。"
 '与上一轮冻结模型反事实实验相同（训练时的 C:\\Python314 环境已缺失依赖，见 audit/P2_damage_frozen_counterfactual/00_environment_and_reproduction.md）。adapter.py 为 D5 原文件逐字节副本；确定性设置、batch 128、shuffle False 与 evaluate.py 相同。', '',
 '## QC1 A、D 逐点复现', '',
 f"A（Matched best.pt + matched 参考）与上一轮及正式 matched 预测比较；D（Matched best.pt + wrong 参考）与上一轮比较。门槛：RMSE 差 < 1e-6 且逐点差 < 1e-4。结果：**{'全部通过' if rep.passed.all() else '未通过'}**；最大逐点差 = {rep.max_abs_pointwise_diff.max():.3g}，最大 RMSE 差 = {rep.abs_RMSE_diff.max():.3g}。Matched best.pt 的 sha256 与 fixed_checkpoint_manifest 一致。", '',
 table(rep[['seed', 'condition', 'compared_with', 'target', 'RMSE_rerun', 'abs_RMSE_diff', 'max_abs_pointwise_diff', 'passed']]), '',
 '## QC2 X-real 真实 donor 来源审计', '',
 '构造脚本对每个被选 donor 断言：Cell ≠ 目标 Cell；分区 = test；该对象该通道在所取月份确有可见观测（observed_mask=True）；取值月份 ≤ 预测起点且陈旧度 ≤ 59；同一通道内 donor 对象不重复；数值有限。所有断言通过（脚本未报错）。donor 对象号与月份逐查询、逐通道保存在 donor_indices/seed_<s>_X.npz（donor_object_ids、donor_step_indices；-1 为空位），随机打破平局规则 default_rng(seed×100000+raw_query_row)。', '',
 '## QC3 20 维特征一致性', '',
 '- X-real exact 查询：count/9、中位陈旧度/60、无 donor 标记 15 维与 A **逐位相同**（断言通过）；只有 5 个中位数槽不同。',
 '- X-real tolerance 查询：count 与无 donor 标记与 A 逐位相同；陈旧度槽差 ≤ 3/60。',
 '- X-slot：15 个覆盖槽与 A 逐位相同（断言通过）；中位数来源见 donor_indices 中 x_slot_source（D_wrong_basket_median / X_real_median / incomplete）。',
 '- Y2 high/low：15 个覆盖槽与 X-real 逐位相同（断言通过）。', '',
 '## QC4 新输入的训练分布支持度', '',
 '最近邻距离以 A 测试参考到训练参考的 P99 为界；中位数槽以训练值 [P0.5, P99.5] 为界。所有新参考的越界比例均 < 5%，未触发标注阈值。', '', table(ts), '',
 '## QC5 测试对象与预测起点一致', '', '所有条件的预测文件 object_id、forecast_origin、window_id 与测试缓存逐项相等（分析脚本断言）；真值取自正式 predictions.npz 的 truth。', '',
 '## QC6 不使用未来真值或测试误差选择 donor', '', 'X-real 选择只用 A 的 donor 数和陈旧度、候选对象可见观测时间；Y2 只用 S_hist（起点前可见值）或 S_cfg（静态配置）。latent 只在 Y3 事后诊断中使用。所有规则在推理前写入 00_preregistered_rules.md。', '',
 '## QC7 Bootstrap 聚类结构', '', '每个 seed 内按 10 个测试 Cell 整体有放回抽样，2000 次，default_rng(20261028)；总体量 = 五个 seed 的 ΔMSE 等权平均。', '',
 '## QC8 匹配失败记录', '', table(q1[['seed', 'exact_pct', 'tolerance_pct', 'unmatched_pct', 'informative_pct', 'trivially_matched_all_channels_no_donor', 'x_slot_incomplete_pct']]), '',
 'unmatched 查询保留 A 输入、标记为 unmatched，不进入 X-real 结果；原因逐通道记录（unmatched_staleness；候选不足为 0），见 02_donor_matching_quality.csv。', '',
 '## Y2 充足性', '', table(y2s), '', '所有 seed 两种相似度都满足预设门槛（≥500 个有效查询且覆盖 ≥3 个 Cell），Y2 推理全部执行。', '',
 '## QC9 主实验与辅助实验区分', '', 'X-real 为主实验；X-slot 为 Controlled feature-slot intervention, not necessarily a naturally realizable donor configuration；Y3 为事后诊断。各自单独成文件/成行。']
(OUT / '01_reproduction_audit.md').write_text('\n'.join(txt), encoding='utf-8')

a = pd.read_csv(SUP / 'q4_all_paired_results.csv'); ps = a[a.seed != 'pooled_mean_of_5'].copy(); ps['seed'] = ps.seed.astype(int); po = a[a.seed == 'pooled_mean_of_5']
out = ['# 06 五个 seed × 三个指标统一汇总（Task Z）', '', '全部为绝对 RMSE（simulation units），同一表内为同一查询集合的配对比较。ΔMSE = MSE(counterfactual) − MSE(A)，正值 = 原始 Matched（同 Cell）更好。', '']
for scope in ['Complete', 'Visible']:
    out += [f'## {scope}', '', '### 表 Z1：全部测试查询（S、B、A、D）', '']
    d = ps[(ps.comparison == 'D_vs_A') & (ps.query_set == 'ALL') & (ps.scope == scope)]
    out += [table(d[['target', 'seed', 'positions', 'RMSE_S', 'RMSE_B', 'RMSE_A', 'RMSE_D', 'dMSE']].rename(columns={'dMSE': 'dMSE_D_minus_A'})), '']
    out += ['### 表 Z2：共同查询集合 Z_common（X-real 匹配 ∩ X-slot 完整 ∩ Y2-hist 有效）上的全部条件', '']
    d = ps[(ps.comparison == 'Xreal_vs_A') & (ps.query_set == 'Z_common') & (ps.scope == scope)]
    out += [table(d[['target', 'seed', 'queries_pct', 'RMSE_S', 'RMSE_A', 'RMSE_D', 'RMSE_Xreal', 'RMSE_Xslot', 'RMSE_Y2hist_high', 'RMSE_Y2hist_low', 'RMSE_Y2cfg_high', 'RMSE_Y2cfg_low']]), '']
    out += ['### 表 Z3：各对照的总体结果（五 seed ΔMSE 平均、Cell bootstrap 95% 区间、正向 seed 数、预注册等级）', '']
    d = po[(po.scope == scope) & (((po.comparison == 'D_vs_A') & po.query_set.isin(['ALL', 'XM'])) | ((po.comparison == 'Xreal_vs_A') & po.query_set.isin(['XM', 'XE'])) |
                                   ((po.comparison == 'Xslot_vs_A') & (po.query_set == 'XS')) | po.comparison.isin(['Y2hist_low_vs_high', 'Y2cfg_low_vs_high']))]
    out += [table(d[['comparison', 'query_set', 'target', 'dMSE', 'boot_lo', 'boot_hi', 'positive_seeds', 'R_ratio', 'retention_class', 'evidence_class']].fillna('')), '']
s = pd.read_csv(SUP / 'q4_stratification.csv'); s = s[(s.scope == 'Complete') & s.stratifier.isin(['target_variable_measured', 'target_observed_in_60m_window'])]
g = s.groupby(['stratifier', 'stratum', 'query_set', 'counterfactual', 'target']).agg(positive_seeds=('dSSE_cf_minus_A', lambda v: int((v > 0).sum())), mean_dMSE=('dMSE_cf_minus_A', 'mean'),
                                                                                    mean_RMSE_S=('RMSE_S', 'mean'), mean_RMSE_A=('RMSE_A', 'mean'), positions=('positions', 'sum')).reset_index()
out += ['## 按目标自身观测分层（Complete，描述性；mean_dMSE 为五个 seed 的简单平均）', '', table(g), '',
        '年龄段与 Cell 分层见 supporting/q4_stratification.csv、supporting/q4_cell_level_descriptive.csv（仅描述，不做独立样本检验）。']
(OUT / '06_five_seed_three_target_summary.md').write_text('\n'.join(out), encoding='utf-8')

# input file map
paths = [D5 / 'fixed_checkpoint_manifest.csv', D5 / 'adapter.py', D4 / 'feature_schema.json']
for s_ in SEEDS:
    paths += [D5 / f'seed_{s_}/matched_basket/best.pt', D5 / f'seed_{s_}/self_only/best.pt', D5 / f'cache/seed_{s_}/test.npz', D5 / f'cache/seed_{s_}/train.npz',
              D5 / f'evaluation/seed_{s_}_self_only_predictions.npz', D5 / f'evaluation/seed_{s_}_matched_basket_predictions.npz',
              D4 / f'seed_{s_}/training_statistics.json', D4 / f'seed_{s_}/visible/common_visible.npz', D4 / f'seed_{s_}/visible/frozen_masks.npz',
              D4 / f'seed_{s_}/donor_provenance/test_matched_basket.npz', D4 / f'seed_{s_}/donor_provenance/test_wrong_basket.npz',
              SRC / f'seed_{s_}/monthly_source.npz', PREV / f'counterfactual_predictions/seed_{s_}_A.npz', PREV / f'counterfactual_predictions/seed_{s_}_D.npz',
              PREV / f'counterfactual_predictions/seed_{s_}_B.npz']
pd.DataFrame([dict(path=str(p), role='input (read-only)', sha256=sha(p), bytes=p.stat().st_size) for p in paths]).to_csv(SUP / 'input_file_map_sha256.csv', index=False)
print('rendered')

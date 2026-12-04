"""Step 5: render 00/01 markdown reports from saved CSV/JSON outputs (no new numbers computed here except table formatting)."""
from common import *

def table(df, fmt=None):
    cols = list(df.columns); out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in df.itertuples(index=False):
        out.append('| ' + ' | '.join((f'{v:.6g}' if isinstance(v, float) else str(v)) for v in r) + ' |')
    return '\n'.join(out)

env = json.loads((SUP / 's0_environment.json').read_text(encoding='utf-8'))
rep = pd.read_csv(SUP / 's0_reproduction.csv'); shas = pd.read_csv(SUP / 's0_checkpoint_sha256.csv'); runs = pd.read_csv(SUP / 's2_counterfactual_runs.csv')
tr = env['training_environment']
txt = ['# 00 环境与复现核对', '',
 '## 1. 运行环境', '',
 '**与任务书的偏离（必须说明）**：任务书要求使用训练时环境 `C:\\Python314\\python.exe`（torch 2.13.0+cu126）。本次检查时该解释器的 site-packages 只剩 pip，训练时实际加载包的用户目录 `C:\\Users\\micha\\AppData\\Roaming\\Python\\Python314\\site-packages` 已不存在，因此无法使用原环境。'
 '改用本机已有的 `D:\\论文2-A Data Engineering\\P2_717\\.venv311`（pytorch_forecasting、numpy、pandas 版本与训练/独立评估记录一致，torch 版本不同）。是否可用以第 3 节的复现门槛判定；该环境通过且逐点差为 0.0，所以继续执行。本次没有安装、修改任何环境。', '',
 '| 项目 | 本次运行 | 训练时记录（D5/hardware_environment.json，独立评估 runtime_versions.json） |', '|---|---|---|',
 f"| Python | {env['python'].split()[0]}（{env['executable']}） | {tr['python'].split()[0]}（C:\\Python314\\python.exe） |",
 f"| torch | {env['torch']}（CUDA {env['torch_cuda']}，cuDNN {env['cudnn']}） | {tr['torch']}（CUDA {tr['cuda']}） |",
 f"| pytorch_forecasting | {env['pytorch_forecasting']} | 1.8.0 |", f"| lightning | {env['lightning']} | 未记录 |",
 f"| numpy / pandas | {env['numpy']} / {env['pandas']} | 2.4.6 / 3.0.3 |", f"| GPU | {env['gpu']} | {tr['GPU']} |", '',
 '确定性设置与 evaluate.py 相同：CUBLAS_WORKSPACE_CONFIG=:4096:8，TF32 关闭，cudnn.deterministic=True，benchmark=False，use_deterministic_algorithms(True, warn_only=True)，float32 matmul precision highest，batch_size=128，shuffle=False，num_workers=0；adapter.py 为原文件逐字节复制（sha256 一致）后 import。', '',
 '## 2. sha256 核对', '',
 f"fixed_checkpoint_manifest.csv 自身 sha256 与 .sha256 文件一致。15 个 best.pt 全部与清单一致：{bool(shas[shas.file=='best.pt'].match.all())}。last.pt 没有冻结清单，只记录本次读取时的 sha256（supporting/s0_checkpoint_sha256.csv）。", '',
 table(shas[['seed', 'method', 'file', 'sha256', 'match']].fillna('无冻结清单')), '',
 '## 3. S/A/W 复现（门槛：每个 seed、每个指标 Complete 合并三步 RMSE 绝对差 < 1e-6，且最大逐点差 < 1e-4）', '',
 f"结果：**{'全部通过' if rep.passed.all() else '未通过'}**。最大 RMSE 绝对差 = {rep.abs_RMSE_diff.max():.3g}；最大逐点绝对差 = {rep.max_abs_pointwise_diff.max():.3g}（与正式 predictions.npz 逐位相同）。", '',
 table(rep[['seed', 'condition', 'target', 'formal_RMSE_complete', 'rerun_RMSE_complete', 'abs_RMSE_diff', 'max_abs_pointwise_diff', 'passed']]), '',
 '## 4. 反事实条件运行记录', '', table(runs[['seed', 'condition', 'model', 'checkpoint_epoch', 'reference', 'damage_slots_forced_no_donor']]), '',
 '预测文件：counterfactual_predictions/seed_<s>_<condition>.npz（S、A、W 为本次复现的重跑结果；B、C、D、E、F 为反事实；均含 prediction（反标准化，simulation units）、object_id、forecast_origin、window_id、cell、checkpoint、checkpoint_epoch）。后续分解统一使用本次重跑的 S/A/W（与正式结果逐位相同）。']
(OUT / '00_environment_and_reproduction.md').write_text('\n'.join(txt), encoding='utf-8')

enc = pd.read_csv(SUP / 's1_no_donor_encoding_check.csv'); dist = pd.read_csv(SUP / 's1_training_distribution.csv'); cov = pd.read_csv(SUP / 's1_test_damage_coverage_matched_vs_wrong.csv')
flags = ['no_donor_encoding_is_0_0_1_1', 'with_donor_count_slot_ok', 'with_donor_indicator_zero', 'with_donor_staleness_ok']
tr = dist[dist.partition == 'train']
txt = ['# 01 输入分布检查（条件 B/C 的编码与训练分布；条件 D 的覆盖控制）', '',
 '## 1. "无 donor"编码核查', '',
 '依据原 data_access.py 的构造：count=0 时 ref[j]=0、ref[j+5]=0、ref[j+10]=1、ref[j+15]=1；count>0 时 ref[j+5]=count/9、ref[j+10]=中位陈旧度/60、ref[j+15]=0。'
 '逐条核对 D5\\cache\\seed_<s>\\{train,validation,test}.npz 中 matched_basket / wrong_basket 参考与 D4 donor_provenance 的 count、median_staleness_months（按 cache 的 raw_query_rows 对齐 window_id）。self_only 参考在三个分区均为常量 [0]*10+[1]*10。', '',
 f"结果：5 seed × 3 分区 × 2 方法 × 5 通道 = {len(enc)} 项检查，四项全部为 True：{bool(enc[flags].all().all())}。因此条件 B（全部无 donor）和条件 C（Damage 四个槽改为 0,0,1,1）使用的正是训练时的真实无 donor 编码。", '',
 '## 2. 训练查询中无 donor 的比例（matched_basket）', '',
 'cache_rows = 实际进入训练的查询（有监督标签的行，cache\\train.npz 的 raw_query_rows）；all_provenance_queries = train_matched_basket.npz 的全部 32040 条查询。', '',
 table(tr[['seed', 'scope', 'queries', 'all5_no_donor_frac', 'damage_no_donor_frac', 'damage_only_no_donor_frac', 'damage_count_mean']]), '',
 '判定（按预先规则，用实际训练行 cache_rows）：', '']
for r in tr[tr.scope == 'cache_rows'].itertuples():
    txt.append(f"- seed {r.seed}：5 通道全部无 donor = {100*r.all5_no_donor_frac:.2f}%，Damage 无 donor = {100*r.damage_no_donor_frac:.2f}% → " + ('**B 可能超出训练分布（<1%），该 seed 主要结论以 C 为准**' if r.all5_no_donor_frac < 0.01 else 'B 在训练分布内（≥1%），但仍属少数情形'))
txt += ['', '注意：即使 ≥1%，"全部无 donor"在训练中也只占 0.8%–4.7%，B 对 Matched 模型来说是少见输入；Damage 单通道无 donor（C 的情形）占 11%–20%，C 更接近训练分布。', '',
 '测试集 matched_basket 中全部无 donor 的比例（参考）：' + '，'.join(f"{r.seed} {100*r.all5_no_donor_frac:.2f}%" for r in dist[(dist.partition == 'test') & (dist.scope == 'cache_rows')].itertuples()) + '。', '',
 '## 3. 条件 D 的覆盖对比（测试集，Damage 通道）', '',
 '覆盖匹配子集定义：matched 与 wrong 的 Damage donor 数相同，且（两者均为 0 个 donor，或中位陈旧度相差 ≤ 6 个月）。逐查询标记保存在 supporting/s1_coverage_matched_subset_seed_<s>.npz。', '',
 table(cov), '',
 '说明：matched 与 wrong 的 Damage donor 数相同的查询只占 18%–34%，加上陈旧度条件后覆盖匹配子集为 9%–22% 的查询，样本量较小；子集上的 A 与 D 比较见 02_decomposition_by_seed.csv 中 scope = *_coverage_matched 的行。']
(OUT / '01_input_distribution_check.md').write_text('\n'.join(txt), encoding='utf-8')
print('rendered 00, 01')

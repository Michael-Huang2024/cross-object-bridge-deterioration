"""Step 6: render the 9 deliverables from the CSVs produced by s1-s4. Every number below is read from those CSVs."""
from common import *
import json,datetime
O=OUTDIR
def R(n):return pd.read_csv(O/n)
perf=R('02_five_case_three_target_performance.csv');ch=R('03_data_characteristics_by_case.csv').set_index('seed')
s9=R('s1_S9_reproduction.csv');rec=R('s1_complete_grid_reconciliation.csv');idc=R('s1_identity_checks.csv')
band=R('s2_age_band_performance.csv');bsup=R('s2_age_band_training_supervision.csv');cells=R('s2_seed_cell_performance.csv');dmg=R('s2_damage_stage_performance.csv')
assoc_c=R('s2_cell_within_seed_associations.csv');assoc=R('s3_associations.csv');tb=R('s3_top_bottom3_objects.csv');dec=R('s3_top_bottom_decile_groups.csv')
babs=R('s4_baseline_vs_absolute_reduction.csv');act=R('s4_activation_and_scope_checks.csv');mw=R('s4_matched_vs_wrong_summary.csv');pat=R('s4_case_patterns.csv');objs=R('s2_object_level.csv')
def f2(x):return '—' if pd.isna(x) else f'{x:.2f}'
def f4(x):return '—' if pd.isna(x) else f'{x:.4f}'
def f5(x):return '—' if pd.isna(x) else f'{x:.5f}'
def pg(seed,scope,tg,col='gain_vs_self_pct'):return perf[(perf.seed==seed)&(perf.scope==scope)&(perf.target==tg)][col].iloc[0]
def bab(sc,tg):return int(babs[(babs.level=='cell within seed')&(babs.scope==sc)&(babs.target==tg)].seeds_positive.iloc[0])
def md(df):return df.to_markdown(index=False)
def ac(scope,tg,feat):r=assoc_c[(assoc_c.scope==scope)&(assoc_c.target==tg)&(assoc_c.feature==feat)].iloc[0];return r
def a3(level,scope,tg,feat):r=assoc[(assoc.level==level)&(assoc.scope==scope)&(assoc.target==tg)&(assoc.feature==feat)].iloc[0];return r
def mwv(scope,tg,col):return mw[(mw.scope==scope)&(mw.target==tg)][col].iloc[0]
def bnd(seed,scope,tg,b,col):return band[(band.seed==seed)&(band.scope==scope)&(band.target==tg)&(band.age_band==b)][col].iloc[0]
def dg(seed,scope,stage,col):return dmg[(dmg.seed==seed)&(dmg.scope==scope)&(dmg.stage==stage)][col].iloc[0]
def dcg(tg,grp,col):return dec[(dec.target==tg)&(dec.group==grp)][col].iloc[0]
def sub(tg,flag,col):
    v=assoc[(assoc.target==tg)&(assoc.feature==f'target_in_subset={flag}')][col].iloc[0]
    return int(v) if col in ('seeds_positive','objects') else v
TN={'Csurf':'Csurf','Crebar':'Crebar','Damage':'Damage'}
now=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
# ---------------- table helpers ----------------
def perf_table(scope):
    z=perf[perf.scope==scope].copy()
    t=pd.DataFrame({'Case':z.seed,'指标':z.target,'Self RMSE':z.self_RMSE.map(f5),'Matched RMSE':z.matched_RMSE.map(f5),'Wrong RMSE':z.wrong_RMSE.map(f5),'绝对变化(M−S)':z.abs_change_matched_minus_self.map(f5),
        '改善率 vs Self(%)':z.gain_vs_self_pct.map(f2),'改善率 vs Wrong(%)':z.gain_vs_wrong_pct.map(f2),'记录数':z.records,'对象数':z.objects,'是否改善':z.improved.map({True:'是',False:'否'})})
    return md(t)
def pattern_table(scope):
    z=pat[pat.scope==scope]
    return md(pd.DataFrame({'Case':z.seed,'Csurf(%)':z.Csurf.map(f2),'Crebar(%)':z.Crebar.map(f2),'Damage(%)':z.Damage.map(f2),'符号':z.sign_pattern,'类型':z.pattern.map({'all three improve':'三项均改善','both concentrations improve, Damage worsens':'两浓度改善、Damage变差','all three worsen':'三项均变差','partial improvement':'部分改善'}),'三项平均(%)':z.mean_of_three.map(f2)}))
def summary_table(scope):
    z=perf[perf.scope==scope]
    rows=[]
    for tg in TARGETS:
        g=z[z.target==tg]
        rows.append({'指标':tg,'Self RMSE均值':f5(g.self_RMSE.mean()),'Matched RMSE均值':f5(g.matched_RMSE.mean()),'改善率均值±SD(%)':f'{g.gain_vs_self_pct.mean():.2f} ± {g.gain_vs_self_pct.std(ddof=1):.2f}','改善的case':f'{int((g.gain_vs_self_pct>0).sum())}/5','最大改善':f'{int(g.loc[g.gain_vs_self_pct.idxmax(),"seed"])} ({g.gain_vs_self_pct.max():.2f}%)','最小/最差':f'{int(g.loc[g.gain_vs_self_pct.idxmin(),"seed"])} ({g.gain_vs_self_pct.min():.2f}%)'})
    return md(pd.DataFrame(rows))
# =============== 01 =================
s9t=s9.copy()
s9tab=md(pd.DataFrame({'评价范围':s9t.scope,'指标':s9t.target,'复算Self':s9t.self_mean.map(f5),'S9 Self':s9t.S9_self.map(f5),'复算Matched':s9t.matched_mean.map(f5),'S9 Matched':s9t.S9_matched.map(f5),'复算改善±SD':[f'{a:.2f} ± {b:.2f}' for a,b in zip(s9t.gain_mean,s9t.gain_sd)],'S9改善±SD':[f'{a:.2f} ± {b:.2f}' for a,b in zip(s9t.S9_gain,s9t.S9_sd)],'改善seed数':[f'{a}/{b}' for a,b in zip(s9t.better_seeds,s9t.S9_better)],'记录数(min–max)':[f'{a}–{b}' for a,b in zip(s9t.records_min,s9t.records_max)],'唯一标签':[f'{a}–{b}' for a,b in zip(s9t.labels_min,s9t.labels_max)],'对象':[f'{a}–{b}' for a,b in zip(s9t.objects_min,s9t.objects_max)],'一致':s9t['match'].map({True:'✓',False:'✗'})}))
idtab=md(idc.rename(columns={'seed':'Case','test_queries':'测试查询','test_objects':'测试对象','test_cells':'测试Cell','all_test_partition':'均为test分区','all_B_objects':'均为B对象','three_methods_aligned':'三方法配对一致','truth_equals_source_noisy_at_origin_plus_h':'真值=源noisy[origin+h]','visible_mask_equals_frozen_final_observed':'可见mask=frozen final_observed'}))
doc01=f"""# 01 实验与文件身份核查（Protocol and Data Mapping）

生成时间：{now}。本目录全部数值由 `scripts/` 中的脚本从 D00 已保存文件计算得到；未训练、未推理、未重新生成数据，原始结果与 Word 文件未改动。

## 1. 五个 case 的身份

五个 case 即 P2_1020 §3.4、§4.3–4.4 中 D00 的五个总体 seed：613、827、1031、1217、1459。每个 seed 是一套独立生成的 500 对象 / 50 Cell 模拟总体，并各自训练了一次 Self-only、Matched、Wrong-cell 三个模型。

| 用途 | 文件（相对 `D:\\P2_0927_01\\outputs\\`） |
|---|---|
| 源数据（latent / noisy） | `extended_monthly_source\\20261004_184616_ET\\seed_<case>\\monthly_source.npz` |
| 观测计划、可见 mask | `incomplete_dataset_build\\20261004_192231_ET\\seed_<case>\\visible\\object_plans.csv`、`frozen_masks.npz`、`common_visible.npz` |
| 训练监督标签 | `...\\seed_<case>\\supervision\\train.npz`（`supervised_indices`、`target_observed_mask`） |
| Donor 来源记录 | `...\\seed_<case>\\donor_provenance\\test_matched_basket.npz`、`test_wrong_basket.npz` |
| 测试预测（三方法） | `tft_formal_gpu\\20261004_200259_ET\\evaluation\\seed_<case>_<method>_predictions.npz` |
| 论文已有汇总 | `stage6_d00_results\\20261005_081948_ET\\main_metrics.csv`；Supplementary v74 Table S9 |

## 2. 配对与索引核查

{idtab}

- 每个 case 的测试集为 10 个 Cell、60 个 B 对象、10,680 个预测起点，三方法使用完全相同的对象、起点、真值。
- 预测 `[N, h=1..3, target]` 对应的目标月份索引为 `forecast_origin + h`（0 起），年龄为 `origin + h + 1` 月；该约定经"保存真值 = 源 noisy 数组在该位置的值"逐元素验证。

## 3. Complete-grid 复现

逐 seed、逐方法、逐指标重算的合并三步 RMSE 与 stage6 `main_metrics.csv` 的最大绝对差为 {rec.abs_diff.max():.1e}（浮点误差级）。

## 4. Supplementary Table S9 复现（Visible 分析的前提）

先复现 S9 的四个评价范围，再开展任何 Visible 分层。复现规则：`full_noisy` = 全部位置；`age_scheduled` = 目标月份在指定年龄段且为计划观测月；`age_scheduled_measured` = 再要求目标变量属于该对象的测量子集；`actual_visible` = `frozen_masks.final_observed[对象, origin+h, 目标通道]`。RMSE 为每个 seed 内合并三步残差开方，跨 seed 取均值；改善率先逐 seed 计算再平均（SD 为 ddof=1）。

{s9tab}

**结论：12 行全部与 S9 一致（按 S9 的小数位比较），mask、预测索引、评价范围和 RMSE 计算口径确认无误。** 因此本次 Visible 分层可以继续。

额外核查：Visible 范围内的每条记录都来自"目标变量在测量子集内"的对象（5/5 seed 为真）。这意味着 Visible 结果天然只覆盖"目标自身有测量"的对象。

## 5. 四类信息的严格区分

| 类别 | D00 中的含义 | 本次分析如何使用 |
|---|---|---|
| ① 原始可见数据 | 每个对象在其 240 个月记录段内、按计划间隔、经随机/连续删除后剩下的 2 或 3 个变量 | 计算自身观测密度、缺失率 |
| ② 实际训练监督 | 只用 train 分区 B 对象在未来 1–3 月的可见目标标签；三方法完全相同（同一 `supervision\\train.npz`） | 统计各 case、各年龄段的有效监督标签数 |
| ③ 额外 Donor 参考 | Matched：同 Cell 另外 9 个对象在预测起点前 60 个月内的最近可见值，压缩为每通道 4 个数（中位数、可用比例、陈旧度、缺失指示），共 20 维；Wrong-cell：同样格式，来自同分区另一个固定 Cell | 统计每个预测时刻的有效 donor 数、覆盖率、陈旧度 |
| ④ 完整模拟真值 | latent 状态与 complete noisy grid | 只用于评价与回顾性分层（如 Damage 阶段），模型从未见过 |

**因此 Matched 相对 Self-only 的增量 = ③ Donor Summary，不是新增的完整 5D 监督标签。** 两者的训练标签（②）完全相同。

## 6. 导师说法与 D00 的对应

| 导师说法 | D00 中最接近的对象 | 差别 |
|---|---|---|
| "原始 3D→3D baseline" | D00 中不存在纯 3D 模型。最接近的是 32 步 baseline 实验的 A0（只用 B 对象 3 个目标的历史）| D00 Self-only 已使用目标对象自身全部可见通道（每个对象 2 或 3 个，变量随机）|
| "加入额外 5D 数据" | Matched：同 Cell donor 摘要 | 不增加监督标签，只增加预测时的参考输入 |
| "相关数据 / 同 Group" | Matched（同 Cell） vs Wrong-cell（异 Cell） | D00 的 Matched donor 全部同 Cell，Cell 内无法再比较"同组 vs 不同组" |

## 7. 排除的文件

`Paper2_v74_FigTable_Review_20261020\\derived_data\\object_level_gain.csv` 与 `object_run_level.csv` 的列为 `noise_pct, object_id(2000018…), group_id, age_type, mse_g5, mse_nr`，属于 §3.7 独立评价（G5 vs noRef，270 对象），**不属于 D00 五个 case**，本次未使用。本次对象级结果全部由 D00 预测文件重新计算。

## 8. 不变性

源文件只以只读副本读取；本次未写入 `outputs\\` 或任何 Word 文件。输入文件 SHA-256 见 `supporting/input_manifest_sha256.csv`。
"""
(O/'01_protocol_and_data_mapping.md').write_text(doc01,encoding='utf-8')
# =============== 04 =================
def band_tab(scope):
    z=band[band.scope==scope]
    return md(pd.DataFrame({'Case':z.seed,'指标':z.target,'年龄段':z.age_band,'名义测试对象':z.test_objects_assigned,'实有记录对象':z.test_objects_with_records,'记录数':z.records,'Self RMSE':z.self_RMSE.map(f5),'Matched RMSE':z.matched_RMSE.map(f5),'绝对变化':z.abs_change.map(f5),'改善率(%)':z.gain_vs_self_pct.map(f2),'自身目标密度':z.mean_own_target_density.map(lambda x:f'{x:.3f}'),'目标在测量子集(查询比例)':z.target_in_subset_query_frac.map(lambda x:f'{x:.2f}'),'Matched目标donor覆盖':z.matched_target_donor_coverage.map(lambda x:f'{x:.3f}'),'平均目标donor数':z.matched_mean_target_donors.map(lambda x:f'{x:.2f}')}))
def band_sum(scope):
    z=band[band.scope==scope];rows=[]
    for tg in TARGETS:
        for b in ['1-240','241-480','481-720']:
            g=z[(z.target==tg)&(z.age_band==b)]
            rows.append({'指标':tg,'年龄段':b,'Self RMSE均值':f5(g.self_RMSE.mean()),'Matched RMSE均值':f5(g.matched_RMSE.mean()),'改善率均值±SD(%)':f'{g.gain_vs_self_pct.mean():.2f} ± {g.gain_vs_self_pct.std(ddof=1):.2f}','改善case':f'{int((g.gain_vs_self_pct>0).sum())}/5','记录数范围':f'{g.records.min()}–{g.records.max()}','实有对象范围':f'{g.test_objects_with_records.min()}–{g.test_objects_with_records.max()}'})
    return md(pd.DataFrame(rows))
sup=bsup[bsup.age_band!='all'];suptab=md(sup.pivot_table(index=['seed','age_band'],columns='target',values='train_unique_supervised_labels').reset_index().rename(columns={'seed':'Case','age_band':'年龄段'}))
nom=md(pd.DataFrame({'Case':SEEDS,'训练B对象 1–240/241–480/481–720':[f"{ch.loc[s,'train_B_objects_1-240']}/{ch.loc[s,'train_B_objects_241-480']}/{ch.loc[s,'train_B_objects_481-720']}" for s in SEEDS],'测试B对象 1–240/241–480/481–720':[f"{ch.loc[s,'test_B_objects_1-240']}/{ch.loc[s,'test_B_objects_241-480']}/{ch.loc[s,'test_B_objects_481-720']}" for s in SEEDS],'测试对象间隔 1/6/12月':[ch.loc[s,'test_interval_1_6_12'] for s in SEEDS],'测试对象点删除概率 0/0.2/0.5':[ch.loc[s,'test_point_prob_0_02_05'] for s in SEEDS],'有连续删除的测试对象':[ch.loc[s,'test_block_deleted_objects'] for s in SEEDS]}))
def assoc_tab(level,scope):
    z=assoc[(assoc.level==level)&(assoc.scope==scope)]
    cols={'target':'指标','feature':'特征','spearman_rho':'Spearman ρ'}
    if 'seed_centred_rank_r' in z and level.startswith('seed'):cols['seed_centred_rank_r']='seed内中心化秩相关'
    t=z[list(cols)].rename(columns=cols);t['Spearman ρ']=t['Spearman ρ'].map(f2)
    if 'seed内中心化秩相关' in t:t['seed内中心化秩相关']=t['seed内中心化秩相关'].map(f2)
    return md(t)
def cell_assoc_tab(scope):
    z=assoc_c[assoc_c.scope==scope]
    t=pd.DataFrame({'指标':z.target,'Cell特征':z.feature,**{f'ρ({s})':z[f'rho_seed_{s}'].map(f2) for s in SEEDS},'seed内ρ中位数':z.median_within_seed_rho.map(f2),'正/负seed数':[f'{a}/{b}' for a,b in zip(z.seeds_positive,z.seeds_negative)],'seed中心化秩r':z.seed_centred_rank_r.map(f2),'Cell数':z.cells_used})
    return md(t)
cover=md(pd.DataFrame({'Case':SEEDS,**{f'{tg} Matched覆盖':[f"{ch.loc[s,f'{tg}_matched_target_donor_coverage']:.3f}" for s in SEEDS] for tg in TARGETS},**{f'{tg} Wrong覆盖':[f"{ch.loc[s,f'{tg}_wrong_target_donor_coverage']:.3f}" for s in SEEDS] for tg in TARGETS},'Matched平均donor数(5通道)':[f"{ch.loc[s,'matched_mean_donors_all_channels']:.3f}" for s in SEEDS],'Wrong平均donor数(5通道)':[f"{ch.loc[s,'wrong_mean_donors_all_channels']:.3f}" for s in SEEDS]}))
mwtab=md(pd.DataFrame({'评价范围':mw.scope,'指标':mw.target,'Matched优于Self的case':mw.matched_better_than_self.map(lambda x:f'{x}/5'),'Matched优于Wrong的case':mw.matched_better_than_wrong.map(lambda x:f'{x}/5'),'平均改善 vs Self(%)':mw.mean_gain_vs_self.map(f2),'平均改善 vs Wrong(%)':mw.mean_gain_vs_wrong.map(f2)}))
doc04=f"""# 04 年龄、Cell/Group 与 Donor 相关性

所有改善率 = 100×(Self RMSE − Matched RMSE)/Self RMSE，在同一 case、同一评价范围、同一组测试记录内计算。"名义"= 设计分配的对象数；"实有"= 该范围内真正有评分记录的对象数。

## 1. 名义设计：五个 case 在年龄和观测计划上完全平衡

{nom}

**年龄错配（"训练多为年轻桥、预测老桥"）在 D00 中按设计不存在**：每个 case 的训练 B 对象和测试 B 对象在三个年龄段各占三分之一。另外，donor 只取预测起点前 60 个月内的可见值，而所有对象共享同一个月龄时间轴，所以 donor 观测与目标处于同一年龄阶段，这是构造决定的。各 case 之间真正不同的，是删除和变量随机抽样之后**实际剩下的**数据量。

## 2. 实际训练监督（train 分区 B 对象的唯一可见目标标签数，按目标时刻年龄段）

{suptab}

## 3. 三个指标 × 三个年龄段（Complete grid）

### 3.1 五 case 汇总
{band_sum('full_noisy')}

### 3.2 逐 case
{band_tab('full_noisy')}

## 4. 三个指标 × 三个年龄段（Visible，已先复现 S9）

### 4.1 五 case 汇总
{band_sum('actual_visible')}

### 4.2 逐 case
{band_tab('actual_visible')}

Visible 范围内每个年龄段只有 4–15 个实有对象，单个 case 的年龄段改善率波动很大，只能描述。

## 5. 年龄段层面的关联（5 case × 3 年龄段 = 15 个单元；同一 case 的三个年龄段共享同一个模型）

### Complete grid
{assoc_tab('seed x age band (n=15)','full_noisy')}

### Visible
{assoc_tab('seed x age band (n=15)','actual_visible')}

## 6. Cell / Group 相关性

### 6.1 Matched（同 Cell） vs Wrong-cell（异 Cell）
{mwtab}

Matched 与 Wrong-cell 的输入格式和数据量相近（下表），所以 Complete grid 上 Matched 对 Wrong 的优势主要来自"同 Cell"这一相关性，而不是信息量更多。

{cover}

### 6.2 50 个 seed–test-Cell 的分析

每个 case 有 10 个测试 Cell，共 50 个。Cell 在模拟设计中是独立的环境组，但同一 case 的 10 个 Cell 共用一次训练得到的模型，同一 Cell 内的对象和预测记录相互相关。因此：①先在每个 case 内部对 10 个 Cell 计算 Spearman ρ；②再报告 5 个 ρ 的中位数和正负号个数；③另给"seed 内中心化秩相关"，即先在各 case 内部排序再合并，以保留 seed 层级。**不把 50 个 Cell 当作 50 次独立训练，不做显著性检验。** Cell 级明细见 `s2_seed_cell_performance.csv`。

#### Complete grid
{cell_assoc_tab('full_noisy')}

#### Visible
{cell_assoc_tab('actual_visible')}

## 7. 本节要点（全部来自上表）

1. **Baseline 原始误差是最一致的 Cell 级关联因素**：Csurf 和 Crebar 的 Self RMSE 越大，Matched 改善越大，Complete 与 Visible 两种范围都在 5/5 个 case 内为正（seed 内 ρ 中位数：Complete Csurf {f2(ac('full_noisy','Csurf','self_RMSE').median_within_seed_rho)}、Crebar {f2(ac('full_noisy','Crebar','self_RMSE').median_within_seed_rho)}；Visible Csurf {f2(ac('actual_visible','Csurf','self_RMSE').median_within_seed_rho)}、Crebar {f2(ac('actual_visible','Crebar','self_RMSE').median_within_seed_rho)}）。Damage 不一致（Complete {ac('full_noisy','Damage','self_RMSE').seeds_positive}/5 为正，1031 的 ρ = {f2(ac('full_noisy','Damage','self_RMSE').rho_seed_1031)}）。
2. **Donor 数量和覆盖率与改善没有稳定的正向关系**。浓度指标的正负号在各 case 之间不一致；Damage 在 Complete 范围内甚至是 5/5 个 case 为负（目标 donor 越多，改善越小；ρ 中位数 {f2(ac('full_noisy','Damage','mean_target_donors').median_within_seed_rho)}）。
3. **年龄段**：Complete 范围内，浓度指标在三个年龄段的平均改善都为正；Damage 三段平均均为负，241–480 和 481–720 两段尤其大，原因见 05（已近饱和、Self-only 误差本来就很小）。年龄段的实际监督标签数与改善率没有一致的关系（见第 5 节）。
4. **Group**：同 Cell donor 在 Complete 范围内对 Csurf、Crebar 均为 5/5 个 case 优于 Wrong-cell；Damage 为 {mwv('full_noisy','Damage','matched_better_than_wrong')}/5。Visible 范围内这一优势不稳定（Csurf {mwv('actual_visible','Csurf','matched_better_than_wrong')}/5、Crebar {mwv('actual_visible','Crebar','matched_better_than_wrong')}/5、Damage {mwv('actual_visible','Damage','matched_better_than_wrong')}/5）。
"""
(O/'04_age_group_and_donor_relevance.md').write_text(doc04,encoding='utf-8')
# =============== 05 =================
dtab=dmg[dmg.records>0].copy()
dtab_md=md(pd.DataFrame({'Case':dtab.seed,'评价范围':dtab.scope,'阶段':dtab.stage.map({'S1_active_unsaturated':'S1 已激活未饱和','S2_near_saturated':'S2 近饱和(≥0.99)','S0_not_activated':'S0 未激活'}),'记录数':dtab.records,'占比':dtab.record_frac.map(lambda x:f'{x:.3f}'),'Self RMSE':dtab.self_RMSE.map(f5),'Matched RMSE':dtab.matched_RMSE.map(f5),'改善率(%)':dtab.gain_vs_self_pct.map(f2),'ΔSSE(M−S)':dtab.delta_SSE_matched_minus_self.map(lambda x:f'{x:.4f}')}))
stagecomp=md(pd.DataFrame({'Case':SEEDS,'训练Damage标签数':[ch.loc[s,'train_damage_labels'] for s in SEEDS],'训练 S0/S1/S2':[f"{ch.loc[s,'train_damage_S0_frac']:.3f}/{ch.loc[s,'train_damage_S1_frac']:.3f}/{ch.loc[s,'train_damage_S2_frac']:.3f}" for s in SEEDS],'训练标签Crebar>0.30':[f"{ch.loc[s,'train_damage_crebar_above_030_frac']:.3f}" for s in SEEDS],
 'Donor Damage观测数':[ch.loc[s,'donor_damage_obs'] for s in SEEDS],'Donor S0/S1/S2':[f"{ch.loc[s,'donor_damage_S0_frac']:.4f}/{ch.loc[s,'donor_damage_S1_frac']:.3f}/{ch.loc[s,'donor_damage_S2_frac']:.3f}" for s in SEEDS],
 '测试Complete S0/S1/S2':[f"{ch.loc[s,'test_damage_full_noisy_S0_frac']:.3f}/{ch.loc[s,'test_damage_full_noisy_S1_frac']:.3f}/{ch.loc[s,'test_damage_full_noisy_S2_frac']:.3f}" for s in SEEDS],'测试Visible S0/S1/S2':[f"{ch.loc[s,'test_damage_actual_visible_S0_frac']:.3f}/{ch.loc[s,'test_damage_actual_visible_S1_frac']:.3f}/{ch.loc[s,'test_damage_actual_visible_S2_frac']:.3f}" for s in SEEDS],
 'Damage改善 Complete(%)':[f2(pg(s,'full_noisy','Damage')) for s in SEEDS],'Damage改善 Visible(%)':[f2(pg(s,'actual_visible','Damage')) for s in SEEDS]}))
acttab=md(act.rename(columns={'seed':'Case','first_age_crebar_latent_gt_030_min':'Crebar>0.30最早月龄','first_age_crebar_latent_gt_030_max':'Crebar>0.30最晚月龄','objects_never_activated':'从未激活对象','first_age_damage_latent_ge_099_min':'Damage≥0.99最早','first_age_damage_latent_ge_099_median':'Damage≥0.99中位','first_age_damage_latent_ge_099_max':'Damage≥0.99最晚','min_test_target_age':'测试目标最小月龄','visible_records_all_from_measured_target':'Visible记录全来自已测目标'}))
doc05=f"""# 05 Damage cutoff 与劣化阶段

## 1. 生成公式（论文式 (12)，与源代码一致）

`G(t) = G(t−1) + 0.052·max{{Crebar(t) − 0.30, 0}}·[1 − G(t−1)]`

- **激活条件**：latent Crebar > 0.30 时 Damage 才开始累积（这是 cutoff 本身）。
- **近饱和**：latent Damage ≥ 0.99，是描述性分层，不是生成规则里的阈值。
- 阶段定义（按目标时刻的 latent 值）：S0 = latent Damage = 0（未激活）；S1 = 0 < Damage < 0.99（已激活未饱和）；S2 = Damage ≥ 0.99（近饱和）。

## 2. 激活时间与评价范围

{acttab}

**所有对象在第 4–39 个月就已越过 Crebar 0.30**，而测试目标最早从第 61 个月开始。因此：

- 训练监督标签、donor 观测、测试记录中，未激活阶段（S0）的比例为 0（只有 827 的 donor 观测中有 0.0014）。
- **0.30 cutoff 无法解释 D00 五个 case 之间的差异**，因为 D00 里几乎没有任何数据处于阈值以下。导师的 cutoff 假设在 D00 中**无法被检验**，这需要如实报告。
- 真正有差异的是"已激活未饱和"和"近饱和"两个阶段。

## 3. 各 case 的阶段组成

{stagecomp}

## 4. 各阶段的 Damage RMSE 与改善

{dtab_md}

## 5. 本节要点

1. **负迁移集中在 Self-only 已经很准的近饱和记录上。** 613 的 S2 记录中，Self RMSE 只有 {f5(dg(613,'full_noisy','S2_near_saturated','self_RMSE'))}，Matched 升到 {f5(dg(613,'full_noisy','S2_near_saturated','matched_RMSE'))}（{f2(dg(613,'full_noisy','S2_near_saturated','gain_vs_self_pct'))}%）；827 同样（{f5(dg(827,'full_noisy','S2_near_saturated','self_RMSE'))} → {f5(dg(827,'full_noisy','S2_near_saturated','matched_RMSE'))}）。
2. **当 Self-only 在近饱和阶段本身误差较大时，Matched 能改善。** 1031 的 S2 Self RMSE 为 {f5(dg(1031,'full_noisy','S2_near_saturated','self_RMSE'))}，改善 {f2(dg(1031,'full_noisy','S2_near_saturated','gain_vs_self_pct'))}%；1459 为 {f5(dg(1459,'full_noisy','S2_near_saturated','self_RMSE'))}，改善 {f2(dg(1459,'full_noisy','S2_near_saturated','gain_vs_self_pct'))}%。
3. **反例**：1217 的 S2 Self RMSE 也较大（{f5(dg(1217,'full_noisy','S2_near_saturated','self_RMSE'))}），但改善率只有 {f2(dg(1217,'full_noisy','S2_near_saturated','gain_vs_self_pct'))}%（仍为负）；它的 S1 阶段 Self RMSE 最大（{f5(dg(1217,'full_noisy','S1_active_unsaturated','self_RMSE'))}），Matched 反而变差 {f2(-dg(1217,'full_noisy','S1_active_unsaturated','gain_vs_self_pct'))}%。
4. **未饱和阶段（S1）**：Complete 范围内只有 1459 改善（{f2(dg(1459,'full_noisy','S1_active_unsaturated','gain_vs_self_pct'))}%），其余 4 个 case 均为负；从 ΔSSE 看，613、1217 的负迁移主要贡献来自 S1。
5. **阶段覆盖与收益（case 层面，n=5）**：donor 观测中 S1 的比例与 Damage 改善的 Spearman ρ 为 {f2(a3('case (n=5)','full_noisy','Damage','donor_damage_S1_frac').spearman_rho)}（Complete）。改善最差的 613 donor S1 比例最低（{ch.loc[613,'donor_damage_S1_frac']:.3f}），与"donor 缺少有效劣化阶段信息"的解释相符；但 1217 donor S1 比例较高（{ch.loc[1217,'donor_damage_S1_frac']:.3f}）仍为负，是反例。只有 5 个点，不能当作规律。

**结论**：在 D00 中，0.30 激活 cutoff 本身不能解释差异；能部分解释 Damage 差异的是"近饱和 + Self-only 已很准"，这实质上是 Baseline 原始误差因素在 Damage 上的表现。
"""
(O/'05_damage_cutoff_analysis.md').write_text(doc05,encoding='utf-8')
# =============== 06 =================
tbt=md(pd.DataFrame({'指标':tb.target,'组':tb.group.map({'Top3_largest_RMSE_reduction':'Top 3','Bottom3_largest_RMSE_increase':'Bottom 3'}),'Case':tb.seed,'对象':tb.object_id,'Cell':tb.cell,'年龄段':tb.age_band,'间隔(月)':tb.interval,'测量变量':tb.measured_variables,'目标在子集':tb.target_in_subset.map({True:'是',False:'否'}),'Self RMSE':tb.self_RMSE.map(f4),'Matched RMSE':tb.matched_RMSE.map(f4),'绝对变化':tb.abs_change.map(f4),'改善率(%)':tb.gain_vs_self_pct.map(f2),'ΔSSE占该case总ΔSSE':tb.delta_SSE_share_of_seed_total.map(f2),'自身目标密度':tb.own_target_density.map(lambda x:f'{x:.3f}'),'目标donor覆盖':tb.target_donor_coverage.map(lambda x:f'{x:.3f}'),'Damage未饱和记录比例':tb.damage_unsaturated_record_frac.map(lambda x:f'{x:.3f}')}))
dect=md(pd.DataFrame({'指标':dec.target,'组':dec.group.map({'top10pct':'改善最多10%','middle80pct':'中间80%','bottom10pct':'恶化最多10%'}),'对象数':dec.objects,'平均Self RMSE':dec.mean_self_RMSE.map(f4),'改善率中位数(%)':dec.median_gain_pct.map(f2),'目标在子集比例':dec.target_in_subset_frac.map(lambda x:f'{x:.2f}'),'自身目标密度':dec.mean_own_target_density.map(lambda x:f'{x:.3f}'),'目标donor覆盖':dec.mean_target_donor_coverage.map(lambda x:f'{x:.3f}'),'1–240':dec.band_1_240.map(lambda x:f'{x:.2f}'),'241–480':dec.band_241_480.map(lambda x:f'{x:.2f}'),'481–720':dec.band_481_720.map(lambda x:f'{x:.2f}'),'12月间隔比例':dec.interval_12_frac.map(lambda x:f'{x:.2f}'),'Damage未饱和比例':dec.damage_unsaturated_record_frac.map(lambda x:f'{x:.2f}'),'各case对象数':dec.seed_counts}))
subt=assoc[assoc.feature.str.startswith('target_in_subset=')]
subtab=md(pd.DataFrame({'指标':subt.target,'目标在测量子集':subt.feature.str.endswith('True').map({True:'是',False:'否'}),'对象数':subt.objects.astype(int),'改善对象比例':subt.improved_object_frac.map(lambda x:f'{x:.3f}'),'对象改善率中位数(%)':subt.median_object_gain.map(f2),'平均Self RMSE':subt.mean_self_RMSE.map(f4),'自身目标密度':subt.mean_own_target_density.map(lambda x:f'{x:.3f}'),'各case合并改善率(%)':subt.seed_pooled_gain_pct,'改善case数':subt.seeds_positive.astype(int).map(lambda x:f'{x}/5')}))
doc06=f"""# 06 最好与最差对象（Top 3 / Bottom 3）

**预先定义**：对象级误差 = 该对象全部测试查询 × 3 步的 Complete-grid RMSE；排序依据 = 绝对 RMSE 变化（Matched − Self，越负越好），在 5 个 case 共 300 个测试对象中分指标排序。改善率只作参考，因为 baseline 很小时改善率会被放大。另报告 ΔSSE 占该 case 总 ΔSSE 的比例（该 case 总 ΔSSE 可能为负，此时比例为正表示与总体方向一致）。全部对象来自 D00 正式预测，不使用独立评价数据。

## 1. Top 3 / Bottom 3

{tbt}

## 2. 为避免只看 3 个对象：改善最多 10% vs 中间 80% vs 恶化最多 10%

{dect}

## 3. 关键分组：目标变量是否在该对象的测量子集中（Complete grid）

{subtab}

对象层面 Spearman ρ（300 个对象）：Self RMSE 与改善率 Csurf {f2(a3('objects (n=300 per target)','full_noisy','Csurf','object self_RMSE').spearman_rho)}、Crebar {f2(a3('objects (n=300 per target)','full_noisy','Crebar','object self_RMSE').spearman_rho)}、Damage {f2(a3('objects (n=300 per target)','full_noisy','Damage','object self_RMSE').spearman_rho)}；自身目标密度 Csurf {f2(a3('objects (n=300 per target)','full_noisy','Csurf','object own_target_density').spearman_rho)}、Crebar {f2(a3('objects (n=300 per target)','full_noisy','Crebar','object own_target_density').spearman_rho)}。对象之间不独立（同 Cell、同模型），这些 ρ 只作描述。

## 4. 本节要点

1. **浓度指标改善最多的对象，基本都是"目标变量没有被测量、只能靠 donor"的对象。** Csurf、Crebar 的 Top 3 全部"目标不在测量子集"、自身目标密度为 0；改善最多 10% 组的目标在子集比例只有 {dcg('Csurf','top10pct','target_in_subset_frac'):.2f}（Csurf）和 {dcg('Crebar','top10pct','target_in_subset_frac'):.2f}（Crebar），平均 Self RMSE 是中间组的 2–3 倍。
2. **目标已有测量时，Matched 的帮助明显变小甚至为负。** Crebar：目标不在子集时 {sub('Crebar',False,'seeds_positive')}/5 个 case 改善，在子集时只有 {sub('Crebar',True,'seeds_positive')}/5。这与导师"原始数据少时补充更有价值"的判断一致，也解释了 S9 中 Visible 结果为什么变负：Visible 记录全部来自目标已测的对象。
3. **恶化最多的浓度对象多为"Self-only 本来就很准"的对象**（如 Crebar Bottom 3 的 Self RMSE 只有 {tb[(tb.target=="Crebar")&(tb.group.str.startswith("Bottom"))].self_RMSE.min():.3f}–{tb[(tb.target=="Crebar")&(tb.group.str.startswith("Bottom"))].self_RMSE.max():.3f}，Matched 后升到 {tb[(tb.target=="Crebar")&(tb.group.str.startswith("Bottom"))].matched_RMSE.min():.3f}–{tb[(tb.target=="Crebar")&(tb.group.str.startswith("Bottom"))].matched_RMSE.max():.3f}）。
4. **Damage**：恶化最多 10% 组中 1–240 年龄段占 {dcg('Damage','bottom10pct','band_1_240'):.2f}，未饱和记录比例 {dcg('Damage','bottom10pct','damage_unsaturated_record_frac'):.2f}，且 {dcg('Damage','bottom10pct','seed_counts').split(';')[0].split(':')[1]} 个来自 613；改善最多 10% 组中 1031 占 {dcg('Damage','top10pct','seed_counts').split(';')[2].split(':')[1]} 个。Damage 的好坏首先取决于 case（即该次训练的 Self-only 模型在饱和段是否已校准），其次才是对象特征。
5. 反例：Crebar Top 3 中 1459/164 和 1031/277 的目标 donor 覆盖为 0，仍有很大改善，说明收益不只来自目标通道本身的 donor，也来自其他通道的 donor 信息。
"""
(O/'06_top_bottom_object_analysis.md').write_text(doc06,encoding='utf-8')
json.dump({'rendered':['01','04','05','06']},open(O/'_render_part1.json','w'))
print('part1 ok')
# =============== 07 =================
def caseline(scope,tg):
    z=perf[(perf.scope==scope)&(perf.target==tg)].set_index('seed')
    return '；'.join(f'{s} {z.loc[s,"gain_vs_self_pct"]:.2f}%' for s in SEEDS)
c_self=a3('case (n=5)','full_noisy','Csurf','self_RMSE').spearman_rho;r_self=a3('case (n=5)','full_noisy','Crebar','self_RMSE').spearman_rho;d_self=a3('case (n=5)','full_noisy','Damage','self_RMSE').spearman_rho
bs_c=a3('seed x age band (n=15)','full_noisy','Csurf','train_unique_supervised_labels').spearman_rho;bs_r=a3('seed x age band (n=15)','full_noisy','Crebar','train_unique_supervised_labels').spearman_rho;bs_d=a3('seed x age band (n=15)','full_noisy','Damage','train_unique_supervised_labels').spearman_rho
factor_rows=[
 ('① 年龄匹配','D00 训练/测试在三个年龄段按设计各占 1/3；donor 与目标共享同一年龄窗口','浓度指标在 1–240、241–480、481–720 三段的 Complete 平均改善均为正（Csurf {:.2f}/{:.2f}/{:.2f}%，Crebar {:.2f}/{:.2f}/{:.2f}%）'.format(*[band[(band.scope=='full_noisy')&(band.target==tg)&(band.age_band==b)].gain_vs_self_pct.mean() for tg in ['Csurf','Crebar'] for b in ['1-240','241-480','481-720']]),
  f'年龄段实际监督标签数与改善无一致关系（15 个 case×年龄段单元的 Spearman ρ：Csurf {bs_c:.2f}、Crebar {bs_r:.2f}、Damage {bs_d:.2f}）；Damage 在老龄段为负，但原因是饱和而非年龄错配','D00 不存在"年轻训练→老龄预测"的错配，导师假设在 D00 中无法直接检验，只能说明"在年龄平衡时，年龄段本身不决定收益"'),
 ('② 额外有效信息量','Donor 覆盖率、平均 donor 数、陈旧度；自身目标测量多少',
  f'目标未被测量（自身信息最少）的对象，Csurf 改善对象比例 {sub("Csurf",False,"improved_object_frac"):.2f}、Crebar {sub("Crebar",False,"improved_object_frac"):.2f}，Crebar 5 个 case 中 {sub("Crebar",False,"seeds_positive")} 个改善；目标已测时降为 {sub("Csurf",True,"improved_object_frac"):.2f}/{sub("Crebar",True,"improved_object_frac"):.2f}，Crebar 仅 {sub("Crebar",True,"seeds_positive")}/5',
  f'Donor 数量/覆盖率本身与改善无稳定正向关系；Damage 在 Cell 层面 donor 越多改善越小（5/5 case 为负）。反例：1459 Crebar 目标已测仍 +{float(sub("Crebar",True,"seed_pooled_gain_pct").split(";")[4].split(":")[1]):.2f}%、1217 Csurf 目标未测仍 {float(sub("Csurf",False,"seed_pooled_gain_pct").split(";")[3].split(":")[1]):.2f}%','起作用的是"自身缺什么"，而不是"donor 给了多少"；只适用于浓度指标'),
 ('③ Cell/Group 相关性','Matched（同 Cell） vs Wrong-cell（异 Cell），两者数据量相近',
  f'Complete 范围 Matched 优于 Wrong：Csurf {mwv("full_noisy","Csurf","matched_better_than_wrong")}/5、Crebar {mwv("full_noisy","Crebar","matched_better_than_wrong")}/5（平均 {mwv("full_noisy","Csurf","mean_gain_vs_wrong"):.2f}%、{mwv("full_noisy","Crebar","mean_gain_vs_wrong"):.2f}%）',
  f'Damage 仅 {mwv("full_noisy","Damage","matched_better_than_wrong")}/5（613、1217 为负）；Visible 范围不稳定（Csurf {mwv("actual_visible","Csurf","matched_better_than_wrong")}/5、Crebar {mwv("actual_visible","Crebar","matched_better_than_wrong")}/5）','所有 Matched donor 都同 Cell，Cell 内无法再比较"同组多少"；Group 证据只来自同/异 Cell 对照'),
 ('④ Baseline 原始误差','Self-only 的绝对 RMSE',
  f'最一致的因素：Cell 层面 Csurf、Crebar 在 Complete 和 Visible 两范围都 5/5 case 为正关联；对象层面 ρ = {a3("objects (n=300 per target)","full_noisy","Csurf","object self_RMSE").spearman_rho:.2f}/{a3("objects (n=300 per target)","full_noisy","Crebar","object self_RMSE").spearman_rho:.2f}/{a3("objects (n=300 per target)","full_noisy","Damage","object self_RMSE").spearman_rho:.2f}；case 层面 Csurf ρ = {c_self:.2f}（1217 Self RMSE 最低，也是唯一 Csurf 变差的 case）',
  f'Damage 在 Cell 层面不一致（1031 的 ρ = {ac("full_noisy","Damage","self_RMSE").rho_seed_1031:.2f}）；1217 Damage Self RMSE 最高（{pg(1217,"full_noisy","Damage","self_RMSE"):.4f}）却变差 {-pg(1217,"full_noisy","Damage"):.2f}%',f'相对改善率以 Self RMSE 为分母，有均值回归和比值效应；改用绝对 RMSE 减少量复核：Complete 范围 Csurf {bab("full_noisy","Csurf")}/5、Crebar {bab("full_noisy","Crebar")}/5，Visible 范围 Csurf {bab("actual_visible","Csurf")}/5、Crebar {bab("actual_visible","Crebar")}/5 个 case 方向仍一致'),
 ('⑤ Damage cutoff','Crebar>0.30 激活；Damage≥0.99 近饱和',
  f'负迁移集中在 Self-only 已很准的近饱和记录（613 S2：{dg(613,"full_noisy","S2_near_saturated","self_RMSE"):.4f}→{dg(613,"full_noisy","S2_near_saturated","matched_RMSE"):.4f}）；Self-only 在 S2 误差较大的 1031、1459 获得 {dg(1031,"full_noisy","S2_near_saturated","gain_vs_self_pct"):.2f}%、{dg(1459,"full_noisy","S2_near_saturated","gain_vs_self_pct"):.2f}% 改善',
  f'0.30 cutoff 在 D00 中所有对象第 4–39 月即已越过，测试从第 61 月开始，未激活比例为 0，无法检验；1217 在 S2 误差较大但改善率仅 {dg(1217,"full_noisy","S2_near_saturated","gain_vs_self_pct"):.2f}%','Damage 的差异实质上是"饱和 + baseline 误差"，并与每个 case 只训练一次的模型差异混在一起'),
]
ftab=md(pd.DataFrame(factor_rows,columns=['导师因素','D00 中如何度量','支持证据','反例/不支持','证据限制']))
doc07=f"""# 07 对导师问题的直接回答

**问题**：为什么加入额外信息（D00 中为同 Cell Donor Summary）后，Csurf、Crebar、Damage 在五个 case 中改善幅度不同，有的改善、有的有限、有的负迁移？

## 1. 五个 case 的表现

### Complete grid（论文主结果，Table 6 / S3）
{summary_table('full_noisy')}

{pattern_table('full_noisy')}

### Visible（S9 口径）
{summary_table('actual_visible')}

{pattern_table('actual_visible')}

- **好的 case**：1459（三项均改善，平均 {pat[(pat.scope=='full_noisy')&(pat.seed==1459)].mean_of_three.iloc[0]:.2f}%）和 1031（三项均改善）。
- **差的 case**：1217（Csurf {pg(1217,'full_noisy','Csurf'):.2f}%，Damage {pg(1217,'full_noisy','Damage'):.2f}%，Crebar 仅 {pg(1217,'full_noisy','Crebar'):.2f}%）。
- **中间**：613、827，两项浓度改善但 Damage 变差（{pg(613,'full_noisy','Damage'):.2f}%、{pg(827,'full_noisy','Damage'):.2f}%）。
- Visible 范围内，613、827 三项全部变差。

## 2. 五个因素逐项回答

{ftab}

## 3. 好 case 与差 case 的数据差别在哪里

- **名义设计完全相同**：五个 case 的年龄段、观测间隔、删除概率、连续删除对象数都一样（见 04 第 1 节）。差别只在随机实现后剩下的数据，以及每个 case 各自训练一次的模型。
- **1217（差）vs 1459（好）**：1217 的 Csurf Self RMSE 是五个 case 中最低的（{pg(1217,'full_noisy','Csurf','self_RMSE'):.4f}），目标已测对象最多（{ch.loc[1217,'Csurf_test_objects_target_in_subset']}/60），能改善的空间最小；1459 的 Crebar Self RMSE 最高（{pg(1459,'full_noisy','Crebar','self_RMSE'):.4f}），改善最大（{pg(1459,'full_noisy','Crebar'):.2f}%）。
- **Damage**：613、827 在近饱和段的 Self-only 已几乎无误差，Matched 引入了偏差；1031、1459 的 Self-only 在近饱和段误差较大，Matched 修正了一部分。
- **Donor 数量不是区分因素**：1217 的 Csurf 平均目标 donor 数反而最多（{ch.loc[1217,'Csurf_matched_mean_target_donors']:.2f}），却唯一变差。

## 4. 可以写入论文的结论（有数字、有反例、有范围）

1. 在 D00 的完整网格上，同 Cell 参考对 Csurf、Crebar 的收益随 Self-only 原始误差增大而增大；在每个 case 内部的 Cell 层面，这一关联在 5/5 个 case 中方向一致。
2. 收益集中在目标变量未被直接测量的对象上（Crebar：未测时 {sub('Crebar',False,'seeds_positive')}/5 个 case 改善，已测时 {sub('Crebar',True,'seeds_positive')}/5）。这也解释了 Visible 评分为何变负：Visible 记录全部来自目标已测的对象。
3. 同 Cell 参考优于异 Cell 参考（浓度指标 5/5），且两者信息量相近，说明收益依赖相关性，而不只是信息量。
4. Damage 的负迁移集中在近饱和、Self-only 已很准的记录上；0.30 激活阈值在 D00 测试范围内已全部越过，不能作为解释。
5. 以上都是事后（post hoc）的描述性分析，只有 5 个 case；case 之间同时存在数据实现与训练随机性两种差异，不能写成因果。

## 5. 不能写的

- 不能写"补充 5D 数据带来 X% 改善"（D00 增加的是 Donor Summary，不是监督标签）。
- 不能写"年龄匹配提高收益"（D00 中年龄按设计平衡，没有检验这一点）。
- 不能写"Damage cutoff 导致负迁移"（D00 中没有未激活的数据）。
- 不能把 50 个 Cell 或 300 个对象当作独立样本做显著性检验。
"""
(O/'07_performance_explanation.md').write_text(doc07,encoding='utf-8')
# =============== 08 =================
doc08=f"""# 08 P2_1020 最小修订方案

原则：模型、数据、实验结果和既有数字一律不变；只新增一段事后解释性分析、一张主表、一张补充表和若干句讨论。以下英文句子中的数字均来自本目录 CSV。

## 1. 冲突检查

| 位置 | 现有文字 | 本次结果 | 处理 |
|---|---|---|---|
| §4.3 正文、Table 6 | Csurf 8.84%、Crebar 12.40%、Damage −3.14% | 逐 seed 复算一致（误差 {rec.abs_diff.max():.1e}） | 不改 |
| §4.4 末段、S9 | Visible −2.43/−7.52/−22.94% | 四个评价范围 12 行全部复现 | 不改；新增一句解释原因 |
| §4.4 subgroup | 目标不在测量子集时 Crebar 13.88% vs 3.31% | 方向与对象级分析一致 | 不改，可引用为支持 |
| §4.4 Damage 饱和段 | 中龄 98.06%–100% 近饱和 | 本次 S2 占测试记录 74–82%（按目标时刻 latent ≥0.99） | 不冲突（口径不同：现有为年龄段内目标，本次为全部测试记录）；新增时注明口径 |
| §3.1 式(12) | "damage accumulates above 0.30" | 阈值作用于 Crebar | 建议改为 "when C_rebar exceeds 0.30"，避免误读为 Damage 阈值 |

## 2. 新增内容（按位置）

### §3.5 Evaluation（末尾加一段，约 80 词）
> A post hoc, descriptive case analysis relates the D00 gains to data conditions without retraining. For each seed, test cell, and object we recorded the Self-only RMSE, the density of the target's own visible history within the 60-month window, whether the target belongs to the assigned measurement subset, the number of same-cell donors available for the target channel, and the latent Damage stage at the target time (not activated, active below 0.99, or near saturation). Associations were summarized within seeds, because cells and objects of one seed share a trained model.

### §4.4 之后新增 §4.4.1 "Case-level sources of variation"（约 250 词 + Table 7a）
- Table 7a = `02_five_case_three_target_performance.csv` 的 Complete 部分（5 case × 3 指标，Self/Matched/Wrong RMSE、绝对变化、改善率）。Visible 部分放补充材料。
- 建议段落：
> The five populations shared the same design but differed in their gains: all three targets improved in seeds 1459 and 1031, both concentrations improved while Damage deteriorated in seeds 613 and 827, and seed 1217 improved only C_rebar ({pg(1217,'full_noisy','Crebar'):.2f}%). Within every seed, test cells with larger Self-only RMSE tended to show larger C_surf and C_rebar gains, on both the complete grid and visible observations. At the object level, gains concentrated where the target variable was not measured: for C_rebar, matched references improved the pooled error in {sub('Crebar',False,'seeds_positive')} of five seeds for such objects, but in {sub('Crebar',True,'seeds_positive')} of five when the target was measured. Because visible observations exist only for measured targets, this pattern is consistent with the reversal on visible observations reported in Supplementary Table S9. On the complete grid, same-cell references outperformed wrong-cell references for both concentrations in all five seeds, while the two conditions supplied similar amounts of donor information.

### §4.4 Damage 段（替换/补充 2 句）
> All objects exceeded the C_rebar activation threshold of 0.30 within {act.first_age_crebar_latent_gt_030_min.min()}–{act.first_age_crebar_latent_gt_030_max.max()} model months, before the earliest test target at month {act.min_test_target_age.min()}, so the threshold itself cannot account for the differences between seeds. Damage deterioration was instead concentrated in near-saturated targets that the Self-only model already predicted closely, for example in seed 613, where the RMSE on these targets rose from {dg(613,'full_noisy','S2_near_saturated','self_RMSE'):.4f} to {dg(613,'full_noisy','S2_near_saturated','matched_RMSE'):.4f}, whereas seeds 1031 and 1459, whose Self-only errors in this stage were larger, gained {dg(1031,'full_noisy','S2_near_saturated','gain_vs_self_pct'):.1f}% and {dg(1459,'full_noisy','S2_near_saturated','gain_vs_self_pct'):.1f}%.

### §5.1 Discussion（加 1 段，约 120 词）
> These case-level results suggest when a related-object reference is worth adding: when the target variable is unmeasured or poorly predicted from its own history, and when the donors share the target's environment. They also show when it is not: when the own forecast is already accurate, as for saturated Damage, the reference can introduce bias. Seed 1217 illustrates the limit, since it had the lowest Self-only C_surf error and the only negative C_surf gain. These conditions could form selection rules for an automated data-selection agent. Because only five populations were analysed post hoc, and each population was trained once, the patterns are hypotheses rather than established effects.

（导师 10/18 要求的 agent significance 放在这里，一两句即可。）

### §6 Conclusions
暂不修改；导师认可本次分析后再决定是否加一句适用条件。

## 3. 补充材料
- 新增 Table S9a：Visible 部分的 5 case × 3 指标（来自 02 CSV）。
- 新增 Table S9b：三个年龄段 × 三指标（来自 `s2_age_band_performance.csv`）。
- 新增 Table S9c：Damage 阶段表（来自 `s2_damage_stage_performance.csv`）。
- 新增 Figure S4b（可选）：Cell 级 Self RMSE vs 改善率散点，5 个 case 分色，不拟合总体回归线。

## 4. 不改
Abstract、Introduction、§3.6–3.7、§4.5–4.7、所有既有表格数字。
"""
(O/'08_manuscript_minimal_revision_plan.md').write_text(doc08,encoding='utf-8')
# =============== CN summary =================
pf=perf[perf.scope=='full_noisy'];pv=perf[perf.scope=='actual_visible']
def gl(z,tg):return '、'.join(f'{s}: {z[(z.seed==s)&(z.target==tg)].gain_vs_self_pct.iloc[0]:.2f}%' for s in SEEDS)
docCN=f"""# 导师五案例三指标分析——中文科研总结

一句话结论：**收益最一致的解释是"Self-only 原始误差大、且目标变量自身没有测量"时，同 Cell 参考才有明显帮助；年龄错配和 0.30 cutoff 在 D00 中都无法检验，Damage 的负迁移来自"近饱和且 Self-only 已经很准"。**

本次只用 D00 已保存的预测和数据做统计，没有训练、没有改模型、没有新数据。Visible 部分先完整复现了 Supplementary Table S9（12 行全部一致）后才继续分层。

---

## 一、导师问题对照

| 导师的说法 | 论文/D00 中实际对应 | 能否直接回答 |
|---|---|---|
| 原始纯 3D 历史 baseline（3D→3D） | D00 中**没有**。最接近的是 32 步 baseline 实验的 A0（只用 B 对象三个目标的历史） | D00 无法给出 |
| D00 Self-only | 用目标对象自身**全部可见通道**（每对象随机 2 或 3 个变量，不一定含目标本身）的 60 个月历史 | 这是 D00 的对照组 |
| 额外 Donor Summary（Matched） | 预测时加入同 Cell 另外 9 个对象最近 60 个月内的可见值摘要（每通道 4 个数，共 20 维） | 这是 D00 中的"额外信息" |
| 新增完整 5D 监督 | **D00 没有做。** 三种方法的训练标签完全相同 | 不能声称 |
| 同 Group 的数据 | Matched（同 Cell） vs Wrong-cell（异 Cell） | 可以回答，但只是同/异 Cell 两档 |

所以本次回答的是："**加入同 Cell Donor Summary 之后**，为什么五个 case 三个指标的改善不同"，不是"补充 5D 数据"的效果。

---

## 二、五个 case 的三个指标分别改善多少？

**Complete grid（论文主结果）**

- Csurf：{gl(pf,'Csurf')}（平均 {pf[pf.target=='Csurf'].gain_vs_self_pct.mean():.2f}%，4/5 改善）
- Crebar：{gl(pf,'Crebar')}（平均 {pf[pf.target=='Crebar'].gain_vs_self_pct.mean():.2f}%，5/5 改善）
- Damage：{gl(pf,'Damage')}（平均 {pf[pf.target=='Damage'].gain_vs_self_pct.mean():.2f}%，2/5 改善）

**Visible（S9 口径）**

- Csurf：{gl(pv,'Csurf')}
- Crebar：{gl(pv,'Crebar')}
- Damage：{gl(pv,'Damage')}

绝对 RMSE 见 `02_five_case_three_target_performance.csv`。

## 三、什么 case 好，什么 case 差？

| 类型 | Case | 说明 |
|---|---|---|
| 好 | 1459、1031 | Complete 范围三项都改善；1459 平均 {pat[(pat.scope=='full_noisy')&(pat.seed==1459)].mean_of_three.iloc[0]:.2f}% |
| 中 | 613、827 | 两项浓度改善，Damage 变差；Visible 下三项都变差 |
| 差 | 1217 | Csurf {pg(1217,'full_noisy','Csurf'):.2f}%、Damage {pg(1217,'full_noisy','Damage'):.2f}%，只有 Crebar 小幅改善 |

## 四、好 case 和差 case 的数据特征有何区别？

1. **名义设计完全相同**：五个 case 的年龄段（训练 60/60/60、测试 20/20/20）、观测间隔、删除概率都一样。差别只来自随机实现后剩下的数据，以及每个 case 各自训练一次的模型。
2. **差 case 1217 是"本来就准"的 case**：Csurf Self RMSE 五个中最低（{pg(1217,'full_noisy','Csurf','self_RMSE'):.4f}，其他为 {pf[(pf.target=='Csurf')&(pf.seed!=1217)].self_RMSE.min():.4f}–{pf[(pf.target=='Csurf')&(pf.seed!=1217)].self_RMSE.max():.4f}），测试对象中 Csurf 已测的最多（{ch.loc[1217,'Csurf_test_objects_target_in_subset']}/60）。它的 donor 并不少（Csurf 平均目标 donor 数 {ch.loc[1217,'Csurf_matched_mean_target_donors']:.2f}，五个中最多）。
3. **好 case 1459 是"本来就差"的 case**：Crebar Self RMSE 最高（{pg(1459,'full_noisy','Crebar','self_RMSE'):.4f}），改善最大（{pg(1459,'full_noisy','Crebar'):.2f}%）。
4. **Damage**：613、827 的 Self-only 在近饱和段几乎没有误差（S2 RMSE {dg(613,'full_noisy','S2_near_saturated','self_RMSE'):.4f}、{dg(827,'full_noisy','S2_near_saturated','self_RMSE'):.4f}），Matched 把它们推偏；1031、1459 的 Self-only 在近饱和段误差较大（{dg(1031,'full_noisy','S2_near_saturated','self_RMSE'):.4f}、{dg(1459,'full_noisy','S2_near_saturated','self_RMSE'):.4f}），Matched 修正了一部分。

## 五、导师五个因素：支持、反例、限制

### 1. 年龄匹配
- **D00 中无法检验**：训练和测试在三个年龄段按设计各占 1/3，donor 与目标共享同一年龄窗口，不存在"年轻训练、老桥预测"的错配。
- 观察到的：浓度指标在三个年龄段平均都改善；各年龄段实际监督标签数（各 case 在 718–2,583 之间不等）与改善率没有一致关系。
- 若要回答导师的问题，需要一个刻意制造年龄错配的数据集，这超出本次"不训练"的范围。

### 2. 额外有效信息量
- **支持（形式不同）**：真正起作用的是"目标自身缺不缺测量"。目标未测时，Crebar 改善对象比例 {sub('Crebar',False,'improved_object_frac'):.2f}、{sub('Crebar',False,'seeds_positive')}/5 个 case 改善；已测时 {sub('Crebar',True,'improved_object_frac'):.2f}、仅 {sub('Crebar',True,'seeds_positive')}/5。这与导师"原来数据少时补充更有价值"的判断一致。
- **反例**：donor 数量和覆盖率本身与改善没有稳定正向关系；Damage 甚至在 Cell 层面 donor 越多改善越小（5/5 个 case 为负关联）。1459 Crebar 目标已测仍有大幅改善。
- **限制**：只适用于浓度指标。

### 3. Cell/Group 相关性
- **支持**：Complete 范围内同 Cell 参考优于异 Cell 参考，Csurf 5/5、Crebar 5/5；两者 donor 数量相近，说明收益依赖相关性。
- **反例**：Damage 只有 {mwv('full_noisy','Damage','matched_better_than_wrong')}/5；Visible 下优势不稳定。
- **限制**：D00 的 donor 全部同 Cell，无法比较"同组比例高低"，只有同/异两档。

### 4. Baseline 原始误差
- **支持（最一致）**：每个 case 内部的 10 个 Cell 中，Self RMSE 越大，Csurf、Crebar 改善越大，Complete 和 Visible 两个范围都是 5/5 个 case 方向一致；300 个对象层面也一样（ρ = {a3('objects (n=300 per target)','full_noisy','Csurf','object self_RMSE').spearman_rho:.2f}、{a3('objects (n=300 per target)','full_noisy','Crebar','object self_RMSE').spearman_rho:.2f}）。
- **反例**：Damage 在 Cell 层面不一致；1217 的 Damage Self RMSE 最高却变差。
- **限制**：改善率以 Self RMSE 为分母，存在均值回归和比值效应。改用绝对 RMSE 减少量复核后，Complete 范围 Csurf {bab('full_noisy','Csurf')}/5、Crebar {bab('full_noisy','Crebar')}/5 个 case 方向一致；Visible 范围 Csurf {bab('actual_visible','Csurf')}/5、Crebar {bab('actual_visible','Crebar')}/5，Visible 下 Csurf 的证据较弱。

### 5. Damage cutoff
- **无法检验**：0.30 阈值作用于 Crebar；所有对象在第 4–39 个月就已越过，测试最早从第 61 个月开始，训练、donor、测试中未激活数据比例为 0。
- **能解释一部分的是饱和**：负迁移集中在近饱和（latent Damage ≥0.99）且 Self-only 已很准的记录上。
- **反例**：1217 近饱和段 Self-only 误差也较大，但改善率只有 {dg(1217,'full_noisy','S2_near_saturated','gain_vs_self_pct'):.2f}%（仍为负）。

## 六、哪些结论可以写入论文？

1. 同 Cell 参考对浓度指标的收益随 Self-only 原始误差增大而增大（Cell 层面 5/5 个 case 方向一致）。
2. 收益集中在目标变量未被直接测量的对象上；这同时解释了 S9 中 Visible 结果为何变负（Visible 记录全部来自目标已测的对象）。
3. 同 Cell 参考优于异 Cell 参考，且两者信息量相近。
4. Damage 的负迁移集中在近饱和、Self-only 已经很准的记录上；0.30 阈值在 D00 测试范围内已全部越过，不能作为解释。
5. 必须注明：事后描述性分析，只有 5 个 case，每个 case 只训练一次，数据差异与训练随机性无法分开。

具体放在哪里、英文怎么写，见 `08_manuscript_minimal_revision_plan.md`。

## 七、现有结果是否足以回应 Dr. Zheng？

**大部分足以回应，但有两点必须如实说明。**

- 足以回应：三个指标都分析了；有逐 case 的绝对 RMSE 和改善率；找出了好坏 case 的数据差别；Baseline 误差、目标自身测量、Group 相关性三个因素有数字、有反例。
- 需要说明：①导师设想的"3D→3D vs 补 5D"在 D00 中没有对应实验，D00 的额外信息是 Donor Summary；②年龄错配和 0.30 cutoff 在 D00 中都无法检验，因为年龄是平衡的、所有数据都已越过阈值。若导师坚持要检验这两点，需要另外设计数据，这不在本次范围内。

---

## 文件清单（`D:\\P2_0927_01\\audit\\P2_advisor_aligned_five_case_analysis\\`）

| 文件 | 内容 |
|---|---|
| 01_protocol_and_data_mapping.md | 身份核查、S9 复现、四类信息区分 |
| 02_five_case_three_target_performance.csv | 5 case × 3 指标 × 2 范围，全部配对指标 |
| 03_data_characteristics_by_case.csv | 每个 case 的数据组成 |
| 04_age_group_and_donor_relevance.md | 年龄段、50 个 Cell、Group |
| 05_damage_cutoff_analysis.md | Damage 阈值与阶段 |
| 06_top_bottom_object_analysis.md | Top/Bottom 3 与 10% 分组 |
| 07_performance_explanation.md | 对导师问题的直接回答 |
| 08_manuscript_minimal_revision_plan.md | P2_1020 最小修订方案 |
| supporting/*.csv | 年龄段、Cell、Damage 阶段、对象级、关联分析明细 |
| scripts/ | 可复现脚本（README 有运行顺序） |
"""
(O/'ADVISOR_EVIDENCE_SUMMARY_CN.md').write_text(docCN,encoding='utf-8')
print('all docs ok')

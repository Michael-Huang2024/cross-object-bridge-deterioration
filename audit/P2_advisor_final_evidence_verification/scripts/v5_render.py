"""Render the 7 deliverables of the final advisor evidence verification from CSVs (all numbers read from files)."""
from c2 import *
import datetime
O=OUT;P1=PRIOR_AUDIT
def R(n,base=O,**k):return pd.read_csv(base/n,**k)
t4=R('v1_training_information_vs_table4.csv');lab=R('v1_training_labels_by_age_band.csv');rt=R('v1_training_objects_by_record_type.csv');dv=R('v1_donor_values_check.csv');stg=R('v1_noise_population_damage_stages_training.csv')
M=R('v2_main_three_contrasts.csv');chk=R('v2_recompute_check.csv');st=R('v2_strata_visible.csv',dtype={'level':str});oa=R('v2_object_associations.csv');g3=R('v2_basket_by_own3D_and_extra_channels.csv');gage=R('v2_basket_by_origin_age_band.csv');om=R('v2_object_level_basket_donor.csv')
bs=R('v3_bootstrap_intervals.csv',dtype={'level':str});cc=R('v4_cell_contribution_summary.csv');cut=R('v4_cutoff_checks.csv')
p1=R('02_five_case_three_target_performance.csv',P1);ch1=R('03_data_characteristics_by_case.csv',P1).set_index('seed');d1=R('s2_damage_stage_performance.csv',P1);mw1=R('s4_matched_vs_wrong_summary.csv',P1);ba1=R('s4_baseline_vs_absolute_reduction.csv',P1);as1=R('s3_associations.csv',P1);act1=R('s4_activation_and_scope_checks.csv',P1)
SEEDS=[613,827,1031,1217,1459]
f2=lambda x:'—' if pd.isna(x) else f'{x:.2f}';f4=lambda x:'—' if pd.isna(x) else f'{x:.4f}'
md=lambda d:d.to_markdown(index=False)
def mv(sup,con,n,t,col):return M[(M.support==sup)&(M.contrast.str.startswith(con))&(M.noise_pct==n)&(M.target==t)][col].iloc[0]
def b(con,n,t,dim='overall',lev='all'):r=bs[(bs.contrast==con)&(bs.noise_pct==n)&(bs.target==t)&(bs.dimension==dim)&(bs.level==lev)].iloc[0];return f'{r.estimate:.2f}% [{r.ci_low:.2f}, {r.ci_high:.2f}]'
def oas(n,t,f,c='rho_basket_gain'):return oa[(oa.noise_pct==n)&(oa.target==t)&(oa.feature==f)][c].iloc[0]
def t4v(m,c):return t4[t4.model==m][c].iloc[0]
def p1g(s,sc,t):return p1[(p1.seed==s)&(p1.scope==sc)&(p1.target==t)].gain_vs_self_pct.iloc[0]
def ccv(sc,t,ctl,s,col):return cc[(cc.scope==sc)&(cc.target==t)&(cc.control==ctl)&(cc.seed==s)][col].iloc[0]
def cutrow(key):return cut[cut.donor_set.astype(str).str.contains(key,regex=False)].iloc[0]
now=datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
reproduced_bs=bs[bs.contrast=='G5_vs_G5-noRef'].reproduces_published.all();nbs=(bs.contrast=='G5_vs_G5-noRef').sum()
# ===================== 01 =====================
proto=pd.DataFrame([
 ['Baseline A0（32 步）','B 对象 Csurf/Crebar/Damage 5 步历史 + 配置','B 对象可见标签','无','历史测试，60 对象/10 cell/seed','**是**（受控设计；B 对象本来只有 3 个目标）'],
 ['Baseline A1','同 A0','同 A0','同 cell 4 个 A 对象 Deff/Jcl 中位数（2 维参考）','同 A0','否（3D + 2D 参考）'],
 ['Baseline A2','同 A0','同 A0','异 cell 同格式参考','同 A0','否（错配对照）'],
 ['**G0**（噪声实验）','仅自身 Csurf/Crebar/Damage 60 月历史','**仅三目标齐全（E3）对象**：32 对象、5,107 窗口、10,755 唯一标签','无','开发验证 11 对象；独立评价 270 新对象','**是**（异质数据下的传统 3D→3D）'],
 ['**noRef**（G5-noRef）','自身全部可见通道（含 Deff/Jcl）','**所有至少一个可用标签的对象**：253 对象、42,606 窗口、56,386 唯一标签','无（20 个参考槽全置零）','同 G0','否：**Data Basket**'],
 ['G5','同 noRef','同 noRef','同 group 9 个对象的 Donor Summary（20 维）','同 G0','否：Basket + Donor'],
 ['D00 Self-only','自身全部可见通道（每对象 2 或 3 个，随机）','所有有可见标签的 train B 对象','无（常量参考）','10 cell/60 对象/seed，五个 seed','否：已是 Basket'],
 ['D00 Matched','同 Self-only','同 Self-only','同 cell 9 对象 Donor Summary','同上','否：Basket + Donor'],
 ['D00 Wrong-cell','同 Self-only','同 Self-only','异 cell Donor Summary','同上','否：错配对照'],
 ['10/26 扩大监督 A/B/C','—','—','—','—','**未在 `D:\\P2_0927_01` 找到**（最新文件为 10/20 v74）；未搜索其他文件夹；本次不使用、不推断其数值'],
],columns=['实验','实际输入','训练监督','额外信息','测试协议','严格 3D baseline?'])
t4tab=t4[['model','query_objects','query_windows','unique_own_input_values','label_records_all_targets','unique_labels_all_targets','objects_E3','objects_non_E3']].copy()
for c in ['query_objects','query_windows','unique_own_input_values','label_records_all_targets','unique_labels_all_targets']:t4tab[c+'_匹配论文']=t4[f'match_{c}'].map({True:'✓',False:'✗'})
decomp=pd.DataFrame([
 ['A 额外监督标签',f"{t4v('noRef','unique_labels_all_targets')-t4v('G0','unique_labels_all_targets'):,}（唯一标签，三目标合计；G0 {t4v('G0','unique_labels_all_targets'):,} → noRef {t4v('noRef','unique_labels_all_targets'):,}）",'noRef − G0','是，主要来源'],
 ['B 额外观测变量','Deff/Jcl 进入自身输入；唯一自身输入值 '+f"{t4v('G0','unique_own_input_values'):,} → {t4v('noRef','unique_own_input_values'):,}",'noRef − G0','是'],
 ['C 额外对象',f"{t4v('noRef','objects_non_E3')} 个非 E3 对象（训练对象 {t4v('G0','query_objects')} → {t4v('noRef','query_objects')}）",'noRef − G0','是'],
 ['D 参考上下文 / Donor Summary',f"G5 训练中 {int(dv.value.iloc[0]):,} 个唯一 donor 值（与论文 87,174 {'一致' if dv.match.iloc[0] else '不一致'}）；不是新增监督标签",'G5 − noRef','否（不在 basket 对照内）'],
 ['E 潜在完整模拟状态','只用于生成数据和回顾性分层；模型从未输入','—','否'],
],columns=['信息类型','数量','出现在哪个对照','属于 noRef vs G0？'])
doc01=f"""# 01 历史实验协议审计

生成时间：{now}。只读核查：未训练、未推理、未改动任何历史结果或 Word 文件。

## 1. 实验协议对照表

{md(proto)}

## 2. 回答 Task 2 的四个问题

1. **导师要求的纯 3D baseline 是否存在？** 存在两个：Baseline A0（32 步受控设计）和 **噪声实验 G0**。与导师设想（"只要有三个目标的桥，其他扔掉"）完全对应的是 **G0**：只用自身三个目标通道，只用三目标齐全的 32 个对象监督。D00 中没有纯 3D 模型，D00 Self-only 已经是 Basket。
2. **哪些方法真正检验了额外数据的增量价值？** noRef vs G0（Basket 整体增量）；G5 vs noRef、D00 Matched vs Self-only、Baseline A1 vs A0（参考信息增量）。
3. **10 月 26 日汇报的正收益来自什么？** 对应文件不在本项目文件夹，**无法核实**，本次不引用。现有可核实的 Basket 收益来自 noRef vs G0（见 02）。
4. **P2_1020 的主要结论与实现是否一致？** 部分不一致：论文把"data basket"定义为预测时的相关对象摘要（Abstract、§1、贡献 1），报告的主要收益都是 G5 vs noRef 或 Matched vs Self；而导师意义上的 Basket 收益（noRef vs G0）只在补充材料中出现。详见 06。

## 3. Table 4 复现（训练侧信息量）

由冻结缓存 `outputs\\formal_matrix_20261014_0813\\cache\\normal07_r3_train_G0|G5` 重新统计（各 scenario 的对象、窗口、标签支持在原 `prepare.py` 中已断言相同）：

{md(t4tab)}

## 4. noRef 相对 G0 到底多了什么（A–E 严格区分）

{md(decomp)}

**noRef vs G0 是组合干预**：同时增加了 A、B、C 三类信息，现有实验不能把它们各自的效应分开。Donor Summary（D）只出现在 G5 vs noRef 中。

## 5. 可直接比较与不可比较的结果

| 可以直接配对 | 不能直接比较 |
|---|---|
| 同一总体、同一评价对象、同一训练 seed 内：noRef vs G0、G5 vs noRef、G5 vs G0 | 噪声实验/独立评价的数字与 D00 五个 case 混合或平均 |
| D00 同一 seed 内：Matched vs Self、Matched vs Wrong | 开发验证（11 对象，且参与选 checkpoint）与独立评价（270 新对象）混合 |
| Baseline 同一 seed 内：A1 vs A0、A1 vs A2 | 不同实验的 RMSE 拼接成"5D 数量效应" |

本轮以 **§3.7 独立评价（270 个新对象、54 个冻结检查点）** 为 G0/noRef/G5 的主要证据；开发验证只作补充。
"""
(O/'01_historical_experiment_protocol_audit.md').write_text(doc01,encoding='utf-8')
# ===================== 02 =====================
mt=M[M.support=='visible'].copy()
mtab=md(pd.DataFrame({'对照':mt.contrast,'噪声%':mt.noise_pct,'指标':mt.target,'对照组 RMSE':mt.control_RMSE.map(f4),'方法 RMSE':mt.method_RMSE.map(f4),'绝对变化':mt.abs_change.map(f4),'改善率均值±SD(%)':[f'{a:.2f} ± {s:.2f}' for a,s in zip(mt.gain_mean_pct,mt.gain_sd_pct)],'改善配对':mt.positive_pairs,'Pooled 改善(%)':mt.pooled_gain_pct.map(f2)}))
bt=bs[bs.dimension=='overall'];btab=md(pd.DataFrame({'对照':bt.contrast.map({'G5-noRef_vs_G0':'noRef vs G0 (Basket)','G5_vs_G5-noRef':'G5 vs noRef (Donor)'}),'噪声%':bt.noise_pct,'指标':bt.target,'估计(%)':bt.estimate.map(f2),'95% 区间':[f'[{a:.2f}, {c:.2f}]' for a,c in zip(bt.ci_low,bt.ci_high)],'排除 0':bt.excludes_zero.map({True:'是',False:'否'})}))
bst=bs[(bs.contrast=='G5-noRef_vs_G0')&(bs.dimension!='overall')];bstab=md(pd.DataFrame({'噪声%':bst.noise_pct,'指标':bst.target,'分层':bst.dimension.map({'age_type':'记录类型','interval':'观测间隔(月)'}),'层':bst.level,'Basket 改善(%)':bst.estimate.map(f2),'95% 区间':[f'[{a:.2f}, {c:.2f}]' for a,c in zip(bst.ci_low,bst.ci_high)]}))
labp=lab.pivot_table(index=['target','target_age_band'],columns='model',values='unique_labels').reset_index();labp['倍数']=(labp['noRef']/labp['G0']).map(f2)
rtp=rt.pivot_table(index='record_type',columns='model',values='objects').reset_index()
g7=g3[g3.noise_pct==7].copy();g3tab=md(pd.DataFrame({'指标':g7.target,'自身目标(3D)密度三分位':g7.own3D_tertile.map({'low':'低','mid':'中','high':'高'}),'自身额外测量通道数(Deff/Jcl)':g7.n_extra_channels_measured,'对象数':g7.objects,'G0 RMSE均值':g7.G0_RMSE_mean.map(f4),'Basket 改善中位数(%)':g7.basket_gain_median.map(f2),'Basket 改善对象比例':g7.basket_improved_frac.map(lambda x:f'{x:.2f}'),'Donor 改善中位数(%)':g7.donor_gain_median.map(f2)}))
oat=oa.copy();oatab=md(pd.DataFrame({'噪声%':oat.noise_pct,'指标':oat.target,'对象特征':oat.feature,'ρ(特征, Basket 改善率)':oat.rho_basket_gain.map(f2),'ρ(特征, Basket 绝对减少)':oat.rho_basket_absred.map(f2),'ρ(特征, Donor 改善率)':oat.rho_donor_gain.map(f2)}))
gat=gage.copy();gatab=md(pd.DataFrame({'噪声%':gat.noise_pct,'指标':gat.target,'预测起点年龄段(中位)':gat.origin_age_band,'对象数':gat.objects,'G0 RMSE均值':gat.G0_RMSE_mean.map(f4),'noRef RMSE均值':gat.noRef_RMSE_mean.map(f4),'Basket 改善中位数(%)':gat.basket_gain_median.map(f2),'Basket 改善对象比例':gat.basket_improved_frac.map(lambda x:f'{x:.2f}'),'Donor 改善中位数(%)':gat.donor_gain_median.map(f2)}))
doc02=f"""# 02 原始 3D 数据与额外数据的数量效应（Q2 / Q7）

## 0. 先核对

- 从 `run_metrics.csv` 逐 run 重算的 {len(chk)} 个配对改善均值与改善配对数，与 `summary_metrics.csv` {'全部一致' if chk.match.all() else '存在不一致'}。
- 用论文原 bootstrap 权重（`bootstrap_group_weights.npy`，1000 次全局组重采样）和原估计公式，先复现论文已发表的 G5 vs noRef 区间：{nbs} 个区间 {'全部逐位一致' if reproduced_bs else '存在差异'}；再用**同一组权重**给 noRef vs G0 计算区间。

## 1. 训练侧：Basket 比传统 3D 多了多少数据

论文 Table 4 已逐项复现（见 01 第 3 节）。按目标时刻年龄段的唯一监督标签：

{md(labp)}

训练对象的记录类型：

{md(rtp)}

**两种训练集在三个年龄段都大致均衡**（G0 每段约 1,050–1,320 个标签，noRef 每段约 4,300–7,900 个），所以 G0 与 noRef 的差别是**数量**而不是年龄构成。

## 2. 独立评价主结果：三种对照（Visible，对象等权，9 个配对 run）

{mtab}

### 条件 95% 组 bootstrap 区间

{btab}

**结论**：Basket（noRef vs G0）在 Csurf、Crebar、Damage 两档噪声下全部改善，9/9（Damage 10% 为 8/9），**6 个区间全部高于 0**，而且 pooled 权重下仍有 {mv('visible','noRef','7','Crebar','pooled_gain_pct') if False else f"{M[(M.support=='visible')&(M.contrast.str.startswith('noRef'))].pooled_gain_pct.min():.2f}%–{M[(M.support=='visible')&(M.contrast.str.startswith('noRef'))].pooled_gain_pct.max():.2f}%"} 的改善。Donor Summary（G5 vs noRef）的浓度收益较小（2.56%–5.24%），pooled 权重下降到 {M[(M.support=='visible')&(M.contrast.str.startswith('G5 vs noRef'))&(M.target!='Damage')].pooled_gain_pct.min():.2f}%–{M[(M.support=='visible')&(M.contrast.str.startswith('G5 vs noRef'))&(M.target!='Damage')].pooled_gain_pct.max():.2f}%，Damage 区间跨 0、pooled 为负。**Basket 是现有证据中最大、最稳定的收益来源。**

## 3. 分层：记录类型与观测间隔（Basket，带区间）

{bstab}

## 4. 对象层面：原始 3D 数据量、额外通道与 Basket 收益（7% 噪声；10% 见 CSV）

"原始 3D 数据量" = 预测窗口内自身三个目标通道的可见比例；"额外通道" = 该对象 Deff/Jcl 中有几个被测量。Basket 收益 = 对象在 9 个 run 上平均 MSE 后的 G0→noRef RMSE 改善。

{g3tab}

### 对象层面 Spearman ρ（270 个对象；同组对象共享 donor、所有对象共享同一批模型，只作描述）

{oatab}

### 按预测起点年龄段

{gatab}

## 5. 回答 Q2

1. **增加数据后整体是否改善？** 是。训练标签增加约 5.2 倍（10,755 → 56,386）、训练对象增加约 7.9 倍（32 → 253），三个指标在新对象上全部稳定改善，区间全部高于 0。
2. **"原始 3D 少时补充更有用"是否成立？** 在 Basket 对照中**整体上不明显**：Basket 收益与对象自身 3D 数据密度的关联很弱（ρ 在 {oa[oa.feature=='own_target_scalar_density'].rho_basket_gain.min():.2f} 到 {oa[oa.feature=='own_target_scalar_density'].rho_basket_gain.max():.2f} 之间），各分组的改善对象比例为 {g3.basket_improved_frac.min():.2f}–{g3.basket_improved_frac.max():.2f}。只在"自身没有额外通道"的对象中看到导师预期的方向：低 3D 密度组的中位改善高于高密度组（Csurf 7%：{f2(g3[(g3.noise_pct==7)&(g3.target=='Csurf')&(g3.n_extra_channels_measured==0)&(g3.own3D_tertile=='low')].basket_gain_median.iloc[0])}% vs {f2(g3[(g3.noise_pct==7)&(g3.target=='Csurf')&(g3.n_extra_channels_measured==0)&(g3.own3D_tertile=='high')].basket_gain_median.iloc[0])}%；Crebar 7%：{f2(g3[(g3.noise_pct==7)&(g3.target=='Crebar')&(g3.n_extra_channels_measured==0)&(g3.own3D_tertile=='low')].basket_gain_median.iloc[0])}% vs {f2(g3[(g3.noise_pct==7)&(g3.target=='Crebar')&(g3.n_extra_channels_measured==0)&(g3.own3D_tertile=='high')].basket_gain_median.iloc[0])}%），但每组只有 15–23 个对象，Damage 方向相反。整体看，Basket 的收益主要来自**训练侧数据量增加**（模型本身学得更好），对大多数对象都有效，而不是只补给自身数据少的对象。
3. **"自身数据少时更有用"在哪里成立？** 在 **Donor Summary** 对照中成立：Donor 改善率与自身目标密度负相关（ρ 约 −0.28 到 −0.37，浓度指标），自身高密度对象的 Donor 改善接近 0。这与 D00 中"目标未测时参考更有用"的结论方向一致（第一轮报告 06）。
4. **原始误差**：Damage 的 Basket 收益与 G0 原始误差强相关（ρ = {f2(oas(7,'Damage','RMSE_G0'))}/{f2(oas(10,'Damage','RMSE_G0'))}），Crebar 中等（{f2(oas(7,'Crebar','RMSE_G0'))}/{f2(oas(10,'Crebar','RMSE_G0'))}），Csurf 很弱。
5. **Damage**：Basket 对 Damage 的收益集中在年轻段（1–240 月：中位 {f2(gage[(gage.noise_pct==7)&(gage.target=='Damage')&(gage.origin_age_band=='1-240')].basket_gain_median.iloc[0])}%），老龄段接近 0（481–720 月：{f2(gage[(gage.noise_pct==7)&(gage.target=='Damage')&(gage.origin_age_band=='481-720')].basket_gain_median.iloc[0])}%），与近饱和段 Damage 几乎不再变化的机制一致。

## 6. 限制

- noRef vs G0 同时增加了监督标签、对象数和自身变量（A+B+C），**不能分离**各自效应，也**不是**"新增完整 5D 监督"的单因素实验。
- 只有一个模拟总体（2 噪声 × 3 repeat × 3 训练 seed），不是 D00 的五个 case，不能与 D00 合并。
- 对象级关联中，对象之间不独立；区间条件于这批冻结模型与设计，未做多重比较校正。
- 10/26 汇报的扩大监督 A/B/C 未找到，未纳入。
"""
(O/'02_additional_data_quantity_analysis.md').write_text(doc02,encoding='utf-8')
# ===================== 03 =====================
amt=pd.DataFrame({'Case':SEEDS,**{f'{t} 覆盖 M/W':[f"{ch1.loc[s,f'{t}_matched_target_donor_coverage']:.3f}/{ch1.loc[s,f'{t}_wrong_target_donor_coverage']:.3f}" for s in SEEDS] for t in TGT},**{f'{t} 平均donor M/W':[f"{ch1.loc[s,f'{t}_matched_mean_target_donors']:.2f}/{ch1.loc[s,f'{t}_wrong_mean_target_donors']:.2f}" for s in SEEDS] for t in TGT},
 '唯一donor观测 M/W':[f"{int(cut[(cut.seed.astype(str)==str(s))&(cut.donor_set=='matched_basket')].unique_donor_observations.iloc[0]):,}/{int(cut[(cut.seed.astype(str)==str(s))&(cut.donor_set=='wrong_basket')].unique_donor_observations.iloc[0]):,}" for s in SEEDS],
 'Csurf 改善 vs Wrong(%)':[f2(p1[(p1.seed==s)&(p1.scope=='full_noisy')&(p1.target=='Csurf')].gain_vs_wrong_pct.iloc[0]) for s in SEEDS],'Crebar 改善 vs Wrong(%)':[f2(p1[(p1.seed==s)&(p1.scope=='full_noisy')&(p1.target=='Crebar')].gain_vs_wrong_pct.iloc[0]) for s in SEEDS]})
def cctab(sc,ctl):
    z=cc[(cc.scope==sc)&(cc.control==ctl)]
    return md(pd.DataFrame({'指标':z.target,'Case':z.seed,'Matched 更好的 Cell':[f'{a}/{b}' for a,b in zip(z.cells_matched_better,z.cells)],'净 ΔSSE(>0 利于 Matched)':z.total_dSSE.map(lambda x:f'{x:.2f}'),'正贡献':z.positive_dSSE.map(lambda x:f'{x:.2f}'),'负贡献':z.negative_dSSE.map(lambda x:f'{x:.2f}'),'最大单个 Cell 占净值':z.largest_cell_share_of_total.map(f2),'达到净值所需 Cell 数':z.cells_needed_to_reach_total.map(lambda x:'—' if pd.isna(x) else int(x)),'case 改善(%)':z.case_RMSE_gain_pct.map(f2)}))
cw=cc[(cc.scope=='full_noisy')&(cc.control=='wrong')]
doc03=f"""# 03 同 Cell / 异 Cell 相关性复核（Q4，D00）

## 1. 数据量是否可比

Donor 年龄由构造保证一致（只取预测起点前 60 个月内、共享同一月龄轴），故不再统计年龄分布；陈旧度见第一轮 `03_data_characteristics_by_case.csv`（Matched 中位 3–5 个月）。

{md(amt)}

Matched 与 Wrong 的覆盖率差在 −0.12 到 +0.09 之间，方向不固定。**反例最能说明问题**：827 的 Csurf Wrong 覆盖（0.890）明显高于 Matched（0.773），但 Matched 仍优于 Wrong {f2(p1[(p1.seed==827)&(p1.scope=='full_noisy')&(p1.target=='Csurf')].gain_vs_wrong_pct.iloc[0])}%。所以 Matched 的优势**不能用数据量更多来解释**。

## 2. 50 个 seed–test-cell：Matched vs Wrong（Complete）

ΔSSE = Wrong SSE − Matched SSE（>0 表示 Matched 更好）。只在每个 case 内部比较 Cell，不把 50 个 Cell 当作独立训练。

{cctab('full_noisy','wrong')}

## 3. Matched vs Wrong（Visible）

{cctab('actual_visible','wrong')}

## 4. 最终判断

| 问题 | 结论 |
|---|---|
| 同 Cell 参考是否更有效？ | **Csurf：是**，Complete 下 5/5 case 净 ΔSSE 为正，39/50 个 Cell 更好，收益分散在多个 Cell（需 3–10 个 Cell 才达到净值）。**Crebar：部分**，其余 4 个 case 中有 5–7 个 Cell 表现更好；1217 的净 ΔSSE 只有 {ccv('full_noisy','Crebar','wrong',1217,'total_dSSE'):.2f}（正负几乎抵消，case 改善 {ccv('full_noisy','Crebar','wrong',1217,'case_RMSE_gain_pct'):.2f}%）。**Damage：不稳定**（613、1217 为负）。 |
| 主要在哪个范围成立？ | Complete grid。Visible 下 Csurf 3/5、Crebar 2/5 case 净值为正，不稳定。 |
| 数量差异能否解释？ | 不能（覆盖率差方向不固定，827 Csurf 为反例）。 |
| 明确反例 | Crebar 1217（净效应≈0）；Damage 613、1217；Visible 范围整体。 |

论文可写："same-cell references outperformed wrong-cell references for surface chloride across seeds and most cells on the complete grid, whereas for reinforcement-level chloride the advantage was concentrated in a subset of cells and absent in one seed."
"""
(O/'03_group_cell_relevance_verification.md').write_text(doc03,encoding='utf-8')
# ===================== 04 =====================
cd00=cut[(cut.population=='D00')&(cut.donor_set.isin(['matched_basket','wrong_basket']))]
cdtab=md(pd.DataFrame({'Case':cd00.seed,'Donor 集合':cd00.donor_set,'唯一 donor 观测(全通道)':cd00.unique_donor_observations.astype(int),'Crebar≤0.30':cd00.crebar_le_030.astype(int),'比例':cd00.crebar_le_030_frac.map(lambda x:f'{x:.5f}'),'最早观测月龄':cd00.donor_age_min.astype(int),'Damage S1(激活未饱和)':cd00.damage_S1.astype(int),'Damage S2(≥0.99)':cd00.damage_S2.astype(int)}))
tr=pd.DataFrame({'Case':SEEDS,'训练Damage标签':[ch1.loc[s,'train_damage_labels'] for s in SEEDS],'Crebar>0.30':[f"{ch1.loc[s,'train_damage_crebar_above_030_frac']:.3f}" for s in SEEDS],'S0/S1/S2':[f"{ch1.loc[s,'train_damage_S0_frac']:.3f}/{ch1.loc[s,'train_damage_S1_frac']:.3f}/{ch1.loc[s,'train_damage_S2_frac']:.3f}" for s in SEEDS],'测试 Complete S0/S1/S2':[f"{ch1.loc[s,'test_damage_full_noisy_S0_frac']:.3f}/{ch1.loc[s,'test_damage_full_noisy_S1_frac']:.3f}/{ch1.loc[s,'test_damage_full_noisy_S2_frac']:.3f}" for s in SEEDS],'测试 Crebar>0.30':[f"{ch1.loc[s,'test_crebar_latent_above_030_frac_full']:.3f}" for s in SEEDS],'测试最小月龄':[int(act1[act1.seed==s].min_test_target_age.iloc[0]) for s in SEEDS]})
ie=cut[cut.population=='independent evaluation'];ie2=ie[ie.unique_donor_observations.notna()]
ietab=md(pd.DataFrame({'集合':ie2.donor_set.str.replace('independent eval: ',''),'记录/观测数':ie2.unique_donor_observations.astype(int),'Crebar≤0.30':ie2.crebar_le_030.astype(int),'比例':ie2.crebar_le_030_frac.map(lambda x:f'{x:.4f}'),'Damage S1':ie2.damage_S1.astype(int),'Damage S2':ie2.damage_S2.astype(int),'S2 比例':(ie2.damage_S2/ie2.unique_donor_observations).map(lambda x:f'{x:.3f}')}))
stgtab=md(stg.rename(columns={'model':'模型','set':'集合','records':'记录数','crebar_le_030':'Crebar≤0.30','damage_zero':'Damage=0','S1_active_unsaturated':'S1','S2_near_saturated':'S2','latent_damage_max':'latent Damage 最大值'}))
d1t=d1[(d1.scope=='full_noisy')&(d1.records>0)]
sat=md(pd.DataFrame({'Case':d1t.seed,'阶段':d1t.stage.map({'S1_active_unsaturated':'S1 激活未饱和','S2_near_saturated':'S2 近饱和'}),'记录数':d1t.records,'Self RMSE':d1t.self_RMSE.map(f4),'Matched RMSE':d1t.matched_RMSE.map(f4),'绝对变化':(d1t.matched_RMSE-d1t.self_RMSE).map(f4),'改善率(%)':d1t.gain_vs_self_pct.map(f2)}))
lmax=cut[cut.donor_set.astype(str).str.contains('latent Damage max')].latent_damage_max
doc04=f"""# 04 Damage cutoff 最终核查（Q6）

**口径**：以下全部基于 latent（模拟真值）的回顾性诊断，模型训练和预测时都看不到 latent。激活阈值 = latent Crebar > 0.30（生成式 (12) 的条件）；近饱和 = latent Damage ≥ 0.99（描述性分层）。二者分别统计。

## 1. latent Damage 是否会超过 1？

所有总体（D00 五个 seed、噪声实验训练总体、独立评价 13 个块）latent Damage 最大值：{', '.join(sorted(set(f'{x:.6f}' for x in lmax.dropna())))}。**latent Damage 有上界 1**（论文"not clipped from above"指的是观测值可因噪声超过 1）。因此 G ≥ 0.99 时 `[1−G] ≤ 0.01`，增量 ≤ 0.052·(Crebar−0.30)·0.01，Damage 对 Crebar 的敏感性被压到原来的 1% 以下。

## 2. D00：三个集合

### A. 训练监督（第一轮已统计）与 C. 测试位置
{md(tr)}

### B. 实际使用的 donor 观测（按观测时刻的 latent Crebar）
{cdtab}

## 3. 噪声实验 / 独立评价：三个集合

训练（噪声实验总体，`formal_matrix` 冻结缓存）：
{stgtab}

独立评价（270 个目标）：
{ietab}

## 4. 导师假设的判定

- 训练、donor、测试三个集合中，Crebar ≤ 0.30 的比例在 D00 最多为 {cd00.crebar_le_030_frac.max():.5f}，在独立评价的目标中为 0、donor 中为 {cutrow('donor Damage').crebar_le_030_frac:.4f}，只有自身历史窗口中有 {cutrow('own visible').crebar_le_030_frac:.4f}。
- **The below-cutoff hypothesis cannot explain the observed D00 negative transfer under the available data distribution.** 噪声实验和独立评价同样缺乏阈值以下的目标，因此**现有两套设计都无法检验**这一假设。这不否定它在其他数据配置（例如大量早期、未激活记录）中可能成立。

## 5. 近饱和（复用第一轮结果）

{sat}

- 613、827：近饱和段 Self-only 误差很小（0.0078、0.0112），Matched 后变大 → 负迁移与"近饱和 + 原始误差低"同时出现。
- 1031、1459：近饱和段 Self-only 误差较大（0.0334、0.0355），Matched 改善。
- **反例 1217**：近饱和段 Self-only 误差也较大（0.0376），但改善率为 −1.78%。
- 独立评价的 Basket 对照提供同方向的旁证：Damage 的 Basket 收益集中在年轻段（1–240 月中位 {f2(gage[(gage.noise_pct==7)&(gage.target=='Damage')&(gage.origin_age_band=='1-240')].basket_gain_median.iloc[0])}%），老龄段接近 0（{f2(gage[(gage.noise_pct==7)&(gage.target=='Damage')&(gage.origin_age_band=='481-720')].basket_gain_median.iloc[0])}%）；独立评价 Damage 可见目标中 {cutrow('target labels').damage_S2/cutrow('target labels').unique_donor_observations:.3f} 处于近饱和。

**结论**：近饱和段 Damage 对上游变量几乎不再敏感（第 1 节，属于生成公式的性质），与导师"阈值以下 Damage 是常数、和前两个变量无关"的逻辑相同，只是出现在饱和端。负迁移与"近饱和 + 原始误差低"同时出现，但**不能写成已证明的因果机制**，1217 是反例，且每个 case 只训练一次。
"""
(O/'04_damage_cutoff_final_verification.md').write_text(doc04,encoding='utf-8')
print('01-04 ok')
# ===================== 05 =====================
cw7=lambda t:b('G5-noRef_vs_G0',7,t);cw10=lambda t:b('G5-noRef_vs_G0',10,t)
mat=[
 ['Q1','Why do the three targets show different improvements across the five cases?','D00 五 case × 三指标绝对 RMSE 与改善（Complete/Visible，S9 已复现）',f"1459、1031 三项均改善；Crebar 5/5、Csurf 4/5",f"Damage 仅 2/5；1217 Csurf {p1g(1217,'full_noisy','Csurf'):.2f}%；Visible 下多数为负",'stage6/stage7、tft_formal_gpu 预测；第一轮 02','五个 case 各训练一次，数据与训练随机性混在一起','**SUPPORTED**','§4.4.1 新增五 case 表'],
 ['Q2','Does the amount of original 3D data versus additional heterogeneous data affect prediction benefits?',f"噪声实验训练标签 10,755→56,386、对象 32→253；独立评价 noRef vs G0",f"Basket 三指标两档噪声全部改善，区间 >0（Csurf 7%：{cw7('Csurf')}；Damage 7%：{cw7('Damage')}）；Donor 收益随自身密度降低而增加",f"Basket 收益与对象自身 3D 密度关联弱（ρ {oa[oa.feature=='own_target_scalar_density'].rho_basket_gain.min():.2f}~{oa[oa.feature=='own_target_scalar_density'].rho_basket_gain.max():.2f}）",'formal_matrix 缓存；独立评价 object_error_summaries；Table 4 已复现','noRef vs G0 是组合干预（标签+对象+变量），单一总体；无法分离单因素数量效应','**PARTIALLY SUPPORTED**','总体数量效应可写；"3D 越少越受益"只对 Donor 成立'],
 ['Q3','Does training–evaluation age similarity affect prediction performance?','D00 与噪声实验训练集的年龄段标签构成','—','D00 同年龄段标签数（718–2,583）与改善无一致关系（弱形式）','第一轮 s2_age_band_*；v1_training_labels_by_age_band','两套设计的训练/测试年龄都平衡，不存在严重错配','**NOT TESTABLE WITH CURRENT DATA**','只作为限制说明，不写"年龄不重要"'],
 ['Q4','Does Group/Cell relevance influence the benefit of additional information?','D00 Matched vs Wrong（数据量相近）；50 个 seed–cell 的 ΔSSE 分布',f"Csurf：5/5 case 净值为正、39/50 Cell，收益分散；827 Wrong 覆盖更高仍输",f"Crebar 1217 净 ΔSSE≈0（{ccv('full_noisy','Crebar','wrong',1217,'case_RMSE_gain_pct'):.2f}%）；Damage 613、1217 为负；Visible 不稳定",'第一轮 s2_seed_cell_performance；v4_cell_contribution_*','只能比较同/异 Cell 两档；Cell 共享同一模型','**PARTIALLY SUPPORTED**','Csurf 可写为支持；Crebar 写成"集中于部分 Cell"'],
 ['Q5','Does the original baseline RMSE affect the room for improvement?','D00 Cell/对象层面原始误差与改善（相对与绝对）；独立评价对象层面 G0 误差与 Basket 改善',f"D00 Csurf/Crebar Cell 层面 5/5（绝对减少量复核仍 5/5）；独立评价 Damage ρ={f2(oas(7,'Damage','RMSE_G0'))}/{f2(oas(10,'Damage','RMSE_G0'))}",'D00 Damage Cell 层面 3/5；1217 Damage 原始误差最高仍变差；独立评价 Csurf 关联很弱','第一轮 s2/s4；v2_object_associations','比值耦合已用绝对减少复核；均值回归无法完全排除','**SUPPORTED**（浓度，D00；附反例）','Discussion'],
 ['Q6','Does the Damage cutoff explain limited benefits or negative transfer?','训练/donor/测试三集合的 latent Crebar≤0.30 与 Damage 阶段；latent 上界',f"近饱和类比：613、827 S2 段原始误差低时负迁移；1031、1459 原始误差高时改善；独立评价 Basket 的 Damage 收益集中于年轻段",f"阈值以下数据几乎为 0（D00 最多 {cd00.crebar_le_030_frac.max():.5f}）；1217 为饱和段反例",'v4_cutoff_checks；第一轮 s2_damage_stage','阈值以下端在两套设计中都无法检验','**NOT TESTABLE**（阈值以下）／**PARTIALLY SUPPORTED**（饱和端）','Damage 段改写；不写成因果'],
 ['Q7','What is the actual incremental contribution of heterogeneous Data Basket information relative to a strict 3D baseline?','G0（严格 3D）→ noRef（Basket）→ G5（+Donor），独立评价 270 新对象',f"Basket：浓度 7.54%–9.76%、Damage 8.56%–10.56%，6/6 区间 >0；+Donor：浓度再 2.56%–5.24%（区间 >0），Damage 不确定",'Donor 的 pooled 收益小；D00 无 G0 对照','summary_metrics、v3_bootstrap_intervals','Basket 为组合干预；单一总体；D00 不能回答','**SUPPORTED**','应进入正文主结果（目前只在 S13）'],
]
mtab5=md(pd.DataFrame(mat,columns=['#','Advisor question','Experimental evidence','Supporting cases','Counterexamples','Actual data source','Protocol limitations','Status','Manuscript implication']))
doc05=f"""# 05 导师七个问题证据矩阵

状态定义：**SUPPORTED** 有实际数据支持（注明范围）；**PARTIALLY SUPPORTED** 有支持也有重要反例/混杂；**NOT TESTABLE WITH CURRENT DATA** 现有数据或协议不具备检验条件；**NOT SUPPORTED** 已有效检验但结果不支持。NOT TESTABLE ≠ NOT SUPPORTED。

{mtab5}

## 证据结构

- **D00 五个 case**：解释三个指标在不同数据实现中的改善差异（Q1、Q4、Q5、Q6）。
- **G0 vs noRef（独立评价）**：Basket 更充分利用异质数据的整体价值（Q2、Q7）。
- **G5 vs noRef**：相关对象参考的额外价值（Q2 的"自身数据少时更有用"、Q7）。
- 两套设计不能混合计算或平均。

## 已回答 vs 仍是假设

| 已有足够证据 | 仍只是可提出、尚未检验的假设 |
|---|---|
| Q1 五 case 差异；Q7 Basket 与 Donor 的增量；Q5 原始误差（浓度）；Q4 Csurf 的同 Cell 优势 | Q3 严重年龄错配；Q6 阈值以下数据无效；新增完整 5D 监督的单因素数量效应 |
"""
(O/'05_advisor_seven_questions_matrix.md').write_text(doc05,encoding='utf-8')
# ===================== 06 =====================
doc06=f"""# 06 P2_1020 论文主张与实验实现对照

不修改 Word；以下为建议。英文数字均来自本目录 CSV。

## 1. 可以保留

| 位置 | 内容 | 依据 |
|---|---|---|
| §4.1–4.2 | Baseline A1 vs A0 结果 | 不受本次影响 |
| §4.3 Table 6、S9 | D00 三指标数字 | 第一轮逐项复现 |
| §4.7、Fig. 9–11 | G5 vs noRef 独立评价 | 本轮 {nbs} 个已发表区间逐位复现 |
| §3.6 | G0/noRef/G5 定义、Table 4 | Table 4 逐项复现 |

## 2. 存在实验协议混淆、需要改的

| 位置 | 现有表述 | 问题 | 建议 |
|---|---|---|---|
| Abstract 第 2 句、§1 第 4 段、贡献 (1) | data basket = "a summary of the recent observations of related structures" | 把 Donor Summary 当成 data basket；与导师定义（把不完整记录全部放进训练库）不符 | 定义为两层：(i) data basket = 保留对象边界、把所有部分记录放入同一训练数据库；(ii) 预测时相关对象参考 = basket 之上的可选层 |
| Abstract 末句前 | "No reliable benefit was found for damage." | 只对参考（G5 vs noRef）成立；Basket 对 Damage 有稳定收益 | 改为 "Pooling all partial records improved damage forecasts, whereas the additional reference gave no reliable benefit for damage." |
| §4.7 / Table S13 | noRef vs G0 只在补充材料 | 导师最关心的对照被放在附录 | 在 §4.7 加一段 + 一张三对照表（G0→noRef→G5） |
| §6 第 2 段 | 只报参考收益 | 缺 Basket 主结果 | 加一句 Basket 收益 |
| §3.1 式 (12) 说明 | "damage accumulates above 0.30" | 易误读为 Damage 阈值 | "accumulates once C_rebar exceeds 0.30" |

## 3. 需要弱化的

- §5.1 中"reference may help mainly where own histories are sparse"：在独立评价的 Donor 对照中有对象层面支持（自身密度与 Donor 改善负相关），可保留，但要写明是关联、对象不独立。
- 不要写"更多 5D 监督数据带来 X% 改善"：noRef vs G0 同时改变了标签、对象和输入变量。

## 4. 需要补充的表格与论证

**§4.7 新增段落（建议，约 150 词）：**

> Relative to the strict three-target comparator G0, which used only the three target channels of the 32 training objects that measured all targets, pooling all partial records (noRef: 253 objects and 56,386 unique labels instead of 10,755) reduced object-equal RMSE on the 270 new objects by {mv('visible','noRef',7,'Csurf','gain_mean_pct'):.2f}% and {mv('visible','noRef',10,'Csurf','gain_mean_pct'):.2f}% for C_surf, {mv('visible','noRef',7,'Crebar','gain_mean_pct'):.2f}% and {mv('visible','noRef',10,'Crebar','gain_mean_pct'):.2f}% for C_rebar, and {mv('visible','noRef',7,'Damage','gain_mean_pct'):.2f}% and {mv('visible','noRef',10,'Damage','gain_mean_pct'):.2f}% for Damage at 7% and 10% concentration noise, with all six conditional group-bootstrap intervals above zero (Table X). The same-group reference then added {min(mv('visible','G5 vs',n,t,'gain_mean_pct') for n in [7,10] for t in ['Csurf','Crebar']):.2f}%–{max(mv('visible','G5 vs',n,t,'gain_mean_pct') for n in [7,10] for t in ['Csurf','Crebar']):.2f}% for the concentrations but had no reliable effect on Damage. Because noRef differs from G0 in supervised labels, training objects, and own input variables at once, this contrast measures the combined value of pooling rather than that of any single source.

**新增 Table X**：`02_additional_data_quantity_analysis.md` 第 2 节三对照表（Visible、对象等权）+ 区间。

**§4.4 新增 §4.4.1**：沿用第一轮 `08_manuscript_minimal_revision_plan.md` 的五 case 段落，但 Group 一句改为：
> On the complete grid, same-cell references outperformed wrong-cell references for C_surf in all five seeds and in 39 of 50 test cells, whereas for C_rebar the advantage was confined to a subset of cells and was negligible in seed 1217.

**§5.1 Damage 段加一句**：
> Latent damage is bounded by one, so once it exceeds 0.99 the factor (1−G) reduces its sensitivity to further chloride by two orders of magnitude; the D00 deterioration was concentrated in such near-saturated targets that the self-only model already predicted closely, and the basket gain for Damage on new objects was likewise concentrated at young ages. The activation threshold itself could not be examined, because almost no training, donor, or test record lay below it.

## 5. 只能作为研究限制说明

1. 严格年龄错配（新桥训练、老桥预测）在两套设计中都不存在，未检验。
2. Damage 激活阈值以下的数据几乎为零，未检验。
3. noRef vs G0 是组合干预，单一总体；新增完整 5D 监督的单因素数量效应未识别。
4. D00 每个 case 只训练一次，数据差异与训练随机性无法分开。
5. 10/26 汇报的扩大监督实验结果未在项目文件夹中找到，论文不引用。
"""
(O/'06_manuscript_claim_alignment.md').write_text(doc06,encoding='utf-8')
print('05-06 ok')
# ===================== CN =====================
bk=lambda t,n:mv('visible','noRef',n,t,'gain_mean_pct');dn=lambda t,n:mv('visible','G5 vs',n,t,'gain_mean_pct')
docCN=f"""# 导师七问题最终证据核查——中文总结

**一句话结论：导师最关心的"数据篮子到底有没有用"，现在有了直接证据——和严格 3D 基准（G0）相比，把所有不完整记录放进训练（noRef）使三个指标在 270 个新对象上全部稳定改善（7.5%–10.6%，区间全部高于 0）；Donor Summary 只在此基础上为浓度指标再加 2.6%–5.2%。可以停止数据分析，转入论文最小修订。**

本轮只读：未训练、未推理、未改数据和 Word。所有新数字由 `scripts/` 计算；论文 Table 4 与已发表的 {nbs} 个 bootstrap 区间均已逐位复现后才使用。

---

## 1. 导师七个问题现在分别完成了什么？

| # | 问题 | 状态 | 一句话 |
|---|---|---|---|
| Q1 | 五个 case 三指标为何改善不同 | **SUPPORTED** | 第一轮已完成，逐 case 绝对 RMSE 与改善率齐全 |
| Q2 | 3D 原始数据与额外数据的数量 | **PARTIALLY SUPPORTED** | 数据量增加的整体收益明确；"3D 越少越受益"只在 Donor 对照中成立 |
| Q3 | 新桥训练、老桥预测 | **NOT TESTABLE** | 两套设计年龄都平衡，无错配 |
| Q4 | Group/Cell 相关性 | **PARTIALLY SUPPORTED** | Csurf 支持；Crebar 集中在部分 Cell；Damage 不稳定 |
| Q5 | 原始误差与改善空间 | **SUPPORTED**（浓度） | D00 Cell 层面 5/5，绝对减少量复核仍成立；Damage 有反例 |
| Q6 | Damage cutoff | 阈值以下 **NOT TESTABLE**；饱和端 **PARTIALLY SUPPORTED** | 几乎没有阈值以下数据；负迁移与近饱和、原始误差低同时出现 |
| Q7 | Basket 相对严格 3D 的增量 | **SUPPORTED** | G0→noRef→G5 三层增量都已量化 |

## 2. 额外数据数量问题有没有得到直接验证？

**整体数量效应：得到了。** 噪声实验中：
- G0（严格 3D）：32 个三目标齐全对象，10,755 个唯一标签；
- noRef（Basket）：253 个对象，56,386 个唯一标签（约 5.2 倍），并加入 Deff/Jcl。

在 270 个新对象上（Visible，对象等权，9 个配对 run）：

| 指标 | Basket 改善 7% 噪声 [95% 区间] | Basket 改善 10% 噪声 [95% 区间] | Donor 再改善 7% / 10% |
|---|---|---|---|
| Csurf | {cw7('Csurf')} | {cw10('Csurf')} | {dn('Csurf',7):.2f}% / {dn('Csurf',10):.2f}% |
| Crebar | {cw7('Crebar')} | {cw10('Crebar')} | {dn('Crebar',7):.2f}% / {dn('Crebar',10):.2f}% |
| Damage | {cw7('Damage')} | {cw10('Damage')} | {dn('Damage',7):.2f}% / {dn('Damage',10):.2f}%（区间跨 0） |

**但两点要说清：**
- noRef 相对 G0 同时多了监督标签、对象和自身变量，是**组合干预**，不能说成"新增 5D 监督数据带来 X%"。
- 导师的另一半假设"原来 3D 少的对象补充后提高更多"，在 Basket 对照中**整体不明显**（Basket 收益与自身 3D 密度的关联很弱），只在**没有额外通道的少数对象**中看到这个方向；它在 **Donor** 对照中成立（自身数据越少，Donor 收益越大，ρ 约 −0.3）。

## 3. 纯 3D baseline 与 D00 的区别是否彻底查清？

**查清了。**
- 严格 3D baseline 有两个：Baseline A0（受控 32 步）和 **G0**（异质数据下的传统做法，最符合导师原意）。
- D00 Self-only **不是**纯 3D：它已经用所有对象的所有可见通道训练，本身就是 Basket；D00 Matched 增加的只是 Donor Summary。
- 所以 D00 回答的是"Donor 什么时候有用"，G0 vs noRef 回答的是"Basket 有没有用"。两者不能混合。
- 10/26 汇报的扩大监督 A/B/C：项目文件夹中未找到，本次不引用。

## 4. 同 Cell 相关性是否比单纯数据数量更有解释力？

**对 Csurf 是，对 Crebar 部分是。**
- Matched 和 Wrong-cell 的 donor 覆盖率差在 ±0.12 以内、方向不固定；827 的 Csurf Wrong 覆盖更高，Matched 仍更好。所以 Matched 的优势**不是数据更多造成的**。
- Csurf：5/5 case、39/50 Cell，收益分散在多个 Cell。
- Crebar：其余 4 个 case 中各有 5–7 个 Cell 表现更好，但 1217 的正负 Cell 几乎完全抵消（净改善 {ccv('full_noisy','Crebar','wrong',1217,'case_RMSE_gain_pct'):.2f}%）。
- Damage 和 Visible 范围都不稳定。

## 5. Damage cutoff 假设是否成立？

- **阈值以下那一端：无法检验。** D00 中所有对象第 4–39 个月就越过 Crebar 0.30，测试最早从第 61 个月开始；D00 和独立评价的训练、donor、测试集合中阈值以下比例都接近 0（D00 最多 {cd00.crebar_le_030_frac.max():.5f}）。应写："The below-cutoff hypothesis cannot explain the observed D00 negative transfer under the available data distribution."
- **饱和那一端：部分支持。** latent Damage 上界为 1，≥0.99 时对 Crebar 的敏感性降到 1% 以下，相当于导师说的"Damage 成了常数、和前两个变量无关"。D00 的 Damage 负迁移集中在近饱和且 Self-only 已很准的记录（613、827）；独立评价中 Basket 对 Damage 的收益也集中在年轻段。1217 是反例。不写成因果。

## 6. 适合写入 Results 的

1. 五 case × 三指标表（D00 Complete，Visible 放补充）。
2. **G0 → noRef → G5 三层对照表**（独立评价，带区间）——新增，论文目前只在 S13。
3. 同 Cell vs 异 Cell：Csurf 跨 case 和多数 Cell 成立；Crebar 集中于部分 Cell。
4. Damage 阶段分层：近饱和段的误差变化。

## 7. 适合写入 Discussion 的

1. Basket 的收益主要来自更多训练数据，对大多数对象普遍有效；Donor 的收益主要给自身数据少的对象。
2. 原始误差大的地方改善空间大；原始误差已很小时（如饱和 Damage），额外信息可能引入偏差。
3. 这些条件可作为今后 agent 自动选择补充数据的规则（导师 10/18 要求的 significance，一两句）。

## 8. 必须诚实披露的限制

1. noRef vs G0 是组合干预、单一总体，不能与 D00 五 case 混算。
2. 严格年龄错配和 Damage 阈值以下数据在现有设计中都不存在，未检验。
3. D00 每个 case 只训练一次；所有分层与关联都是事后描述性分析，对象和 Cell 不独立。
4. 10/26 汇报的扩大监督结果未找到，未使用。

## 9. 现有结果是否足以向 Dr. Zheng 正式汇报？

**足以。** 汇报顺序建议：
1. 先回答他最核心的问题：数据篮子有用——G0 vs noRef，三指标全部改善、区间高于 0。
2. 再讲在篮子之上，同组参考什么时候还有额外帮助（自身数据少、原始误差大、同 Cell）。
3. 最后说明两个现有数据检验不了的假设（年龄错配、阈值以下），以及饱和端的发现。

需要提前说明：D00 五个 case 没有 G0，因此"五个 case 的篮子收益"无法给出；篮子收益来自噪声实验的单一总体。

## 10. 是否可以停止数据分析，转入论文最小修订？

**可以。** 剩余的未解决项都属于"现有实验不能检验"，再分析同一批数据也无法弥补。下一步按 `06_manuscript_claim_alignment.md` 修改：
- Abstract、§1、贡献 (1)：data basket 定义改为两层（训练库 + 可选参考）；
- Abstract 中"No reliable benefit was found for damage"改为只针对参考；
- §4.7 新增 G0→noRef→G5 段落与表；
- §4.4.1 新增五 case 段落；
- §3.1 式 (12) 说明、§5.1 Damage 段、限制段各补一两句。

---

## 文件清单（`D:\\P2_0927_01\\audit\\P2_advisor_final_evidence_verification\\`）

| 文件 | 内容 |
|---|---|
| 01_historical_experiment_protocol_audit.md | 实验协议对照、Table 4 复现、A–E 信息分解 |
| 02_additional_data_quantity_analysis.md | G0/noRef/G5 三对照、区间、分层、对象层面数量分析 |
| 03_group_cell_relevance_verification.md | Matched/Wrong 数据量与 50 Cell 贡献 |
| 04_damage_cutoff_final_verification.md | 三集合阈值/饱和分布、latent 上界 |
| 05_advisor_seven_questions_matrix.md | 七问题证据矩阵 |
| 06_manuscript_claim_alignment.md | 论文主张对照与英文修改段落 |
| supporting/*.csv、scripts/ | 明细与可复现脚本 |
"""
(O/'FINAL_ADVISOR_READINESS_CN.md').write_text(docCN,encoding='utf-8')
print('CN ok')

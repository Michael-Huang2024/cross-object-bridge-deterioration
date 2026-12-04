# 00 预注册规则（Q4 Final Frozen-Model Relevance Verification）

写入时间：2026-10-28。写入前只做了**仅输入层面**的可行性统计（候选异 Cell donor 能否在数量与中位陈旧度上匹配；不涉及任何模型预测或误差）：按"逐 donor 最近陈旧度"贪心分配时，查询级别 ±3 月匹配率约 65%–68%，精确中位数匹配约 17%–24%。
**本文件写入后不得修改**；新反事实推理（X-real、X-slot、Y2）在本文件写入之后才运行。复现 A、D 先于新推理；若 A、D 不能逐点复现则停止。

继承：冻结模型、测试缓存、20 维 donor summary 结构、确定性推理设置、Visible 定义与 `audit/P2_damage_frozen_counterfactual` 完全相同（S/A/D 已逐位复现）。所有新条件都使用**同一个 Matched best.pt**，只替换 20 维参考向量。

## 1. 评价范围与指标
- 主要评价：D00 **Complete-grid**（全部测试位置）。同时报告 **Visible**（final_observed[对象, origin+h, 通道]），两者分开，绝不混合。
- 每个 seed × 目标 × 范围 × 查询集合报告：绝对 RMSE（每个条件）、配对 ΔSSE、ΔMSE、RMSE reduction、正/负 seed 数。
- 定义：**ΔSSE = SSE(counterfactual) − SSE(original Matched A)**；ΔSSE > 0 表示原始 Matched 更好（即同 Cell 参考有优势）。ΔMSE = ΔSSE / 位置数。RMSE reduction = RMSE(counterfactual) − RMSE(A)。
- 每查询的 ΔSSE 为该查询 3 个 horizon 的平方误差之和的差（同一目标）。

## 2. 同 Cell 优势是否保留（探索性证据等级）
总体统计量：五个 seed 的 ΔMSE 等权平均。**分层 Cell bootstrap**：每个 seed 内部对该 seed 的 10 个测试 Cell 有放回抽样（Cell 内全部查询窗口整体进入），各 seed 独立抽样后取五个 seed ΔMSE 的平均；2000 次，numpy default_rng(20261028)，95% 百分位区间。不把 Cell 内窗口当独立样本，不把 50 个 Cell 解释成 50 次独立训练。
- **Strong directional support**：≥4/5 seed 的 ΔSSE > 0，且总体 bootstrap 区间下界 > 0。
- **No consistent advantage**：≤2/5 seed 的 ΔSSE > 0，或总体点估计 ≤ 0，或第 3 节判为 Disappeared/reversed。
- **Mixed evidence**：其余情形（方向不一致或区间跨 0）。
- 判定顺序：先 No consistent，再 Strong，其余 Mixed。上述等级为探索性证据等级，不是因果证明。必须同时列出逐 seed 绝对 RMSE。

## 3. 优势保留 / 减弱 / 消失（比例阈值，运行前固定）
参考 = 同一查询集合上原始 D 相对 A 的总体 ΔMSE（D−A）。R = 总体 ΔMSE(X−A) / 总体 ΔMSE(D−A)。
- 若参考 ≤ 0：记为"该子集上原始对照即无同 Cell 优势"，只报告 X 的方向，不做保留/减弱判断。
- **Retained**：R ≥ 0.67，且 ≥4/5 seed ΔSSE(X−A) > 0。
- **Attenuated**：总体 ΔMSE(X−A) > 0 且 R ≥ 0.25，但不满足 Retained。
- **Disappeared/reversed**：R < 0.25（含 ≤ 0）。

## 4. Task X-real（主要实验）：真实异 Cell donor 覆盖匹配
- 候选池：与目标同一分区（test）、**Cell ≠ 目标 Cell** 的全部对象（每 seed 90 个）。时间对齐与原 D 组相同：每个候选对象在通道 j 上取 ≤ 预测起点的最近一次可见观测，且须在 [origin−59, origin] 内（陈旧度 = origin − t ≤ 59）。所有中位数由这些真实可见观测按原规则（训练输入统计量标准化后取中位数）计算；不复制、不虚构、不插值、不使用未来数据。
- 逐通道构造：通道 j 在 A 中 donor 数 k_j = 0 → X-real 该通道也无 donor（编码 0,0,1,1，与 A 相同）。k_j > 0 → 从候选池选 k_j 个不同对象，使 donor 数相同、缺失标记相同、**中位陈旧度相同**：
  1. 精确：寻找使中位陈旧度与 A 完全相等的 k_j 个候选（k 奇数：取一个陈旧度=中位数的候选，其余一半 ≤、一半 ≥；k 偶数：取一对 x ≤ y 且 x+y = 2×中位数，其余一半 ≤x、一半 ≥y），在可行集合内最小化逐 donor 陈旧度绝对差之和；
  2. 若精确不可行：逐 donor 最近陈旧度分配（不放回），若 |中位陈旧度差| ≤ 3 个月（编码差 ≤ 0.05）记为容差匹配；
  3. 否则该通道 unmatched。
  - 等距候选之间用 numpy default_rng(seed×100000 + 查询行号) 随机打破平局；**选择过程不使用任何相似度、真值或测试误差**。
  - 各通道独立选择 donor：不同通道的 donor 可来自不同对象/不同 Cell（每通道 ≤9 个）。这是与原"同一 9 对象篮子"结构的差异，报告中写明。
- 查询级别：所有 k_j>0 的通道都精确 → exact；都至少容差匹配 → tolerance；任一通道 unmatched → unmatched（保留原查询并标记，不进入主结果）。A 中全部通道无 donor 的查询，X-real 与 A 相同（记为 trivially matched，ΔSSE ≡ 0），主结果包含它们，另报告"informative"子集（≥1 个通道有 donor）。
- 主结果仅在 exact + tolerance 查询上计算；另报告 exact-only 子集。用分布比较（年龄段、Cell、Damage 阶段、Self-only 误差、原 D−A 差）说明该子集是否有代表性。

## 5. Task X-slot（辅助）：固定 15 维的受控输入
- 保留 A 的 5 个数量、5 个陈旧度、5 个无 donor 标记；只替换 5 个中位数槽。通道 j：A 无 donor → 不替换（保持 0）；A 有 donor 且原 D（wrong basket）有 donor → 用 D 的中位数；A 有、D 无 → 若 X-real 该通道已匹配则用 X-real 中位数，否则该查询标记 "X-slot incomplete"，不进入 X-slot 主结果（保留记录）。不凭空填值。
- 标注：**Controlled feature-slot intervention, not necessarily a naturally realizable donor configuration.** 只用于判断"固定覆盖编码下，参考数值本身是否影响预测"，不得替代 X-real 的工程结论。

## 6. 训练分布支持度
对 X-real、X-slot（及 Y2）的新 20 维参考，与该 seed 实际训练行的 matched_basket 参考比较：(a) 每通道中位数槽是否落在训练值 [P0.5, P99.5] 内；(b) 20 维最近邻距离（到训练参考）超过 A 测试参考最近邻距离 P99 的比例。超过 5% 的查询越界时在报告中标注。

## 7. Task Y（连续相似性）
相似度只用预测起点及以前可见信息（工程可用），固定如下：
- **S_hist(i,d)**（主）：目标 i 与 donor d 在 [origin−59, origin] 内**都有可见观测**的通道集合 C；对每个 c 取两者窗口内可见值（训练输入统计量标准化）的均值；S_hist = −sqrt(mean_c (均值_i,c − 均值_d,c)²)。C 为空 → similarity unavailable。
- **S_cfg(i,d)**（辅）：−(|ΔCoverThickness|/训练SD + 1[EnvironmentClass 不同] + 1[MaterialClass 不同])。总是可得。
- 篮子相似度 = 该查询所有 donor 对象（跨通道去重）的相似度均值（S_hist 只对可得的 donor 求平均；全部不可得则该查询不可得）。
- **Y1（描述，无新推理）**：对 A、D、X-real 篮子计算相似度；在每个 seed 内用 Spearman 相关描述 Δsim 与 ΔSSE 的关系（D vs A：Δsim = sim(A) − sim(D)，对 ΔSSE(D−A)；X-real vs A 同理），另给偏相关（控制 Self-only 查询 SSE、|donor 数差|、|中位陈旧度差|）。只描述，不做独立样本检验。
- **Y2（新推理，主相似度 S_hist）**：仅在 X-real **exact 或 tolerance** 查询中。保持 X-real 已选 donor 的每个陈旧度值不变，对每个 donor 位置，备选 = 同陈旧度、异 Cell、S_hist 可得的候选（同一通道内不放回）。High = 每位置取最相似者，Low = 取最不相似者；若某位置无可得备选则该查询无效；高低两组篮子平均 S_hist 必须严格不同。数量、缺失结构、陈旧度编码与 X-real 完全相同，同一 Matched checkpoint 预测。另以 S_cfg 做同样构造（Y2-cfg，辅助）。
  - **充足性**：某 seed 有效 Y2 查询 < 500 或覆盖 < 3 个测试 Cell → 该 seed 记为 insufficient，不推理；若 ≥3 个 seed insufficient，则 Y2 整体停止并报告比例。不放宽规则、不扩大样本。
  - Y2 判读：ΔSSE(Low − High) > 0 表示更相似的 donor 更好；用第 2 节同样的 seed 计数 + Cell bootstrap 等级。
- **Y3（事后诊断，不可作为工程选择依据）**：用完整模拟 latent 计算 S_latent(i,d) = −RMS（5 通道、[origin−59, origin]、训练输入统计量标准化）的 latent 差；与 Y1 同样描述其与 ΔSSE 的关系。单独列出。

## 8. 分层（描述性）
- 目标自身观测：主分层 = 目标对象是否测量该目标变量（variable_measured）；辅分层 = 目标在 [origin−59, origin] 内是否有该变量可见观测。报告各层 ΔSSE(D−A)、ΔSSE(X-real−A)。
- 年龄段（1–240、241–480、481–720，按 origin+h）、Cell、对象：仅描述，不做独立样本显著性检验。

## 9. 复现与停止
- 先重跑 A、D，要求与 `audit/P2_damage_frozen_counterfactual/counterfactual_predictions/seed_<s>_{A,D}.npz` 及正式 matched 预测逐点差 < 1e-4 且 RMSE 差 < 1e-6；否则停止新反事实计算。
- 结论统一写成"在本实验条件下……"。不论结果是否支持假设，报告后停止；不训练、不扩大 seed、不修改论文正文。

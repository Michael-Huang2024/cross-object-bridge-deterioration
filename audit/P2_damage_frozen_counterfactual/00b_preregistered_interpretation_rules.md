# 预先写定的判读规则（在运行 B/C/D/E/F 之前写入）

写入时间：2026-10-28（S/A/W 复现已通过、输入分布检查已完成；B/C/D/E/F 尚未运行）。
本文件写入后不再修改；报告中若与本规则不一致，以本文件为准。

## 1. 术语
- 总差别 = RMSE(A) − RMSE(S)（正值表示 Matched 比 Self-only 差）。
- **模型差异部分** = RMSE(B) − RMSE(S)：Matched 与 Self-only 两个独立训练的模型在都不提供 donor 时的差别。它包含训练长度、checkpoint 选择、随机初始化后的训练轨迹等所有训练差异，**不能**直接写成"早停造成"。
- **测试时 donor 输入的直接作用** = RMSE(A) − RMSE(B)：只说明已训练的 Matched 模型在测试时对 donor 输入的依赖，**不能**说明 donor 在训练期间的作用。
- Damage 通道部分 = RMSE(A) − RMSE(C)（正值表示 Damage donor 槽位使误差变大，即"捣乱"；负值表示"帮忙"）。
- 相关性部分（模型固定）= RMSE(D) − RMSE(A)（正值表示换成异 Cell 参考后误差变大，即同 Cell 参考在模型固定时更有用）。
- 同样的分解用 SSE 计算（SSE 可精确相加）：ΔSSE_total = ΔSSE_model + ΔSSE_donor，并给出各部分占 ΔSSE_total 的比例。

## 2. 每个 seed 的 Damage（Complete，RMSE 口径）判读
- |模型差异部分| ≥ 2 × |测试时 donor 输入的直接作用| → "在本实验条件下，主要随模型差异（两个独立训练的模型之差）改变"
- |测试时 donor 输入的直接作用| ≥ 2 × |模型差异部分| → "在本实验条件下，主要随测试时 donor 输入改变"
- 其他 → "在本实验条件下，两者共同作用"
- 结论一律写成"在本实验条件下……"，不得写成已证明的因果。

## 3. 条件 B 的分布限定
- 若某 seed 训练查询（实际训练行，cache_rows）中"5 通道全部无 donor"的比例 < 1%，则该 seed 的 B 只作参考，标注"可能超出训练分布"，该 seed 的主要结论以 C 为准。
- 输入检查结果：613 3.20%、827 2.02%、1031 **0.81%**、1217 4.71%、1459 1.24%（实际训练行）。因此 **1031 的 B 标注为"可能超出训练分布"**，1031 的主要结论以 C 为准。
- Damage 通道无 donor（条件 C 的情况）在训练行中占 11.0%–20.5%，C 不超出训练分布。

## 4. 条件 C、D
- C 与 A 之差判断 Damage donor 通道本身帮忙还是捣乱（按 Complete、Visible、S1、S2 分别报告）。
- D 与 A 之差判断模型固定时同 Cell 与异 Cell 参考的差别；同时在"覆盖匹配子集"（Damage donor 数相同且陈旧度差 ≤ 6 个月；两者均无 donor 视为匹配）上比较 A 与 D。

## 5. checkpoint 对照（E、F）
- 对 Damage 为负迁移（RMSE(A) > RMSE(S)，Complete）的 seed：若 E（Matched last.pt，donor 输入不变）的 Damage 测试 RMSE 比 A 明显下降——定义为 RMSE(A) − RMSE(E) ≥ 0.5 × (RMSE(A) − RMSE(S))，即至少缩小一半负迁移——则判为"支持 checkpoint 选择影响 Damage"；否则判为"不支持"。
- 这仍是单 seed、单次训练的证据，不得写成普遍结论。
- F（Self-only last.pt）用于对照：若 F 相对 S 也有同方向同量级变化，则 E 的变化不能只归于 Matched 的 checkpoint 选择。

## 6. 停止条件
B/C/D/E/F 完成后，无论结果能否解释正负差异，写报告并停止，不自动设计新实验。

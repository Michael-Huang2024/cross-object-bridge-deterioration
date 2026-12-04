# 06 P2_1020 论文主张与实验实现对照

不修改 Word；以下为建议。英文数字均来自本目录 CSV。

## 1. 可以保留

| 位置 | 内容 | 依据 |
|---|---|---|
| §4.1–4.2 | Baseline A1 vs A0 结果 | 不受本次影响 |
| §4.3 Table 6、S9 | D00 三指标数字 | 第一轮逐项复现 |
| §4.7、Fig. 9–11 | G5 vs noRef 独立评价 | 本轮 42 个已发表区间逐位复现 |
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

> Relative to the strict three-target comparator G0, which used only the three target channels of the 32 training objects that measured all targets, pooling all partial records (noRef: 253 objects and 56,386 unique labels instead of 10,755) reduced object-equal RMSE on the 270 new objects by 7.61% and 7.54% for C_surf, 9.76% and 8.34% for C_rebar, and 10.56% and 8.56% for Damage at 7% and 10% concentration noise, with all six conditional group-bootstrap intervals above zero (Table X). The same-group reference then added 2.56%–5.24% for the concentrations but had no reliable effect on Damage. Because noRef differs from G0 in supervised labels, training objects, and own input variables at once, this contrast measures the combined value of pooling rather than that of any single source.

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

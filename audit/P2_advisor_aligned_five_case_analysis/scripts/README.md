# 可复现脚本（P2 advisor-aligned five-case analysis）

只读分析：不训练、不推理、不生成新数据、不修改 `outputs\` 或 Word 文件。

## 运行环境
Python ≥3.11，numpy、pandas、scipy、tabulate。

## 路径
- `P2_ROOT`：项目根目录（默认读取只读副本；在本机运行时设为 `D:\P2_0927_01`）
- `P2_AUDIT_OUT`：输出目录（默认 `../out`）

```
set P2_ROOT=D:\P2_0927_01
set P2_AUDIT_OUT=D:\P2_0927_01\audit\P2_advisor_aligned_five_case_analysis\rerun
```

## 运行顺序
1. `s0_input_manifest.py`：输入文件 SHA-256
2. `s1_reproduce.py`：配对/索引核查，复现 Table 6 与 Supplementary Table S9（四个评价范围）
3. `s2_analysis.py`：case、年龄段、Cell、Damage 阶段、对象级指标
4. `s3_associations.py`：case / 年龄段 / 对象层面的描述性关联；Top/Bottom 3
5. `s4_checks.py`：激活时间、评价范围组成、Matched vs Wrong、绝对改善复核
6. `s6_crosscheck.py`：与历史 stage6 文件交叉核对
7. `s5_render.py`：从以上 CSV 生成全部 Markdown 报告（报告中的数字均由此脚本从 CSV 读取）

## 口径
- 目标月份索引 = `forecast_origin + h`（0 起），年龄 = 索引 + 1。
- RMSE：同一 case 内三步残差合并开方；改善率 = 100×(Self − Matched)/Self，逐 case 计算后再平均。
- Visible = `frozen_masks.final_observed[对象, origin+h, 目标通道]`。
- Damage 阶段按目标时刻 latent：S0 = 0，S1 = (0, 0.99)，S2 = ≥0.99。
- Cell 关联：每个 case 内对 10 个测试 Cell 做 Spearman，再汇总；不当作 50 个独立样本。

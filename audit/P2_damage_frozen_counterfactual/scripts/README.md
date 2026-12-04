# P2 Damage frozen-model counterfactual — scripts

仅推理，不训练、不微调、不改 checkpoint、不重建数据/划分；只写入 `D:\P2_0927_01\audit\P2_damage_frozen_counterfactual\`。

## 环境
训练时的 `C:\Python314\python.exe` 已缺少全部依赖（用户 site-packages 目录已不存在）。本次使用：

```
D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe
```
（Python 3.11.9，torch 2.11.0+cu128，pytorch_forecasting 1.8.0，numpy 2.4.6，pandas 3.0.3，RTX 4060）。S/A/W 复现与正式预测逐位相同（最大逐点差 0.0），见 `00_environment_and_reproduction.md`。

## 运行顺序（在本目录下执行；PowerShell）
```
$PY = 'D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe'
& $PY -X utf8 -B s0_env_reproduce.py   # 环境、sha256、S/A/W 复现门槛（不通过则 exit 2，后续脚本拒绝运行）
& $PY -X utf8 -B s1_input_check.py     # 无 donor 编码核查、训练分布比例、D 的覆盖匹配子集
#  (人工) 写入 ..\00b_preregistered_interpretation_rules.md —— 在 s2 之前
& $PY -X utf8 -B s2_counterfactual.py  # B/C/D/E/F 推理（检查复现通过且规则文件存在）
& $PY -X utf8 -B s3_analysis.py        # 02/03/04/05 CSV
& $PY -X utf8 -B s4_render.py          # 00/01 markdown
& $PY -X utf8 -B s5_integrity.py       # 正式预测与 best.pt 未被改动
```

## 文件
- `common.py`：路径、条件定义（S/A/B/C/D/W/E/F）、与 evaluate.py 相同的确定性设置与推理数据路径。
- `adapter.py`：D5\adapter.py 的逐字节副本（sha256 7075da45…），未改动。
- 条件 C：在 `cache['matched_basket']` 上把 Damage 的 4 个槽（索引 4、9、14、19）设为 0、0、1、1。
- Visible 口径：`final_observed[object, origin+h, channel]`，h=1..3，channel 2/3/4（与前一轮审计 `actual_visible` 相同）。
- Damage 分阶段：`latent[object, origin+h, 4]`；S1 = 0<D<0.99，S2 = D≥0.99（测试集中没有 D≤0 的位置）。
- 真值：正式 predictions.npz 中的 `truth`（与 evaluate.py 相同的完整网格 noisy 真值）。

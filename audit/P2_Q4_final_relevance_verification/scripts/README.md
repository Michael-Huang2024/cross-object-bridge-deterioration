# P2 Q4 Final Frozen-Model Relevance Verification — scripts

仅推理；不训练、不新增模拟数据/checkpoint/seed；只写入 `D:\P2_0927_01\audit\P2_Q4_final_relevance_verification\`。
所有新条件使用各 seed 冻结的 **Matched best.pt**，只替换 20 维参考向量。

## 环境
```
D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe
```
训练时的 C:\Python314 环境依赖已缺失，A/D/S 在本环境中逐位复现，见 `01_reproduction_audit.md`。

## 运行顺序（PowerShell，在本目录下）
```
$PY = 'D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe'
# 0. 预注册规则 ..\00_preregistered_rules.md 已先于下列推理写入
& $PY -X utf8 -B q0_reproduce.py   # A、D 逐点复现（失败 exit 2）
& $PY -X utf8 -B q1_build_x.py     # X-real / X-slot 参考构造、来源审计、匹配质量、训练分布支持
& $PY -X utf8 -B q2_infer_x.py     # X-real / X-slot 推理
& $PY -X utf8 -B q3_y2.py          # Y2 高/低相似度 donor 构造、充足性判定、推理（S_hist 主，S_cfg 辅）
& $PY -X utf8 -B q4_analysis.py    # 配对 ΔSSE、Cell bootstrap、预注册等级、Y1/Y3、分层 → 02/03/04/05
& $PY -X utf8 -B q5_render.py      # 01、06、输入文件映射
```

## 文件
- `common.py`、`adapter.py`：沿用上一轮（adapter 为 D5 原文件逐字节副本）；新增 `load_model`、`infer_ref`、`save_pred`。
- `sim.py`：预注册相似度 S_hist、S_cfg、S_latent（仅 Y3 事后）。
- 随机状态：X-real 平局 `default_rng(seed*100000+raw_query_row)`；Y2 平局 `+7`（hist）/`+11`（cfg）并加 uniform(0,1e-9)；bootstrap `default_rng(20261028)`，2000 次。
- Donor 索引：`../donor_indices/seed_<s>_X.npz`（X-real/X-slot 参考、逐通道 donor 对象号/月份、状态）、`seed_<s>_Y2_{hist,cfg}.npz`。
- 预测：`../predictions/seed_<s>_{A,D,Xreal,Xslot,Y2hist_high,Y2hist_low,Y2cfg_high,Y2cfg_low}.npz`。
- 原始文件映射与 sha256：`../supporting/input_file_map_sha256.csv`。

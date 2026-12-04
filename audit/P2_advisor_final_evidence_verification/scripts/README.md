# 可复现脚本：P2 final advisor evidence verification

只读：不训练、不推理、不改数据和 Word。Python ≥3.11，numpy、pandas、scipy、tabulate。

环境变量：
- `P2_ROOT`：项目根目录（本机运行设为 `D:\P2_0927_01`）
- `P2_AUDIT1`：第一轮输出目录（`D:\P2_0927_01\audit\P2_advisor_aligned_five_case_analysis\supporting`；脚本读取其中的 s2/s3/s4 与 02/03 CSV，02/03 位于上一级目录，可复制到同一处）
- `P2_AUDIT2_OUT`：本轮输出目录

运行顺序：
1. `v0_input_manifest.py` 输入哈希
2. `v1_training_information.py` 复现 Table 4，分解 noRef 相对 G0 增加的信息（A–E），训练标签年龄构成
3. `v2_independent_basket.py` 独立评价三对照、分层、对象层面数量分析（先核对 54 个配对值）
4. `v3_bootstrap_basket.py` 用原 1000 组权重复现已发表 G5/noRef 区间，再计算 noRef/G0 区间
5. `v4_cells_cutoff.py` D00 50 个 Cell 的 ΔSSE 贡献；donor 观测时刻 Crebar 阈值；latent 上界；独立评价阈值/饱和分布
6. `v5_render.py` 由 CSV 生成全部报告

口径：独立评价主范围 = Visible、对象等权（先对象内合并 h6/12/24，再对象等权开方），9 个配对 run 的改善率取均值；区间为条件于冻结模型的全局组 bootstrap，未做多重比较校正。

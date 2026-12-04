# 00 环境与复现核对

## 1. 运行环境

**与任务书的偏离（必须说明）**：任务书要求使用训练时环境 `C:\Python314\python.exe`（torch 2.13.0+cu126）。本次检查时该解释器的 site-packages 只剩 pip，训练时实际加载包的用户目录 `C:\Users\micha\AppData\Roaming\Python\Python314\site-packages` 已不存在，因此无法使用原环境。改用本机已有的 `D:\论文2-A Data Engineering\P2_717\.venv311`（pytorch_forecasting、numpy、pandas 版本与训练/独立评估记录一致，torch 版本不同）。是否可用以第 3 节的复现门槛判定；该环境通过且逐点差为 0.0，所以继续执行。本次没有安装、修改任何环境。

| 项目 | 本次运行 | 训练时记录（D5/hardware_environment.json，独立评估 runtime_versions.json） |
|---|---|---|
| Python | 3.11.9（D:\论文2-A Data Engineering\P2_717\.venv311\Scripts\python.exe） | 3.14.5（C:\Python314\python.exe） |
| torch | 2.11.0+cu128（CUDA 12.8，cuDNN 91900） | 2.13.0+cu126（CUDA 12.6） |
| pytorch_forecasting | 1.8.0 | 1.8.0 |
| lightning | 2.6.5 | 未记录 |
| numpy / pandas | 2.4.6 / 3.0.3 | 2.4.6 / 3.0.3 |
| GPU | NVIDIA GeForce RTX 4060 | NVIDIA GeForce RTX 4060 |

确定性设置与 evaluate.py 相同：CUBLAS_WORKSPACE_CONFIG=:4096:8，TF32 关闭，cudnn.deterministic=True，benchmark=False，use_deterministic_algorithms(True, warn_only=True)，float32 matmul precision highest，batch_size=128，shuffle=False，num_workers=0；adapter.py 为原文件逐字节复制（sha256 一致）后 import。

## 2. sha256 核对

fixed_checkpoint_manifest.csv 自身 sha256 与 .sha256 文件一致。15 个 best.pt 全部与清单一致：True。last.pt 没有冻结清单，只记录本次读取时的 sha256（supporting/s0_checkpoint_sha256.csv）。

| seed | method | file | sha256 | match |
|---|---|---|---|---|
| 613 | self_only | best.pt | 401c24e0cf22a630a2eee6d6cbe29a5cfb20536489f6220256199b33e8b7c041 | True |
| 613 | self_only | last.pt | 416dded1c73cc2365a74b77aeded11f17a964e54c9ac2325fb91f4145d09f72f | 无冻结清单 |
| 613 | matched_basket | best.pt | ed1a4efba1ed6b879b3c7879d2b6f4a647623e458b4515d1ebaf29209f04678e | True |
| 613 | matched_basket | last.pt | db07800d05e2819e71fede9e3ea1636c44846efdcea5f996720adfe76ba17e18 | 无冻结清单 |
| 613 | wrong_basket | best.pt | 1be4bee1f982a3dd88875603485a199324742326f39cf4a456c13b275be60e28 | True |
| 613 | wrong_basket | last.pt | 40421f32ed4d84aca0c3c791a7c33681460f88bad4c31a0a58e3de8f2c62291f | 无冻结清单 |
| 827 | self_only | best.pt | 086c9e4eab6f5edac56ea16913359cabf3f871678ff4693aae224eea7a9a1e7e | True |
| 827 | self_only | last.pt | 85848589a70399ec64f8e70301cedac660031888016d85be9170e4042355ba04 | 无冻结清单 |
| 827 | matched_basket | best.pt | 7dce3281e3fdf6ee71cb9afdf271aa36a365ad83aebcc3311b7097bdae6fc24e | True |
| 827 | matched_basket | last.pt | b45094ac7a24614bebe9d939fc00235758664526508c7217ac8ab182cab3f62d | 无冻结清单 |
| 827 | wrong_basket | best.pt | 441226650e6f5e4d6877c6eca40c4994802faa1b0187248f72cfdb2b45cb5d4a | True |
| 827 | wrong_basket | last.pt | c1bacc432e7370dc09346768dd0b595224543176780a9383aa780f971e3e2217 | 无冻结清单 |
| 1031 | self_only | best.pt | 86b996bcfa4d90bf58abc81264d10e7123cffd7791b5dce8e865d93d5ddf3d8a | True |
| 1031 | self_only | last.pt | 398c7839b4d52e02f23f7fcd0aae803afacd6c6b1b823b485911bdae8edd1d63 | 无冻结清单 |
| 1031 | matched_basket | best.pt | fe98d89d1d304dd498be0ae1d33942647ef9bbbd42c0c960e36f42f142990fd6 | True |
| 1031 | matched_basket | last.pt | 65d15d9e8490ab10f018f1533eb3e8882f380691e9d4926d22989af25bcf4bb7 | 无冻结清单 |
| 1031 | wrong_basket | best.pt | cba82cbdd85a190e9d633819e17c058e781b44d40de0993ff98274dc52467e74 | True |
| 1031 | wrong_basket | last.pt | c5162f125f9f03c9e345d34614d2fe7b1d35e7ba6a7fb2e540685e48eefb7306 | 无冻结清单 |
| 1217 | self_only | best.pt | 7b91e98251e3823ae6aead874713bc99b51028373676b57373b30206a0b107c1 | True |
| 1217 | self_only | last.pt | 20b75e8e774b970e36a5300f97e36a4183c80468f2f9b12643ef5d44e7cb768d | 无冻结清单 |
| 1217 | matched_basket | best.pt | dec62760ea268592a805a16a1606e635064437a92c4b5284f8ccef56e791ca01 | True |
| 1217 | matched_basket | last.pt | 0dcd8674b3abf4a2041084c3c4c778dfa4171792db4914e8e9727b9a83e3149e | 无冻结清单 |
| 1217 | wrong_basket | best.pt | e64d29348c252584ad98e04b723ff6003ebbf9c65fb9e1290e5c39bdc067a080 | True |
| 1217 | wrong_basket | last.pt | f33ff9a07bcdc4dca09c6d04686113639039955ebf8fa6499178868f53fdcfdb | 无冻结清单 |
| 1459 | self_only | best.pt | 2b9a3626d6c6631bfce3d6a0dc48d0efb0fd06028f47f8975fe8c14a411d78e8 | True |
| 1459 | self_only | last.pt | d920a5695d53c1c693abaaf0460f2e17168bca28376618e146c6fb5083749b33 | 无冻结清单 |
| 1459 | matched_basket | best.pt | 112802e5d87a1c3940fb456aac1dbc81323d2606123490370a9867ed220f2810 | True |
| 1459 | matched_basket | last.pt | 821726bb2707f2eacd7c14d5384cffb39d051ee9cb779295d1bb6f1e85084159 | 无冻结清单 |
| 1459 | wrong_basket | best.pt | c5089449ac0c4a57637592ca47f5444f62116e130dbdd693427b21038aadbe06 | True |
| 1459 | wrong_basket | last.pt | a3238bb3e7d132f3f77e6d878fb2c7d9df91f298a1d6d26c3450cd0b94a5c9a1 | 无冻结清单 |

## 3. S/A/W 复现（门槛：每个 seed、每个指标 Complete 合并三步 RMSE 绝对差 < 1e-6，且最大逐点差 < 1e-4）

结果：**全部通过**。最大 RMSE 绝对差 = 0；最大逐点绝对差 = 0（与正式 predictions.npz 逐位相同）。

| seed | condition | target | formal_RMSE_complete | rerun_RMSE_complete | abs_RMSE_diff | max_abs_pointwise_diff | passed |
|---|---|---|---|---|---|---|---|
| 613 | S | Csurf | 0.157984 | 0.157984 | 0 | 0 | True |
| 613 | S | Crebar | 0.0795167 | 0.0795167 | 0 | 0 | True |
| 613 | S | Damage | 0.0410498 | 0.0410498 | 0 | 0 | True |
| 613 | A | Csurf | 0.147028 | 0.147028 | 0 | 0 | True |
| 613 | A | Crebar | 0.0691442 | 0.0691442 | 0 | 0 | True |
| 613 | A | Damage | 0.0491122 | 0.0491122 | 0 | 0 | True |
| 613 | W | Csurf | 0.164809 | 0.164809 | 0 | 0 | True |
| 613 | W | Crebar | 0.0803554 | 0.0803554 | 0 | 0 | True |
| 613 | W | Damage | 0.0466491 | 0.0466491 | 0 | 0 | True |
| 827 | S | Csurf | 0.177039 | 0.177039 | 0 | 0 | True |
| 827 | S | Crebar | 0.116172 | 0.116172 | 0 | 0 | True |
| 827 | S | Damage | 0.0254366 | 0.0254366 | 0 | 0 | True |
| 827 | A | Csurf | 0.152764 | 0.152764 | 0 | 0 | True |
| 827 | A | Crebar | 0.100917 | 0.100917 | 0 | 0 | True |
| 827 | A | Damage | 0.0287177 | 0.0287177 | 0 | 0 | True |
| 827 | W | Csurf | 0.160736 | 0.160736 | 0 | 0 | True |
| 827 | W | Crebar | 0.106612 | 0.106612 | 0 | 0 | True |
| 827 | W | Damage | 0.0327927 | 0.0327927 | 0 | 0 | True |
| 1031 | S | Csurf | 0.194717 | 0.194717 | 0 | 0 | True |
| 1031 | S | Crebar | 0.0770863 | 0.0770863 | 0 | 0 | True |
| 1031 | S | Damage | 0.0484945 | 0.0484945 | 0 | 0 | True |
| 1031 | A | Csurf | 0.165114 | 0.165114 | 0 | 0 | True |
| 1031 | A | Crebar | 0.0728282 | 0.0728282 | 0 | 0 | True |
| 1031 | A | Damage | 0.0442188 | 0.0442188 | 0 | 0 | True |
| 1031 | W | Csurf | 0.210648 | 0.210648 | 0 | 0 | True |
| 1031 | W | Crebar | 0.0876058 | 0.0876058 | 0 | 0 | True |
| 1031 | W | Damage | 0.051077 | 0.051077 | 0 | 0 | True |
| 1217 | S | Csurf | 0.121887 | 0.121887 | 0 | 0 | True |
| 1217 | S | Crebar | 0.1096 | 0.1096 | 0 | 0 | True |
| 1217 | S | Damage | 0.0781538 | 0.0781538 | 0 | 0 | True |
| 1217 | A | Csurf | 0.12875 | 0.12875 | 0 | 0 | True |
| 1217 | A | Crebar | 0.107006 | 0.107006 | 0 | 0 | True |
| 1217 | A | Damage | 0.0833767 | 0.0833767 | 0 | 0 | True |
| 1217 | W | Csurf | 0.135916 | 0.135916 | 0 | 0 | True |
| 1217 | W | Crebar | 0.107194 | 0.107194 | 0 | 0 | True |
| 1217 | W | Damage | 0.07912 | 0.07912 | 0 | 0 | True |
| 1459 | S | Csurf | 0.177373 | 0.177373 | 0 | 0 | True |
| 1459 | S | Crebar | 0.14197 | 0.14197 | 0 | 0 | True |
| 1459 | S | Damage | 0.048186 | 0.048186 | 0 | 0 | True |
| 1459 | A | Csurf | 0.152548 | 0.152548 | 0 | 0 | True |
| 1459 | A | Crebar | 0.102279 | 0.102279 | 0 | 0 | True |
| 1459 | A | Damage | 0.041109 | 0.041109 | 0 | 0 | True |
| 1459 | W | Csurf | 0.175559 | 0.175559 | 0 | 0 | True |
| 1459 | W | Crebar | 0.119689 | 0.119689 | 0 | 0 | True |
| 1459 | W | Damage | 0.0435072 | 0.0435072 | 0 | 0 | True |

## 4. 反事实条件运行记录

| seed | condition | model | checkpoint_epoch | reference | damage_slots_forced_no_donor |
|---|---|---|---|---|---|
| 613 | B | matched_basket | 9 | self_only | False |
| 613 | C | matched_basket | 9 | matched_basket | True |
| 613 | D | matched_basket | 9 | wrong_basket | False |
| 613 | E | matched_basket | 19 | matched_basket | False |
| 613 | F | self_only | 38 | self_only | False |
| 827 | B | matched_basket | 24 | self_only | False |
| 827 | C | matched_basket | 24 | matched_basket | True |
| 827 | D | matched_basket | 24 | wrong_basket | False |
| 827 | E | matched_basket | 34 | matched_basket | False |
| 827 | F | self_only | 38 | self_only | False |
| 1031 | B | matched_basket | 24 | self_only | False |
| 1031 | C | matched_basket | 24 | matched_basket | True |
| 1031 | D | matched_basket | 24 | wrong_basket | False |
| 1031 | E | matched_basket | 34 | matched_basket | False |
| 1031 | F | self_only | 37 | self_only | False |
| 1217 | B | matched_basket | 12 | self_only | False |
| 1217 | C | matched_basket | 12 | matched_basket | True |
| 1217 | D | matched_basket | 12 | wrong_basket | False |
| 1217 | E | matched_basket | 22 | matched_basket | False |
| 1217 | F | self_only | 27 | self_only | False |
| 1459 | B | matched_basket | 35 | self_only | False |
| 1459 | C | matched_basket | 35 | matched_basket | True |
| 1459 | D | matched_basket | 35 | wrong_basket | False |
| 1459 | E | matched_basket | 45 | matched_basket | False |
| 1459 | F | self_only | 27 | self_only | False |

预测文件：counterfactual_predictions/seed_<s>_<condition>.npz（S、A、W 为本次复现的重跑结果；B、C、D、E、F 为反事实；均含 prediction（反标准化，simulation units）、object_id、forecast_origin、window_id、cell、checkpoint、checkpoint_epoch）。后续分解统一使用本次重跑的 S/A/W（与正式结果逐位相同）。
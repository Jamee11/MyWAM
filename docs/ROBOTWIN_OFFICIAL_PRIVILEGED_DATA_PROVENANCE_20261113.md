# RoboTwin 官方原始数据与 4350 特权数据的对应关系

2026-11-13 UTC。按用户指定的两个目录只读审计；没有重采集、训练或修改数据。

官方原始目录：`/remote-home/jinminghao/DiT4DiT/datasets/robotwin2_official_raw_20261001`。inventory 标识 TianxingChen/RoboTwin2.0、revision `3dc3b798668feb99ac61cc9086d84cbcc3d79186`，Aloha50/Piper37任务、Clean每任务50及Randomized每任务500，共47850条。

派生目录：`/remote-home/jinminghao/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015`。仅Clean4350（Aloha2500、Piper1850），不是全部官方47850。

## 逐条 provenance 及原始 seed.txt 核对

| 类别 | Aloha | Piper | 合计 |
|---|---:|---:|---:|
| official_cache_replay_verified | 2499 | 1809 | 4308 |
| nonstandard_same_original_seed_fresh_expert_plan | 0 | 23 | 23 |
| nonstandard_replacement_seed_fresh_expert_plan | 1 | 18 | 19 |
| 合计 | 2500 | 1850 | 4350 |

本次直接读取87个官方Clean `seed.txt`，以 embodiment/task/source_episode 对应4350条 index。4331条seed相同，19条不相同且全部标记replacement。Aloha唯一替换是place_a2b_left/source_episode33：原seed40→实际1001300。因此不能说全量seed完全对应，也不能把相同seed等同相同轨迹。

索引中的标准复现（seed/action/scene metadata均通过）为Aloha2408、Piper1634，合计4042；其余266条虽标记原缓存动作通过，scene metadata仍不同，另42条为fresh plan。4042也不意味着原官方RGB逐像素复现。

## 实际采集与训练对齐方式

原生采集脚本official_seeded_ea_rsig_v3.py读取官方seed.txt、_traj_data/episode*.pkl并校验包/轨迹hash，用use_seed=True进入官方采集流程，安装oracle hook，在同一次仿真观测中记录新RGB、EEF/qpos、object/goal、contact、segmentation bbox等。校验原动作/相机/endpose/scene，并保留逐episode来源。异常条目的fresh/replacement身份独立保留。

rebuild_official_clean_wrist020.py绑定每个已接受条目的实际cache、实际seed和runtime，验证来源hash，wrist near改为0.02m并重新同步渲染RGB和相机相关监督；该阶段禁止新规划，并与上游已接受轨迹/相机核对。原始官方录制near未知。

因此派生数据不是把新oracle直接贴到下载的旧官方RGB上。4350全部original_rgb_reused=false；RGB/状态/oracle属于实际重放或重采集的同一时间线。TRANSFER_AUDIT/RAW_PROCESSED_ALIGNMENT.json记录4350条raw/processed qpos对齐通过，这是派生数据内部一致性，不是4350条与官方全字段完全一致的证明。

当前OpenWAM Sidecar的outputs/sidecar/aloha_4350/manifest.ready.json只使用派生目录中Aloha2500，552275帧/549775窗口；从同一raw HDF5的EEF与oracle重新生成8/16/32监督，非旧schema5的10/20/40标签改名。末端/相机长度、TCP几何、四元数及目标mask检查在prepare_ea_lite_data.py/prepare_relational_sidecar_data.py中执行。

## 解释与后续使用

论文应称“official-derived Clean trajectories with synchronized simulator privileged annotations”，并报告混合provenance和near设置。若baseline读官方原始RGB而Sidecar读上述派生RGB，数据源本身也变化，不能称严格仅增加Sidecar的对照；需要核对具体run的manifest。只读来源审计没有产生新性能结论。

## 证据

- 派生根的DATASET_SUMMARY.md、TRANSFER_AUDIT/ACCEPTED_OFFICIAL_DERIVED_CLEAN_4350.json。
- SOURCE_EVIDENCE/CLEAN_EPISODE_INDEX.json，SHA256 `e563f169d47678bfe13e03513066a877b6bb9259a4ffe04f8aff29216d9b1e92`；各task的raw/*/*/demo_clean/episode_provenance.jsonl。
- 原始根raw/<embodiment>/<task>/<embodiment>_clean_50/<embodiment>_clean_50/seed.txt，本次全部87份直接比对。
- DiT4DiT/examples/RoboTwin2/scripts/official_seeded_ea_rsig_v3.py、rebuild_official_clean_wrist020.py、materialize_official_clean_4350.py。


## 2026-11-16T22:38:52.312960+00:00：官方Piper是否实际进入OpenWAM训练
本轮只读核对原midtrain v1清单、v2清单与现存Piper训练run config：midtrain v1和v2各12000个Piper记录均无official_clean4350来源，10000来自wrist020_20k_20261001自采基集、2000来自clutter。Piper21952两epoch、targeted8、full-train baseline10976及最新Clean5epoch均指向这些清单或其子集，未发现官方派生Piper1850参与这些实际训练。最新Clean1988来自自采Clean2500的train split。已有Aloha训练使用official4350中的Aloha2500，不代表Piper1850也参与。结论限当前OpenWAM可查训练/清单，不对全部历史机器/删除日志或其他项目断言从未使用；未改数据、训练、GPU或采集。

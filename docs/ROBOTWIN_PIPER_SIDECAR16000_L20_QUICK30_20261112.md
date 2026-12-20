# Piper原始Sidecar16000：L20本机33任务双域30条速测

2026-11-12T15:25:59.478119+00:00：用户纠正权重，取消targeted8 Guide10600，指定原Piper midtrain_patchwam_2epochs的16000。已停止仅前一10600本机模型/9sim/控制器，旧目录和日志保留stopped_by_user，不能将10600的数据混入16000。当前Baseline10976 GPU3/4090完整100评测保留。

权重：outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_16000.safetensors。编号按microsteps，16000=8000optimizer≈1.46epoch（最终21952=10976optimizer=2epoch）。初始化同旧Piper21952，多仿真Sidecar midtrain56892；全35任务Piper归档训练，PatchWAM p.8、常规Ground/Relation/Plan辅助监督、完整Sidecar，Grounding Guide未配置/默认关闭。本次明确检查guide_enabled=false，不能从刚取消的Guide10600继承开关。

评估33任务（旧21952双域均完整子集），Clean/Randomized每条件30，共1980；标准Full10/Eager/cache.99max3/sync32/CFG1/三视图384×320/EEF20→80，本权重原config/stats/tokenizer/contract，原生seed0+官方expert过滤、RT、动作预算、成功标准保持，不存视频。fixed_v1、跨硬件/accepted seed/RNG边界保留。

本机L20 GPU4主体/GPU2 T5，复用已验证Piper split placement；GPU1/2/5/6动态sim，最多16槽、实际空闲>=6144MiB/180秒预留/每卡最多4。GPU0/3/7及原Baseline不动，不终止未知作业。只是复用split工程路径，16000仍须本权重两native fixture重复/有限动作及完整Sidecar、Guide关闭检查通过再启动仿真。

独立目录：outputs/robotwin_eval/piper_sidecar16000_l20_33tasks30_20261112；status.json区分加载与实际评测；replica1/server.log、eager_validation/result.json、sidecar_validation.json、eval/state.json及summary.json。权重硬链接、SHA后台计算，原共享模型/训练/Aloha/Piper入口均不修改；单run私有动态调度副本与既有native前缀恢复复用。

当前处于启动加载，尚未确认真实闭环结果；下一步检查模型验证和本机sim实际action，再报告进度与和21952/当前Baseline同任务比较。不得用阶段不齐的rollout加权SR冒充全33等权成功率。


## 实际部署启动

2026-11-12T15:35:58.005675+00:00：16000 source SHA256 8a42f4d5c164fff499aff8a197adc86ae30b30c87c2fd2641e750db7afa4dd04。GPU4主体/GPU2 T5实际模型加载通过，2native fixture各重复2次、输出有限与重复逐元素一致通过；完整Sidecar三tap、Guide关闭/strength0验证通过，24本机端口ping通过。15:35:12UTC控制器进入local_l20_evaluation_running，实际首8路仿真（GPU1×3/GPU2×1/GPU5×2/GPU6×2），其余槽按显存动态补位。当前仿真刚开始初始化，无完整30条条件、不报告成功率。已取消10600模型和9sim，无其结果复用；原Baseline GPU3/4090不动。


2026-11-13全33任务双域30完成并独立复核通过：1764/1980=89.0909%，Clean891/990=90%、Random873/990=88.1818%。用户后续要求在4090续70，独立piper_sidecar16000_supp70_4090_20261113，原30保留不改。

# 2026-11-10：服务退出排查、Baseline21480中止归档及新Guide速测

2026-11-10T08:08:27.313131+00:00 用户要求先查变化/根因、补完Baseline10000收尾、停止未测完的Baseline21480并清楚记录，然后立即测试outputs/1110-robotwin-grounding-gradient-recovery/checkpoint_step_15000.safetensors。部署必须完整单卡，L20 GPU7留给用户程序。

## 已确认的故障与证据边界

此前两组服务在2026-11-09运行后退出，日志无完整异常；恢复后四份单卡服务03:31真实wire通过、04:04仍有真实rollout，而活跃三副本最后日志集中2026-11-10 05:23:10–05:23:23，另一副本因无请求最后日志03:30不能当死亡时间。PID随后全不在，无退出码记录。进程退出而SSH隧道仍在，native健康检查反复300秒失败、20次基础设施重试耗尽，是后续停滞的直接原因，不是模型成功率0。

容器cgroup memory.oom_control的oom_kill=0、memory.failcnt=0、limit接近无限，模型日志无CUDA OOM/Python traceback。内核全局日志不可见，现有证据不足以确认外部SIGKILL、系统驱动故障或宿主OOM，不能声称已找到最终根因，也不能把同时退出归因单卡数学/场景修复。资源负载与源码/文件/配置随时间变化需进一步查证，当前不贸然改policy。

已确认的运维变化：旧启动程序只监督加载与连接验收，之后退出；退出码和信号丢失。后续dispatcher只根据显存/本队列状态派发，不先确认服务，导致不断重复启动并耗尽attempt预算。恢复补丁仅针对基础设施：新常驻supervise_services.py保持Popen父进程，记录service_exit_events.jsonl真实returncode/负信号，新服务重复/跨canonical/wire验后才恢复队列；退出最多5次尝试，每次新服务目录，原权重/配置/Full10/cache/Eager/统计/动作/成功/RT和专家筛选不变。基础设施恢复不是训练或模块改动。

## Baseline21480中止成绩

state stopped_by_user，38完整条件3800条2839成功=74.7105%，Clean1803/2000=90.15%，Randomized1036/1800=57.5556%；仅子集，不能作为全50最终。未完整条件另有755条有效新增前缀，各条来源、Python RNG和字节SHA在interruption_archive_20261110.json/maintenance remote_archive.json，所有attempt日志和state_before_switch快照保留。755不混入完整条件综合，不能假设其余条件0成功。远端原dispatcher/report及其本队列等待连接sim已停止，其他程序不动。

## Baseline10000收尾

99完整条件7083/9900=71.5455%，最后put_bottles_dustbin Randomized保留最佳有效82/100，仅补剩18条；不是新attempt日志0就丢失旧前缀。单卡GPU3部署一份原10000，16独立会话62800–62815，本机/远端wire验收后复用native_episode_resume恢复原82条，不重跑前99条件。最终audit后汇总10000。

## 新梯度修复Guide15000速测

输出outputs/robotwin_eval/grounding_gradient_recovery15000_full10_all50_30ep_20261110。单卡GPU0完整模型，16独立session63500–63515，4090动态多路；与GPU3收尾不同模型、端口和状态，不用GPU7。源checkpoint SHA29f03f26dbf28771d631928d05f417736d24a1a32c1a6277058261239d1eeebd，原config/stats/tokenizer/contract，源15000optimizer/30000micro，Warmup来自旧权重、joint GAS mean修复，不能说全历史梯度已修复。50任务双域每条件30，共3000；Full Sidecar＋Guide.5/mix.5、三tap、denoise10/sync32/CFG1/Eager/cache.99max3、三视图384×320/EEF20、官方专家筛seed/RT/稳定性/成功/动作预算、无视频。统一场景fixed_v1，两个历史受影响Randomized比较注意版本。

复用已验证Guide检查入口，2输入×2重复/历史新canonical/Guide真实三tap/wire后自动开sim。这里新canonical是本新权重的动作，不强制等于旧权重；Baseline仍要求与自身历史动作一致。Native30 valid-prefix恢复CPU测试与100条件/3000计数已通过，权重SHA正在独立hash验证；当前不声称已加载或新SR。

维护目录outputs/maintenance/eval_restart_and_switch_20261110：archive_and_stop_remote.py、remote_archive.json、supervise_services.py、supervisor_status.json/service_exit_events.jsonl、supervise_services.log。当前supervisor710027；新模型实际PID/ready/进度见各run/model_processes.json和launch_status.json。


## 2026-11-10T08:15:48.860770+00:00：新Guide速测与Baseline10000收尾已实际启动

两模型完整单卡加载成功：Baseline10000 GPU3/PID710226；新gradient-recovery15000 GPU0/PID710227，无split、未用GPU7。各固定2输入×2重复逐元素一致；Baseline保持与原10000 canonical一致，新Guide真实三tap/前序grounding/strength.5/mix.5及cache/denoise10检查通过。每模型16独立session，本机及4090两端endpoint身份与真实32×20动作wire验证通过。

08:14:54 UTC Baseline收尾controller4122538/report4122539；99条件保留，最后一项恢复原有效前缀82，只补18条。08:15:09 UTC新Guide controller4122749/report4122750开始，当前{'running': 16, 'queued': 84}；新仿真初始化中，不把固定fixture检查称任务成功。对两个run的常驻Popen父监督710027仍存活，记录真实退出码/信号、异常重载上限5次及每次独立目录；当前未发生新的模型退出事件。之前05:23退出的最终信号或宿主原因仍无证据，不能因本次恢复而称已经确定解决。

Baseline21480全部原权重/30速测/百条部分及755有效新前缀保留，其队列明确stopped_by_user；完整38条件2839/3800=74.7105%，部分755条519成功单列，不构成完整全50任务成绩。所有旧snapshot/result均未删除或混入新Guide结果。


2026-11-10T08:27:32.488332+00:00：用户要求尽快产出新15000速测。只读实测代表性4路RPC平均.84–.96秒/请求，max1.56–2.13秒；action平均.24–.51秒/步，模型并无几十秒排队证据，不能靠盲目加模型宣称加速。4090本轮空余约1–6GiB，不满足新5–6GiB进程的实际峰值余量，原8GiB动态派发门槛与max3sim/卡按既有OOM证据保留。现有{'running': 15, 'queued': 85}，活动有效55条；32CPU调度线程、16独立policy会话持续接续，空位释放即可派发，不等整批结束；无模型/训练/判据/去噪/RT/预算变更。暂不部署冗余新模型占L20内存，继续优先本新15000实验与Baseline最后18条收尾。


2026-11-10T09:36:37.089943+00:00：8/100完整30条条件，179/240=74.5833%阶段子集，Clean127/150=84.6667%、Randomized52/90=57.7778%；16running/76queued，活动268条有效，总508/3000。没有终态失败或10min无日志，GPU0模型仍在线，常驻service_exit_events无退出记录。样本覆盖不同，不直接与旧Guide全套76.97%比较。


### 2026-11-10T09:59:09.194542+00:00：用户要求用4090余量，模型会话16扩24

真实核查4090 GPU3/4/5有9–10GiB空余、各2已知sim，最多3sim/卡允许再补；其余卡较紧。新Guide服务仅16独立会话是当时直接并发上限，因此明确告知一次短暂服务重启成本后，仅暂停本新Guide controller/report及16在途sim，逐完整episode前缀保留，完成16条件不重跑。此刻完整349/480=72.7083%（Clean238/270=88.1481%，Randomized111/210=52.8571%），另218有效新条，总698/3000。

保持单卡GPU0/同权重SHA/cache/Guide/动作/RT/成功预算，无视频；扩为63500–63523共24隔离session，原native_resume从有效前缀续跑。旧仅此实验635xx隧道关闭，验收后新24端口转发，不碰Baseline628xx。Baseline10000 GPU3服务710226与在途sim不动，父监督从Popen迁为identity检测沿用，若它异常退出只能记录identity消失而非确切信号（新Guide由新父Popen可记录确切退出码）。

新Guide模型730733，常驻监督730728（supervise_services_24slots.py），模型仍完整GPU0，不加新模型或占GPU7。两端全部24身份/实际action wire过后自动恢复队列；8GiB启动余量与max3sim实际占用准入保持，空闲不等于必须启动到OOM，新增数量以实际GPU容量为准。service重启未结束前不声称当前已有24路运行。原状态和模型identity备份state_before24slots.json/pre_expansion24_models.json保留。

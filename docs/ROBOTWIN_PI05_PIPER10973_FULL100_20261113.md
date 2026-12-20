# π0.5 Piper最终10973：33任务双域各100条

用户要求最终checkpoint `outputs/1113-pi05-piper/10973` 完整测试33任务、Clean/Randomized各100条，共6600条。独立输出`outputs/robotwin_eval/pi05_piper10973_33tasks100_20261113`，不混入5000旧实验结果。

## 模型和评估

最终目录10973代表10974个optimizer updates，原生EMA/Orbax参数。final10973传输68源文件SHA全部通过，CPU51数组/3.353B参数、tokenizer/norm/transforms检查通过。使用原生OpenPI loader显式10973，三路独立RGB、原生quantile、绝对EEF20、10步去噪、32步生成并执行、JAX BF16/JIT；会话独立key0、episode reset，单模型推理锁隔离，复用既有chunk通信与无用RGB跳过。不套用OpenWAM图像画布或80维动作槽。

模型L20 GPU4，24独立端口64400–64423，经反向SSH供4090仿真使用。按当前4090显存动态派发，最多24slot、每卡最多3路，约5.5GiB可尝试启动；渲染OOM保留已完成有效前缀、仅恢复剩余episode。GPU7 L20和其他作业不动。不保存视频。实际同时仿真数以eval/state.json为准。

## 上轮中断与本轮seed协议

5000实验的43完整条件与1533条已有数据保留。其固定accepted-seed强制适配在参考seed专家再次拒绝时直接抛错，22条件因此耗尽5次重试；另一条件有OIDN OOM。这不是模型rollout失败，不能计作零成功率。

本轮直接复用此前Baseline/Sidecar已经使用的`benchmarks/robotwin/run_piper_native.py`，在独立运行中只改结果标签；不再安装上轮paired seed/instruction替换。恢复官方原生连续候选扫描：从100000开始，专家失败continue，下一个候选；专家通过后执行模型，累计100个有效rollout。每次异常恢复携带已完成前缀、其最后accepted seed和语言池100。保留专家检查、RT、成功判据、动作预算、Piper几何与fixed_v1；不改官方源码。

这与原Baseline10976完整100条使用相同候选起点及筛选协议，**不能保证实际accepted seeds、指令逐条完全相同**。本次不会将“相同协议”说成“完全配对”；后续比较应报告同33任务双域均值及必要时共同seed子集。上轮专家拒绝的底层非确定性/候选历史因素尚未做单因素诊断，本次解决的是非官方强制参考seed导致的中断，而不是声称专家跨运行完全确定。

## 启动和产物

`maintenance/serve_pi05.py`加载最终权重，真实fixture必须有限32×20；`start_when_ready.py`完成24端口及跨机32动作检查后自动启动native100队列。新服务通过wire后，`retire_idle5000_when_ready.py`才释放已结束5000的自有闲置模型/643xx隧道，不动旧结果。

`experiment.json`列完整33任务；`gpu_warmup.json`、`wire_validation.json`记录真实验收；`eval/state.json`记录任务状态和完整条件分数，`episode_journal.jsonl`逐条记录seed/指令和累计成功数。只有全部66条件完成才能称完整6600条最终结果。

后续先检查首批真实episode与native专家筛选推进，再按同33任务汇总Baseline10976/Sidecar16000等完整100结果。所有新结论记录在本文件，不覆盖历史实验。

## 实际启动

2026-11-13约20:15UTC：最终10973在L20 GPU4加载成功，真实fixture有限32×20，首次JIT+推理15.43秒，24端口跨机和32动作序列检查通过。4090首12路实际派发，native100/66条件队列运行；643xx旧5000闲置服务与隧道仅在新wire通过后正常TERM，原结果不改。独立report.py按原生有效episode前缀聚合live_report.json，遇渲染异常不把异常之后的日志当有效成绩。

## 2026-11-14 05:47UTC 进度及补尾

5991/6600=90.77%，4664成功=77.85%；Clean2441/3056=79.88%，Random2223/2935=75.74%。49条件完整、16运行、1条件move_pillbottle_pad Random渲染OOM耗尽10次retry，在98/100处停止。已启动独立针对该条件的attempt11+补尾，仅携带有效98条、native100原语言池与acceptedseed边界继续，使用24端口中当前未占端口、GPU实际余量派发。主队列继续；恢复完成后等主supervisor退出才合并state，避免并发覆盖。补尾脚本不更改模型/判据/expert/预算、不重跑98条。日志targeted_recovery.json与targeted_recovery.log；若补尾未通过，仍保留未完成状态，不能称完整6600。

2026-11-14 08:02UTC：含已通过、待主队列结束合并的补尾2条，实际6544/6600=99.15%，5077成功=77.58%；Clean2610/3273=79.74%，Random2467/3271=75.42%。61/66条件完整，主队列5条件继续，尚缺56条，不把运行中的尾段算失败。

## 最终完整结果（2026-11-14 10:41UTC复核）

66/66条件、6600/6600全部完成，5115成功=77.50%；Clean2631/3300=79.7273%，Random2484/3300=75.2727%。补尾move_pillbottle_pad Random已合入，targeted_recovery.status=merged。所有条件native result完整、100acceptedseed严格递增且唯一、最后client退出0；final_independent_audit.json passed。既有Piper Baseline10976完整同33任务6600为88.1818%，本Pi05低10.6818pp，但实际acceptedseed非严格逐条配对，模型/训练来源也不同。不能拿5000旧1533条部分均值当作同规模最终差异。

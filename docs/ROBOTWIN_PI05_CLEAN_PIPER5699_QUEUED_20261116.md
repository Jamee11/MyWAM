# Clean Pi05 Piper5699：接续三层Write-Off的完整评估

更新时间：2026-11-16T17:27:43.730176+00:00。

源模型 `outputs/1116-pi05-clean-piper/5699`，Clean1988/35训练任务，5epoch/5700更新，最终原生index5699 EMA；标准Pi05，无Sidecar/Guide。39文件及原生CPU恢复验收已完成，使用本模型20维Clean quantile归一化、三真实相机、32动作/10去噪，无视频，不复用其他权重统计。

输出 `outputs/robotwin_eval/pi05_clean_piper5699_33tasks100_after_writeoff_20261116`。33个既有可运行Piper任务×Clean/Randomized×100=6600条；CPU prepare-only通过66条件6600条。任务完整列表在 experiment.json/tasks，排除历史不适用 put_bottles_dustbin/stack_bowls_three。按原RoboTwin专家seed筛选、RT/预算/成功标准；记录实际accepted_seeds，不伪称与旧权重seed严格一致。RoboTwin Piper不使用ManiSkill selected70套件。

等待watcher PID2844727：前序 `outputs/robotwin_eval/grounding15000_allwriteoff_50task30_20261116` final_results.status=complete 后，L20选择实际足够显存GPU部署一个Pi05，原生恢复/预热/32端口跨机wire校验后，在4090动态启动仿真（最多32，每卡最多4，5632MiB启动预算，实际依可用空间），27900–27931隔离端口。当前为排队，未加载GPU，不报告成功率。仿真前先CPU prepare-only生成的状态是prepared，不是完成。

同类旧Pi05 Piper6600条曾从11月13日20:14UTC到14日09:43UTC约13.5h（共享资源随时变化）；本次先按12–20h运行预算，等待三层Write-Off时间另计。实际启动30–60分钟后按吞吐更新。完成后仅释放本模型/tunnel/reporter。

ManiSkill Clean Baseline5210同一指定权重正在完成1600条，不另重复跑；两10k任务完成后由自动reporter将它已有相同600条与两10k/14k模型列入比较。


## 2026-11-16T17:28:53.809926+00:00：用户将Clean Pi05 Piper改为30条速测

取消尚未启动的6600条计划，原100条prepare-only文件留存，未产生任何100条结果。现33任务×Clean/Randomized各30=1980；实际输出改eval30，experiment/remote_start/reporter/final验收全部一致为30，prepare-only通过66条件1980。只替换等待watcher2844727→2855467，不影响任何活动模型/仿真；仍等待三层Write-Off完整3000之后自动启动。目录历史名称含100不代表当前样本数，以experiment.json、eval30/plan.json为准。

三层Write-Off本身也是50任务×两域各30=3000新增，Full参考复用同manifest旧3000并非又跑一遍；当前18路（4090六路＋L20十二路）。历史同队列按有效shard统计每条平均87.2秒，L20 helper105.0秒；18路理论约4–5h，加冷启动/资源共享/尾部不均，当前按4–7h估计，非实测本次稳定吞吐。


### 2026-11-16T21:38:04.104536+00:00：用户要求提前Pi05及增加ManiSkill并发
用户明确不再等待allWriteOff结束，Pi05 Clean Piper5699原等待进程2855467已退出，新supervisor3046316/model3046319已在L20 GPU0加载；其1980条/33任务×2×30、原生expert协议/无视频/32exec10flow不变，279xx反向隧道通4090才开始仿真。当前未声称GPU/wire验收完成；与其余评估独立会话。



2026-11-16T21:41:46.712562+00:00 提前启动已验证：GPU0 Pi05服务3046319/监督3046316，warmup/wire通过，4090调度3357868已启动9路仿真，1980条30/条件、无视频。不是6600，也不再等待前序。
2451/3000（81.7%），12路；已验收同2410条1824成功=75.6846%，Full1833=76.0581%，−.3734pp。Pi05CleanPiper1980：257条135成功52.5292%，Clean124/183=67.7596%，Random11/74=14.8649%，8路/5条件30条完整；前期覆盖不均，非全33任务终分。


### 2026-11-16T23:47:08.439744+00:00：用户接受硬件数值差异，现有两主实验真实扩容后收敛稳定运行
用户明确尽快完成ManiSkill10420完整1600及Pi05CleanPiper5699速测1980，不启动新Baseline5705速测；其两原A100模型ready待用。A100 GPU2/3/4上7份MS和GPU5两份Pi05真实ready，A100不跑仿真。数值差异：MS跨设备位置max5.839mm，Pi05跨设备max.002364；用户明确接受，完整记录不能称lossless。
曾64MS+18PiperL20+12Robo冷启动导致41MS处于D态、NVML30s超时；已撤下尚无完成case的多余启动、MS32路，Piper9路4090+8路L20按实际容量；M完成后Piper自动允许L2024/全局32。A100服务已真实接流，L20 MS模型已释放，Pi05旧模型在完整单条边界退役。NVML改L20单异步查询、MS复用快照，bridge接管既有child，report逐attempt跳过无日志，完整已验episode不重跑。原专家/seed/RNG/RT/成功/预算/32/10/无视频不变。对接管进程OS退出状态未知如实标记，原生完整result/episode/provenance仍查，不虚构all-exit0审计。
详细部署/失败/历史耗时及短窗吞吐见 docs/EVAL_A100_L20_4090_ACCELERATION_20261116.md；历史同1600 Sidecar2.188h、Guide2.340h、Pi05.642h，当前前阶段显著偏慢属实。收敛后MS23:33→23:43由816→909，约580条/h，非严格A/B但已恢复推进。


### 2026-11-17T00:17:42.113742+00:00：Piper统一前20口径与后续12小时预算
用户明确保留当前完整数据，仅新增任务先20条。已保存state_before_quick20.json/experiment.before_quick20.json及旧脚本；当前7完整条件30、17在途30保持，42排队条件改20，原生总计划1560（不是再跑1980），主结果33任务×Clean/Random各前20=1320。原始503条时统一前20计407条，全部原始文件保留；达到全部66条件20条后report自动发布quick20_results.json及逐条件seed/日志prefix SHA/provenance，可在原30收尾前先出完整速测。native20与旧native30的语言pool大小不同，不声称逐输入相同；同成功/RT/seed扫描/预算/32exec10flow/无视频。report分raw与quick20，不能拿不等数量raw总均值当标准宏平均。final validator按每条件20或30实际目标检查，已完成30成功数逐项核对未变。

全Write-Off已将12个从未尝试的10条分片（120条）委派回4090，rebalance_never_started_120.json记录清单，原12路L20 worker保持同PID接管。未动在途rollout/manifest/seed语言；helper remote_delegated仅在父controller真实validated结果后导入。父队列增加CPU-only结果导入，不再为读取已验L20结果等待5632MiB显存。旧lifecycle2853716退休；新helper3147516/远端3436936实际运行，已在4090开始stack_blocks_three Clean。不重复评估/不双计分，保留真实源host与日志。

用户另有三组待评：已ready Clean Piper Baseline5705（5epoch）速测1320；尚未回传Clean Piper Sidecar+Guide（5epoch）速测1320；尚未回传Pi05 Clean ManiSkill（2epoch），暂按1600估算。00:13 UTC当前MS1333/1600，Piper first20为437/1320，因此后续三组Piper合计还需3523条（含两新1320），12h窗口至少平均293.6条/h；当前固定17路约250条/h不足，需M结束后Piper共享更多L20容量。按权重在当前轮收尾前到位、A100推理/分批初始化/稳定32上下文仿真方案争取8–12h，非保证；传输未到位或吞吐未达标不能承诺完成。新两权重路径未提供，不擅自替代/启动，Baseline5705仍按用户优先完成当前eval的要求等待。

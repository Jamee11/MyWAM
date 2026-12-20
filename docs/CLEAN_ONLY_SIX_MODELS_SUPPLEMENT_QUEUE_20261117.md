# Clean-only六模型：最终补测调度计划

更新UTC 2026-11-17T03:00:33.713322+00:00，按用户最新指示执行，原A100三类Piper模型均保留。

1. 已完成的ManiSkill Baseline5210/Sidecar10420为每条件100，共1600；Pi05Clean5207先50已完整800、664成功83%。冻结套件是selected70结果筛选诊断集，不当官方无偏基准。
2. 当前Piper Pi05Clean5699前20完整1320、702成功53.1818%，Baseline5705/SidecarGuide5705各1320仍运行，两机仿真优先实际显存补位，不关A100权重服务。
3. 新ManiSkill Pi05Clean5207后50补测：复用A100296xx/297xx原两服务，独立run_supp50，原冻结每task/condition indices50..99，共800，与已测run的0..49 ids不重叠，CHECK_ONLY800与并集1600检查通过。watcher3374452在Sidecar32slot已满或无排队且L20至少两卡有1.5GiB可用时自动启动最多24路；不重复前50、不终止Piper在途。完成自动验证1600唯一case的id/task/seed/domain/split，并发布combined1600_summary.json与combined1600_identity_audit.json。
4. 后续watcher3375396（piper_supplement30_queue_status.json）：严格等待Pi05ManiSkill combined1600 complete＋三Piper quick20均complete＋各自原在途native30自然结束，再同时接三组Piper的20→30。保留quick20_results.json/全部日志及supplement30_initial_state.json；原完整30条件直接保留，只对20条件续10，原生候选从最后accepted seed+1、恢复原PythonRNG，不重跑原20、不按胜负挑seed；语言pool20→30只影响新增部分，不声称一次连续原生30逐输入相同。继续原32/10/cache/Guide/RT/success/budget/no-video，三模型保留。
5. 三组均1980后，逐condition核对前20 seeds与累计成功数和旧quick20完全一致、每条件30唯一seed及递归恢复provenance，发布各supplement30_final_results.json和总piper_three_clean30_final_comparison.json，停止继续扩展，等用户新指示。不得擅自补100/启动其他模型。

调度实现为实验私有增量副本，不改共享训练/模型；旧原始记录不删除。ManiSkill补50launcher与最终合并code编译/plan检查通过；Piper三组controller仅在supplement30_mode.json存在时强制target30，当前20运行不受影响，队列只改配置等待，不提前抢占仿真。

额外问题与修复：Pi05Piper完成后旧L20bridge正常退出，但后续Baseline/Sidecar共用其capacity.json导致采样停在02:49，age过滤使L20空闲空间未及时派发。改该bridge结束后继续单异步NVML采样，3375675常驻仅容量监测，接续队列不依赖已结束某模型的生命周期；不启动伪装显存占位，不发送其他进程信号。Sidecar接到fresh容量后继续自动填32slots，ManiSkill watcher同一fresh快照再放行。


### 2026-11-17T03:34:27.325157+00:00 实时进度
03:34UTC：Pi05ManiSkill后50补测557/800（477成功），24路；连原前50为1357/1600有效，尚未最终合并。PiperPi05前20已完成702/1320=53.1818%；Baseline前20为1249/1320、884成功70.7766%，9路；Sidecar前20为427/1320、321成功75.1756%，32路（4090十二/L20二十）。Baseline/Sidecar任务覆盖不齐，不将阶段平均直接相减称最终提升。后续三Piper补30仍按等待MS100及三Piper20完成条件，watcher正常无错误。


## 2026-11-17T03:39:29.460006+00:00：最新用户授权改为持续监测、三Piper逐阶段30→50→100
用户要求有空闲显存就补三checkpoint，先全部30，有时间再全部50、再100；三Piper原A100模型保留，不再严格等待ManiSkill补齐或另外两Piper20完成才启动已结束一组。旧全局等待30监督3375396已按私有PID/命令退出，无活动仿真被停止；新单实例flock监督3461632每10秒监测状态/容量，private piper_progressive_targets.json targets[30,50,100]。当前阶段只有30，全部三组完成30并发布comparison后才进入50，全部50后才100。未提供明确截止UTC，deadline_utc=null，按100推进；如deadline配置则不再启动新阶段，不把时间流逝当用户追加授权，当前授权包含100。

当前Pi05原已完成1560条（部分原30保留）可直接复用，其中42条件20需各续10，共新增420；实际03:38:47 progressive30_launch.json显示A100模型保留、reporter3461678/4090controller3565985已启动，首8路（4090一/L20七），其余按actualfree动态补位。不是重复测整1980。Baseline/Sidecar原20继续，无在途重启；各自完成后新监督直接接30。ManiSkill后50原watcher继续，结果不受影响。

各阶段只更新每条件target参数，沿用官方专家accepted seed扫描+恢复原Python RNG/原provenance，新case从最后acceptedseed之后接续，旧前缀不重跑、不挑胜负。report支持读取30/50/100完整前缀，quick20保留不覆盖；阶段前不可变progressiveN_initial_state.json保留。各completeN_results.json验66条件、每条件N唯一递增seed、原first20以及先前30/50的seed与累计成功数完全不变、递归前缀来源；三组对应piper_three_cleanN_comparison.json。每阶段语言pool从N前值变N新值，只影响新增部分，不声称一次原生100输入逐位相同。OS接管退出状态unknown边界照旧记录，不伪造原始exit0。

推理各原配置32exec/10denoise/各自cachecompile/SidecarGuide保留；仿真4090优先/L20溢出，不在A100仿真。代码仅各run私有controller将原hardcoded30读取mode.target_per_condition并按阶段尝试预算累计；新监督源码编译通过，当前真实首420新增已启动。


### 2026-11-17T04:56Z 进度
CleanPi05Piper补30为1973/1980，1042成功52.8130%，2路尾部；其完整20成绩53.1818%保留。CleanBaseline20于04:54完整1320、912成功69.0909%（Clean575/660=87.1212%、Random337/660=51.0606%），已由监督自动接30，目标1980/32路，补10刚启动尚无新增完成，不能称停在20。Sidecar20为1249/1320、919成功73.5789%（Clean563/647=87.0170%、Random356/602=59.1362%），9路尾部。后续30/50/100监督状态正常，无新trace；所有三Piper模型保留。


### 2026-11-17T06:52:04.868106+00:00：用户要求立即利用余量，移除三组阶段屏障
06:51UTC实查L20各卡空闲7–37GiB、4090GPU3约10.9GiB/GPU4约16.7GiB，已完成Pi05/Baseline30却仍等Sidecar30，确实让可用容量未利用。用户明确现在接续，已仅退休无rollout的旧监督3461632，保留所有当前Sidecar worker；新监督3657915按各模型独立next target30→50→100，有actualfree即接，不再等三组同阶段。阶段汇总和原前缀seed/成功数验证保留，A100三模型不释放。Pi05和Baseline立即接50各新增1320条，Sidecar继续原30自然收尾后接50，之后同理100；各组对应30/50/100报告只从完整已验数据发布。共享模型/RT/成功/seed/RNG/动作预算/32exec10denoise/无视频不改。private piper_progressive_targets.json明确stage_barrier removed，旧script备份保留。


### 2026-11-17T08:31Z 三Piper完整30及50阶段
三组完整1980条均已完成并原前缀身份检查通过：Pi05 Clean74.8485/Random30.7071/Overall52.7778；Baseline87.1717/50.1010/68.6364；Sidecar86.5657/56.8687/71.7172。Sidecar较Baseline综合+3.0808pp，Clean−.6061pp，Random+6.7677pp；native accepted seed跨模型非严格相同，训练warmup等差异保留，不当纯模块因果。当前均50阶段目标3300：Pi052592（32路9RTX+23L20），Baseline2642（25路11RTX+14L20），Sidecar2205（28路12RTX+16L20）。新独立阶段监督正常无错误，各自50完成后按actualfree接100，三类模型保留。


## 2026-11-18T10:00:18.044387+00:00：发现100条补测调度中断，接管恢复并修复NVML阻塞
50条正式结果已齐：Pi05Clean52.4545%（Clean74.8485/Random30.0606）；Baseline69.0303%（87.6970/50.3636）；Sidecar70.7879%（85.4545/56.1212），对应complete50原前缀身份验收保留。09:58UTC实际episode日志累计100阶段：Pi055499/6600（2918成功）、Baseline5184（3723成功）、Sidecar6191（4317成功）。无complete100，不以不均覆盖raw百分比当全套最终排名。

检查发现三controller于2026-11-17T18:37:51因同一次4090 nvidia-smi查询30秒TimeoutExpired退出，state.updated_utc停18:37但orphan child继续完成、reporter仍更新，原progressive supervisor只监测complete未检查controller退出，导致15h未正常补位。这是调度故障，非正常慢速；已向用户明确报告，不称一直正常运行。
私有controller现改同一进程单异步NVML子查询，主循环不会因显存查询超时退出/阻塞有效结果收集；过期容量不启动新sim，已有worker继续，成功/RT/manifest/RNG/模型不改。三controller按旧状态接管活跃worker并保留所有真实已完成前缀，新增PID250182/250375/250502（4090命名空间），09:59:57 state已实际恢复新UTC，实测active分别21/20/19且继续变化。旧失败日志保留。
另新增CPU watcher618734每30秒远端核对三controller进程是否存活；非complete且进程消失才以状态接管重启，避免仅reporter新时间误称健康，三6600验收后退出。不动保留的A100权重服务，GPU/仿真仍原部署。当前不报未经恢复后稳定吞吐支持的剩余ETA，下一窗口按完成数更新。


### 2026-11-18T11:04Z 恢复后实际进度
三controller255811/255824/255838 state心跳和watchdog正常，未新增失败（日志旧18:37 timeout保留）。Pi055896/6600、3150成功53.4261%，Clean74.6001/Random29.5307；Baseline5559/6600、3967成功71.3618%，Clean88.1630/Random50.3040；Sidecar6351/6600、4443成功69.9575%，Clean86.1557/Random53.1300。恢复前09:58分别5499/5184/6191，约1h新增397/375/160；实际进展已恢复。当前并发27/22/10，Sidecar已无大量可并行新条件，尾部任务不能用空闲进程数外推线性加速；各组Clean/Random比例仍不齐，阶段均值不可直接排名。L20显存各卡仅40MiB–4.5GiB空闲，没有足够新RoboTwin实例5632MiB；不因显存不足停止当前rollout。


### 2026-11-19T01:51:02.214295+00:00：两Piper100完成，Sidecar最后14条累计重试门槛阻塞解除
Pi05完整6600/3451成功52.2879%，Clean2481/3300=75.1818%、Random970/3300=29.3939%，complete100于11月18日16:31通过。Baseline完整6600/4557成功69.0455%，Clean2901/3300=87.9091%、Random1656/3300=50.1818%，15:20通过。Sidecar日志有效6586（4620成功70.1488%），Clean3300/2847=86.2727%，Random3286/1773=53.9562%，不是最终全6600。
发现Sidecar controller因累计attempt_budget32（阶段间历史attempt叠加）触发assert退出，watchdog反复重启但同条件仍被原门槛阻塞，尚未收集一些已原生完成100的结果；不能称健康持续运行。已保留attempt_budget_blocked_snapshot_20261119.json/旧日志，mode.attempt_budget按最大历史32+20改52，仅恢复现有14缺失，不修改seed/RT/成功/预算或从头重测。01:50:43 state已实际恢复新UTC，已收集6个完整条件，实际只剩L20一个worker（shake_bottle_horizontally Random，恢复86→100），当前逐日志6586有效，按最终审计为准。五Aloha消融继续waiting_current_three_piper100，两个complete true/Sidecarfalse，未擅自提前关闭Piper或改新实验。


### 2026-11-19T02:01:59.561087+00:00：Clean Piper Sidecar5705最后14条完成并通过100条审计
仅续跑shake_bottle_horizontally/demo_randomized有效前缀86→100，attempt33在L20 GPU2调用保留的A100模型；原86条未重跑。新增14/14成功，该条件最终89/100（原75/86）。所有66条件各100条，共6600条/4634成功，综合70.2121%，Clean2847/3300=86.2727%，Random1787/3300=54.1515%。complete100_results.json于2026-11-19T02:01:45.266080+00:00发布，original_prefixes_preserved及unique_accepted_seeds_verified均true，包含前20/30/50及递归来源核对。三Piper完整100条均已完成，A100三类服务继续保留；后续五Aloha10消融由既有等待器接续，不把排队当已完成GPU验证。原生分阶段语言pool边界保持原记录，不声称一次性100输入逐位相同。
证据：outputs/robotwin_eval/piper_clean_sidecar5705_33tasks20_a100_20261117/complete100_results.json。

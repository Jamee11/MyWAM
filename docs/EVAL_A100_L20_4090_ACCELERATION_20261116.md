# A100推理＋L20/4090仿真：当前三组评估加速与故障记录

更新UTC：2026-11-16T23:47:08.439744+00:00。只继续既有ManiSkill Clean Sidecar10420、RoboTwin Grounding15000全Write-Off、Clean Pi05 Piper5699；用户明确暂停新增Clean Piper Baseline5705的速测，两原GPU3/4模型保留ready待用。A100 48867只推理，无仿真；ManiSkill仿真L20，RoboTwin优先4090、负载超额时L20。

## 历史耗时复核

以下统一从首批worker plan写出到最终status UTC，排除GPU加载/排队，不采用复制自旧run的plan.json mtime（某些旧run仍是11月10日）。历史原1600与新selected70套件数据组成有差别，因此是吞吐参考而非严格A/B。

|实验|条数|并发上限|仿真小时|条/小时|
|---|---:|---:|---:|---:|
|Baseline20872|1600|24|2.191|730.4|
|Sidecar20872|1600|24|2.188|731.3|
|Guide41744|1600|24|2.340|683.6|
|Clean Baseline5210|1600|24|4.612|346.9|
|Pi05 selected1600|1600|24|0.642|2491.6|
|Foundation10000 3task|600|16|1.051|571.0|
|Midtrain10000 3task|600|16|1.022|587.2|

当前Clean Sidecar慢于这些记录。725个相同case ID的初期对照，当前平均229.20动作、旧Sidecar166.42动作，成功率84.97% vs97.66%；动作量约+37.7%能解释部分，不能把全部慢速归给失败。记录中的当前全样本平均约250步、旧全套161步因覆盖差别不作为配对量。

## 真实模型部署与硬件边界

A100上7份ManiSkill10420：GPU2三份（283xx/286xx/289xx）、GPU3两份（284xx/287xx）、GPU4两份（285xx/288xx），每份24独立Policy会话；另GPU3/4原两份Baseline5705待测、GPU5两份Pi05Clean5699（290xx/291xx）。均真实权重服务与预热，无伪装占位进程。L20/4090各312个loopback SSH转发端口，目标A10048867，元数据/tunnel日志位于 outputs/eval_a100_inference_pool_20261116。A100 model PIDs只按远端namespace记录，L20不会向同号本地PID发信号。

7个A100 ManiSkill同设备标准FFN/cache检查全部passed，A100间动作exact；对L20则maxabs.0078125、位置最大5.839mm，原cross-hardware allclose(.005/.01)false已原样保留，不能说无损。用户随后明确接受L20/A100数值差异并优先时效，现所有新batch记录推理硬件/端口；原L20数据保留，结果是混合推理硬件，不能用极小差距作纯结构因果结论。Pi05两个A100实例对自身重复exact，彼此maxabs.002092、对原L20maxabs.002364；相同native权重/归一化/10flow/32执行，用户明确接受差异后接入，不伪称跨实例bitwise。

Grounding15000 A100副本因历史Full exact canonical mismatch退出，0正式rollout，日志保留。当前配对Write-Off继续原L20服务，不把失败数据计入。

## 本轮慢速与修复

1. 原额外跨架构动作门槛使A100服务ready后未接入；改为保留跨硬件诊断、强制原同设备FFN检查和A100 ManiSkill副本一致检查，按用户授权迁移。没有静默把cross-hardware失败改成passed。
2. 一度64路ManiSkill＋18路L20 Piper＋12路旧RoboTwin同时冷启动，引发明显驱动争用：ManiSkill64进程中41个D态，NVML查询超过30秒。A100新chunk RPC约.3666s，缓冲动作p50 .0147s；原L20采样3.149s/.0087s为不同共享负载端到端测量，不是严格GPU纯测速。增加模型不能解除仿真驱动等待。
3. 撤下32个尚无完成case的额外ManiSkill启动进程，将有效并发收敛32；保留所有完成episode，接管当前worker，原L20模型在完整单条边界交回A100后释放，非重测旧数据。将Piper L20溢出先收敛4，再在驱动恢复后增8；4090当前约9路。ManiSkill完成后自动将L20 Piper上限增24、全实验最多32，均依真实显存准入。
4. L20 bridge原同步NVML30秒timeout导致退出，已改单个异步NVML查询，不阻塞子进程回收/写退出状态。所有已有bridge worker重新接管，不重复启动。ManiSkill派发复用该节点容量快照，减少多调度器反复同步NVML。早期Piper接管ENV重复keyword和未启动任务缺client.log两次失败日志均保留；已修复，现真实case继续。
5. Piper reporter曾因历史未启动attempt无日志使整轮报表跳过，现每attempt仅跳过不存在的日志，其他真实前缀正常合并，不补分。日志末尾保留旧trace不等于最新controller仍失败，需看UTC/status。
6. native Piper沿用原专家筛seed、fixed_v1、RT、成功判据、动作预算、RNG前缀恢复、无视频、32exec/10flow，33任务×双域30=1980不变。新controller优先4090、L20溢出，跨主机任务唯一分配、同一Policy端口同时仅一个仿真。完整前缀验seed/指令/恢复来源后续剩余，不因某次失败整条件重测。新进程保留真实exit status；接管的孤儿进程OS退出码无法恢复时记unknown，不把校验API兼容参数0冒充实测退出码；完整日志/原生result/逐条provenance仍验收。

## 最新状态与观察

ManiSkill 951/1600、成功768，32路，GPU计算已经A100。从23:33约816到23:43的909，短窗约580条/h，明显优于阻塞期23:13→23:30仅23条；窗口任务组成不同，不能称严格A/B加速倍数。保留稳定并发、先看真实完成率再加，不把进程数当吞吐。

Piper当前状态UTC 2026-11-16T23:47:06.688453+00:00，{'4090': 8, 'L20': 8}，实际前缀395/1980；不把启动中的任务当已完成。ManiSkill完成后自动扩大Piper L20容量，旧模型已不再接新任务并在边界释放。当前没有新checkpoint的评估入队。下一步：每20–30分钟按完成条数滚动估计ETA，若driver等待再现，减少冷启动而非增加空转模型。


### 2026-11-16T23:55Z 进度与滚动ETA
ManiSkill1010/1600（818成功），32路/A1007模型；23:47:30的954→23:55:38的1010，56条/约8.1min≈414条/h，余590条按尾部估1–2h。Pi05CleanPiper431/1980（227成功），4090九路/L20八路，23:47约398→23:55约431≈250条/h；固定17路余1549约6h，考虑M完成后L20自动扩至24/全局32，当前估4–6h，不能将未发生的加速标成实测。全Write-Off2561/3000（85.37%）12路；近阶段较慢，余439预计2–4h并依M释放资源更新。当前native日志尾保留23:38以前旧FileNotFoundError，但state UTC持续更新且case继续完成，不代表当前controller仍失败；不隐去失败记录。


### 2026-11-17T00:17:42.113742+00:00：Piper统一前20口径与后续12小时预算
用户明确保留当前完整数据，仅新增任务先20条。已保存state_before_quick20.json/experiment.before_quick20.json及旧脚本；当前7完整条件30、17在途30保持，42排队条件改20，原生总计划1560（不是再跑1980），主结果33任务×Clean/Random各前20=1320。原始503条时统一前20计407条，全部原始文件保留；达到全部66条件20条后report自动发布quick20_results.json及逐条件seed/日志prefix SHA/provenance，可在原30收尾前先出完整速测。native20与旧native30的语言pool大小不同，不声称逐输入相同；同成功/RT/seed扫描/预算/32exec10flow/无视频。report分raw与quick20，不能拿不等数量raw总均值当标准宏平均。final validator按每条件20或30实际目标检查，已完成30成功数逐项核对未变。

全Write-Off已将12个从未尝试的10条分片（120条）委派回4090，rebalance_never_started_120.json记录清单，原12路L20 worker保持同PID接管。未动在途rollout/manifest/seed语言；helper remote_delegated仅在父controller真实validated结果后导入。父队列增加CPU-only结果导入，不再为读取已验L20结果等待5632MiB显存。旧lifecycle2853716退休；新helper3147516/远端3436936实际运行，已在4090开始stack_blocks_three Clean。不重复评估/不双计分，保留真实源host与日志。

用户另有三组待评：已ready Clean Piper Baseline5705（5epoch）速测1320；尚未回传Clean Piper Sidecar+Guide（5epoch）速测1320；尚未回传Pi05 Clean ManiSkill（2epoch），暂按1600估算。00:13 UTC当前MS1333/1600，Piper first20为437/1320，因此后续三组Piper合计还需3523条（含两新1320），12h窗口至少平均293.6条/h；当前固定17路约250条/h不足，需M结束后Piper共享更多L20容量。按权重在当前轮收尾前到位、A100推理/分批初始化/稳定32上下文仿真方案争取8–12h，非保证；传输未到位或吞吐未达标不能承诺完成。新两权重路径未提供，不擅自替代/启动，Baseline5705仍按用户优先完成当前eval的要求等待。


### 2026-11-17T01:51:45.251864+00:00：按用户慢尾切换授权，保存三层全Write-Off并启动下组Baseline
最新三层全Write-Off近6min仅20条左右（01:42的2931→01:48的2951），stamp_seal Random日志停约17.5min、三碗Random约10.5min，长任务1200控制步及多次初始化重试尾部慢。用户明确异常慢时切下一组，停止时保存2956/3000真实有效条（2239成功75.7442%，同case Full2246=75.9811%），剩44不补零，不称全3000完成。完整场景manifest/seed语言/原log/状态和逐条snapshot及paired_summary留存stopped_tail_20261117，先停私有调度与监督再停自有model/worker，PID命令核对。仅本组，其他Piper和ManiSkill不动。旧final_result不伪造complete，state标stopped_by_user_authorized_slow_tail；后续如需可按原已验前缀补44。
L20显存7–22GiBfree/4090GPU0约6.3GiB及GPU3约5.5GiB，Pi05Piper所有29未完条件已在跑、无queued，不能再盲目对同条件重复开worker。新Clean Piper baseline5705利用释放空间，原A100 GPU3/4两份服务ready+跨机ownership核验后启动3481043；L20 bridge3283354/report3283355，01:50实际4路4090且继续增长，目标33×双域20=1320，无视频/RT/seed/32/10/cache协议保持。详见docs/ROBOTWIN_CLEAN_PIPER_BASELINE5705_QUICK20_20261117.md。


### 2026-11-17T02:56:50.203345+00:00：用户再次催促释放容量及时接Sidecar，三类Piper模型保留
CleanPi05已完整1320=702成功53.1818%，Clean492/66074.5455%、Random210/66031.8182%；全部原30额外数据保留，不按raw1567平均替代uniform20。此前未挂Sidecar及时接续导致资源闲置，已明确承认并立即执行。L20当前大多空闲21–28GiB、4090GPU2约9.5GiB/GPU7约5.8GiB，其他按actualfree。
两A100 Sidecar5705原FFNcache/Guide服务和两端300xx/301xx转发验证ready后启动真实评估：remote3537599/本地bridge3372466/report3372467，33×2×20=1320，现4路4090并动态增长最多32（L20最多24），不重复任何已测模型的数据。用户明确三类PiperA100服务全部保留后续补测，所有controller只结束仿真与报表，不卸载模型。完整run/docs/ROBOTWIN_CLEAN_PIPER_SIDECAR5705_QUICK20_20261117.md。当前Baseline并行继续，已有六组Clean-only来源清晰，MS全部已完成。


### 2026-11-17T03:00:33.713322+00:00：按用户新指示依次补MS后50＋三Piper后10，六权重服务保留
ManiSkill Pi05Clean5207原run800完成，新run_supp50仅固定原清单indices50..99，800条，CHECK_ONLY及id不交/合并1600检查通过，watcher3374452待Sidecar并发满/无queued且实际空闲再启动。完成合并summary/audit。随后3375396等待MS1600与三Piper20都complete，再仅20→30（每条件新10），保留原30、原20结果不改，原acceptedseed后续且RNG恢复，最终核对前20 seeds/成功累计不变和每条件30唯一seed；合并三模型comparison后停止接续，权重继续保留。
修复容量源生命周期：Pi05结束使共享L20capacity停在02:49，导致后续Sidecar有空间却未及时派发；常驻bridge3375675继续单异步NVML采样，当前controller可自动补位，不更改动作/RT/seed判据。详见docs/CLEAN_ONLY_SIX_MODELS_SUPPLEMENT_QUEUE_20261117.md。


## 2026-11-17T03:39:29.460006+00:00：最新用户授权改为持续监测、三Piper逐阶段30→50→100
用户要求有空闲显存就补三checkpoint，先全部30，有时间再全部50、再100；三Piper原A100模型保留，不再严格等待ManiSkill补齐或另外两Piper20完成才启动已结束一组。旧全局等待30监督3375396已按私有PID/命令退出，无活动仿真被停止；新单实例flock监督3461632每10秒监测状态/容量，private piper_progressive_targets.json targets[30,50,100]。当前阶段只有30，全部三组完成30并发布comparison后才进入50，全部50后才100。未提供明确截止UTC，deadline_utc=null，按100推进；如deadline配置则不再启动新阶段，不把时间流逝当用户追加授权，当前授权包含100。

当前Pi05原已完成1560条（部分原30保留）可直接复用，其中42条件20需各续10，共新增420；实际03:38:47 progressive30_launch.json显示A100模型保留、reporter3461678/4090controller3565985已启动，首8路（4090一/L20七），其余按actualfree动态补位。不是重复测整1980。Baseline/Sidecar原20继续，无在途重启；各自完成后新监督直接接30。ManiSkill后50原watcher继续，结果不受影响。

各阶段只更新每条件target参数，沿用官方专家accepted seed扫描+恢复原Python RNG/原provenance，新case从最后acceptedseed之后接续，旧前缀不重跑、不挑胜负。report支持读取30/50/100完整前缀，quick20保留不覆盖；阶段前不可变progressiveN_initial_state.json保留。各completeN_results.json验66条件、每条件N唯一递增seed、原first20以及先前30/50的seed与累计成功数完全不变、递归前缀来源；三组对应piper_three_cleanN_comparison.json。每阶段语言pool从N前值变N新值，只影响新增部分，不声称一次原生100输入逐位相同。OS接管退出状态unknown边界照旧记录，不伪造原始exit0。

推理各原配置32exec/10denoise/各自cachecompile/SidecarGuide保留；仿真4090优先/L20溢出，不在A100仿真。代码仅各run私有controller将原hardcoded30读取mode.target_per_condition并按阶段尝试预算累计；新监督源码编译通过，当前真实首420新增已启动。


## 2026-11-18T10:00:18.044387+00:00：发现100条补测调度中断，接管恢复并修复NVML阻塞
50条正式结果已齐：Pi05Clean52.4545%（Clean74.8485/Random30.0606）；Baseline69.0303%（87.6970/50.3636）；Sidecar70.7879%（85.4545/56.1212），对应complete50原前缀身份验收保留。09:58UTC实际episode日志累计100阶段：Pi055499/6600（2918成功）、Baseline5184（3723成功）、Sidecar6191（4317成功）。无complete100，不以不均覆盖raw百分比当全套最终排名。

检查发现三controller于2026-11-17T18:37:51因同一次4090 nvidia-smi查询30秒TimeoutExpired退出，state.updated_utc停18:37但orphan child继续完成、reporter仍更新，原progressive supervisor只监测complete未检查controller退出，导致15h未正常补位。这是调度故障，非正常慢速；已向用户明确报告，不称一直正常运行。
私有controller现改同一进程单异步NVML子查询，主循环不会因显存查询超时退出/阻塞有效结果收集；过期容量不启动新sim，已有worker继续，成功/RT/manifest/RNG/模型不改。三controller按旧状态接管活跃worker并保留所有真实已完成前缀，新增PID250182/250375/250502（4090命名空间），09:59:57 state已实际恢复新UTC，实测active分别21/20/19且继续变化。旧失败日志保留。
另新增CPU watcher618734每30秒远端核对三controller进程是否存活；非complete且进程消失才以状态接管重启，避免仅reporter新时间误称健康，三6600验收后退出。不动保留的A100权重服务，GPU/仿真仍原部署。当前不报未经恢复后稳定吞吐支持的剩余ETA，下一窗口按完成数更新。


### 2026-11-18T10:04:01.636577+00:00：按用户尽快完成要求，继续只补现有三组
确认三controller已更新UTC并有真实step推进；进一步查到部分接管worker日志已15h未变化，而原last_log_change在接管时重置会额外再等20min。私有controller改首次采样采用实际文件mtime回填停滞时间，立即回收原20min无日志的worker并按已有有效前缀接续，当前活跃有日志worker不受影响。每次接管保留case/RNG/seed原记录，旧complete50/30不变；新增watchdog防controller退出后再次失去补位。当前不启动新checkpoint，保留三Piper原A100服务，目标三6600完整。

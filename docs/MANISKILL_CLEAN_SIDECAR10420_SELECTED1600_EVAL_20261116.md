# ManiSkill Clean Sidecar10420 完整1600条诊断集评估

启动UTC：2026-11-16T19:46:14.238426+00:00。用户指定 outputs/1117-maniskill-clean-sidecar/checkpoint_step_10420.safetensors，并授权关闭已结束真机5901服务用于本轮eval。5901 supervisor2858632/server2858638均已SIGTERM退出，释放GPU7主体/GPU0文本，保留全部真机部署文件，receipt outputs/maintenance/release_real_robot5901_for_eval_20261116/release.json。没有终止其他作业。

模型：Foundation衍生Clean Sidecar预热1000起点，Clean4000/8任务联合2epoch；10420micro=5210optimizer updates，Guide+PatchWAM/修复GAS，TRANSFER_COMPLETE确认15文件源/目标SHA及完整权重通过。此权重为完整Sidecar，不是baseline。

评估：最新 datasets/maniskill_diagnostic_selected70_full1600_20261114；8任务×Clean/HardRandom各100=1600，沿用封存case/seed/视觉扰动。此套件由旧模型结果筛选替换70条构成，明确为outcome-selected diagnostic，不称官方无偏标准分数。不再重选seed。CHECK_ONLY1600通过；32执行/10去噪/600动作预算/20Hz/无视频，与既有Baseline5210及三任务实验一致。完整Sidecar和Guide.5/mix.5开启，FFN compile+DiT cache.99/max3，现有serve_sidecar两个真实fixture校验后才发布端口。

启动PID2969163，模型L20 GPU5原完整单卡，28100–28123独立会话；24仿真slot，0–7按实际显存动态派发，1536MiB准入/1024MiB启动占用估计，保留每客户端状态隔离。run私有launcher直接复用刚完成两10k实现，只去掉三任务过滤并恢复单卡CUDA；serve wrapper只保留Guide断言与临时25GiB CPU加载显存预留，实际搬CUDA前释放，原CUDA加载路径/模型数学不变。24是并发上限，实际进程数由run/status.json给出，不把加载叫评估。

输出 `outputs/maniskill_eval/clean_sidecar10420_selected1600_exec32_l20_20261116/run/status.json`（实时）和summary.json（最终）。完成自动释放本轮模型和sim；将与Clean-only Baseline5210完全相同1600 case比较。当前处于启动/加载，暂无成功率或稳定吞吐；实际首批rollout后更新ETA。


### 2026-11-16T20:29:50.659603+00:00：模型验收及首批闭环
GPU5原单卡Full Sidecar/Guide.5/三tap/32exec通过，FFN/cache标准两个fixture验收后已真实24路运行。20:29状态195/1600、173成功；随后日志快照196/1600、174成功=88.7755%。相同196个case Clean Baseline5210为168成功=85.7143%，+3.0612pp；Clean119/122=97.5410% vs121/122=99.1803%，Hard55/74=74.3243% vs47/74=63.5135%。这些case尚未均衡覆盖，不能用88.78%直接减旧Baseline完整74.13%，不能称最终全任务分数；新诊断集的选择偏置不变。临时显存预留已释放，旧真机5901两进程确认退出。运行预计余3–5h，待稳定吞吐更新。


### 2026-11-16T20:56Z 进度
24路实际运行，status370条；随后逐日志快照373条322成功86.33%，相同case Clean Baseline301成功80.70%。Clean205/209=98.09% vs207/209=99.04%，Hard117/164=71.34% vs94/164=57.32%。仅已完成case子集，不当完整全套宏平均。近27分钟约175条，余约3–5h预估。


### 2026-11-16T21:30Z 进度
24路，逐日志532/1600，443成功83.27%；同case Clean Baseline413成功77.63%。Clean294/299=98.33% vs296/299=99.00%，Hard149/233=63.95% vs117/233=50.21%。尚未全量，继续不得混用阶段/全套成绩。近33分钟159条，按共享负载预计余约4h（3–5h区间）。


### 2026-11-16T21:38:04.104536+00:00：用户要求提前Pi05及增加ManiSkill并发
用户明确不再等待allWriteOff结束，Pi05 Clean Piper5699原等待进程2855467已退出，新supervisor3046316/model3046319已在L20 GPU0加载；其1980条/33任务×2×30、原生expert协议/无视频/32exec10flow不变，279xx反向隧道通4090才开始仿真。当前未声称GPU/wire验收完成；与其余评估独立会话。

另用户明确增加L20仿真。ManiSkill Clean Sidecar10420单模型24端口且GPU5繁忙，仅增加共用服务排队不保证加速，因此复用既有split方案新增同权重副本3048641（GPU6主体/GPU2文本，28200–28223），加载前临时15GiB/12GiB预留在原CUDA搬运前释放。副本仍Full Guide.5、FFNcache.99/3、32/10，需两个原始fixture与单卡FFN_cached动作逐元素一致，未过则停该副本而原模型继续，不改变评估数学。

已启动私有parallel_coordinator3049870接管原dispatcher2969163：先SIGSTOP仅父进程取得当前完整case清单，记录parallel_migration.json，SIGTERM+CONT仅退休旧父；旧模型2969859和全部24路sim保持运行并按PID接管，没有中断rollout，没有删任何历史日志。所有case按固定id/task/condition/split/domain/seed核验，从成功验收完整批次恢复完成结果，活跃批次自然完成后保留有效条目，待测case去重调度。动态上限48，只有副本通过同输入对照后才开放其24会话；实际数/两模型状态见run/status.json，最终仍覆盖原1600唯一case，冻结plan SHA不变，1.5GiB admission/1GiB加载预算、无视频保持。私有源码编译通过，已实际接管24路，副本加载中。


### 2026-11-16T21:41:46.712562+00:00：副本显存竞争一次失败后原结果保留并自动重试
Pi05 Clean5699已完成GPU32x20预热、32个279xx服务及4090实际wire验证，21:37:49 stage=evaluating_piper1980，远端3357868已实际9路启动，非仍排队。

ManiSkill副本首3048641在CPU import阶段目标GPU6可用容量变化，15GiB临时预留OOM，0条额外正式结果；所有日志保留，原模型及24sim继续。新副本3053035等待GPU6>=15.5GiB并预留15，GPU2>=12.5并预留12，再原CUDA加载释放；新coordinator3053036按PID接管3049870的活跃worker，case列表/已完成结果保留，加载期间不再向2/6派发ManiSkill新批次，其他卡继续填24路。副本通过同输入两fixture动作逐元素一致后解开其余24slots，最大48，不提前声称已48。

为了避免等待完整10条批次，用户要求加速范围内用专用watcher3054071仅在2/6上的自有ManiSkill/RoboTwin worker写出新的完整单条结果后释放该worker；现有调度器按已验收完整前缀接续剩余case/episode，已完成rollout不会重跑，当前rollout先完成。核对PID/startticks/日志路径且只释放本项目目标GPU上的明确worker，不动其他作业；不变seed/成功/动作/模型。target_gpu_boundary_release.json记录逐worker完成条数和释放时间。21:41已完成边界释放2个，余7个；非错误重试不改变成绩。GPU同输入验收/实际扩容待，原已595条继续增长。


### 2026-11-16T23:00:56.737214+00:00：22:58进度及取消空等显存预留
ManiSkill Clean10420为772/1600、620成功=80.31%，24路；第二副本实际仍停在TEXT容量不足，先前未扩到48。已核对无server_manifest/无额外正式rollout，仅停止3053035并释放其15GiB body等待预留，保留失败/等待日志及capacity_wait_attempt2.json。新coordinator3096506按PID/完整case继续接管现有24路，不中止活动sim；动态观察新replica PID，原冻结1600唯一case不改。新watcher3096507只在两GPU同时具备15.5/12.5GiB空闲才启动原split加载，不再单独占住一张卡等待另一张；不再阻止2/6派发正常sim。若没有双卡空闲，当前单模型24路继续，不能承诺何时48。此资源调整未改模型数学/成功/seed。
RoboTwin三层全Write-Off2451/3000（81.7%），12路；已验收同2410条1824成功=75.6846%，Full1833=76.0581%，−.3734pp。Pi05CleanPiper1980：257条135成功52.5292%，Clean124/183=67.7596%，Random11/74=14.8649%，8路/5条件30条完整；前期覆盖不均，非全33任务终分。


### 2026-11-16T23:17:56.797951+00:00：A100硬件迁移的数值边界与当前工作优先级
用户授权A10048867 GPU2/3/4/5仅部署模型，ManiSkill仿真优先L20、RoboTwin优先4090，RoboTwin排不过来允许L20；明确先完成当前三组，不启动新Baseline5705速测。原GPU3/4两Piper5705已ready保留，不停止、不派新eval。

A1007份Clean Sidecar10420全部自身标准same-device eager/FFN/cache两fixture验证passed且七副本cached动作逐元素一致；L20对A100则非逐元素一致，原额外cross-hardware allclose(.005/.01)也false，最大整体.0078125，位置xyz最大分别.002707/.002617/.005839米。原失败报告保留，不能称同动作或纯速度无损。此跨设备门槛是本轮额外加的，不是既有ManiSkill评估规范；按用户明确授权硬件迁移，接受通过原同设备标准验收且A100副本一致的模型，跨硬件误差作为诊断保留，不放宽任何原compile校验，不改权重/32exec/10去噪/cache/seed/成功/预算。现L20部分继续保留，后续A100batch须标明推理硬件，混合硬件结果不当严格纯结构因果对照。已向用户明确位置最大约5.8mm。

已定位慢速：旧Sidecar20872同1600、24路2026-11-14 08:33:56→10:45:12=2.188h，731条/h；Guide41744同1600、24路2026-11-13 17:16:47→19:37:12=2.340h，684条/h；Clean Baseline5210 12:55:14→17:31:57=4.612h；Pi05同1600、24路00:38:48→01:17:19=.642h。均按首仿真plan写出到终态UTC，避免沿用复制plan的旧mtime计加载等待。当前平均250步 vs旧Sidecar161步，较多失败/较长episode可解释部分差异；共享GPU及未实际扩容也存在，未有完整阶段计时不武断分配各开销比例。


### 2026-11-16T23:47:08.439744+00:00：用户接受硬件数值差异，现有两主实验真实扩容后收敛稳定运行
用户明确尽快完成ManiSkill10420完整1600及Pi05CleanPiper5699速测1980，不启动新Baseline5705速测；其两原A100模型ready待用。A100 GPU2/3/4上7份MS和GPU5两份Pi05真实ready，A100不跑仿真。数值差异：MS跨设备位置max5.839mm，Pi05跨设备max.002364；用户明确接受，完整记录不能称lossless。
曾64MS+18PiperL20+12Robo冷启动导致41MS处于D态、NVML30s超时；已撤下尚无完成case的多余启动、MS32路，Piper9路4090+8路L20按实际容量；M完成后Piper自动允许L2024/全局32。A100服务已真实接流，L20 MS模型已释放，Pi05旧模型在完整单条边界退役。NVML改L20单异步查询、MS复用快照，bridge接管既有child，report逐attempt跳过无日志，完整已验episode不重跑。原专家/seed/RNG/RT/成功/预算/32/10/无视频不变。对接管进程OS退出状态未知如实标记，原生完整result/episode/provenance仍查，不虚构all-exit0审计。
详细部署/失败/历史耗时及短窗吞吐见 docs/EVAL_A100_L20_4090_ACCELERATION_20261116.md；历史同1600 Sidecar2.188h、Guide2.340h、Pi05.642h，当前前阶段显著偏慢属实。收敛后MS23:33→23:43由816→909，约580条/h，非严格A/B但已恢复推进。

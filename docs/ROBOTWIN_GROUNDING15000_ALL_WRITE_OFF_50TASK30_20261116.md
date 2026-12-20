# Grounding15000：三层Write全部关闭，完整50任务速测

2026-11-16T14:01:18.966500+00:00用户明确要求补上与之前单层Off完全相同数量/任务的all-Write-Off。50任务×Clean/Random各30=3000新rollout，同100份专家可解seed/固定unseen语言，Full3000直接复用此前完整真实结果作为配对对照，不再额外重跑。输出outputs/robotwin_eval/grounding15000_allwriteoff_50task30_20261116。

write_off hook在每次Sidecar.write_action(index,actions,...)直接返回输入actions，三个stage都不调用Write；Read/Refine/FFN、持续tokens、辅助heads和Grounding Guide保持原样。不是sidecar_off，也不是token reset，不修改参数/训练。Guide15000完整Sidecar-Off目前只有10任务600条=79%，Full同组77.3333；不能将它当全50任务数据。旧不同权重21480和Patch42960曾做过整体Write-Off，不混用到此权重。

核心protocol保持原RT、scene_fixed_v1、成功/预算、EEF20、32执行/10去噪、Eager+cache.99/3、Guide.5/mix.5/无视频。复用原私有intervention.py，仅新增全Write-Off模式到已存在实现；GPU正式前验证Full与原canonical逐位相同、allWriteOff重复一致/三Write零调用而Read/Init正调用、Full恢复、参数_version不变，及32会话wire有限32×20且动作一致。未通过不得静默继续。

L20显存不足，模型实际放4090 GPU3。为释放T5占用给更多sim，复用已验训练离线GPU预编码流程：先CPU构造、在GPU3用原encode_text预编码所有固定manifest语言和参考fixture；CPU保存BF16原context/seq_lens，T5回CPU，模型主体GPU3。每次推理仅将对应原embedding无计算搬GPU，CPU cache不改变数值；未知prompt报错，不代入其他语言。Full canonical及allWrite repeat作用验收仍为强制。该次仅进程私有placement/cache适配，不改共享engine/model文件。

32个独立WAMPolicy/动作队列端口27600–27631，共享engine锁串行推理；仿真全部4090，最多32路、每卡4路、5632MiB加载预算，实际按空闲显存增长。当前GPU2/3/6有空间，其他卡小余量，不能承诺立刻32路。无L20新模型抢占Baseline5210。

远端supervisor3238867、模型3238868，当前loading_model，GPU/成功率尚待，server.log、deployment_status.json、validation/result.json、wire_validation.json记录实际验收；通过后自动启动scheduler/report，结束释放仅本模型和自有任务，不动其他作业。原checkpoint硬链接固定15000单文件和配套，不用旧节点私有/dev/shm路径；检查使用43ed6312…权重身份，供canonical复核。


### 2026-11-16T15:55:37.948877+00:00：全Write-Off首部署canonical不一致，恢复原完整单卡入口
4090首CPU构造→再次搬GPU/CPU embedding cache方案未通过旧Full逐元素一致检查，14:08:53启动失败，0正式rollout；原失败所有文件留failed_cpu_staged_attempt，未放宽断言/未将旧分数当结果。source config/norm/contract、四份核心源码SHA均与原15000相同；差异尚未量化，不能断言确定根因。现已恢复原serve_checked单GPU加载，仅增加全三Write旁路调用检查和等待GPU6>=28GiB；新L20 supervisor2803813/模型2803814。为让自有Baseline5210当前GPU6上的13路批次自然完成并释放空间，仅SIGSTOP其派发父2733749，模型2733901和所有现有sim继续，不终止rollout；模型通过验收后/任何监督异常finally都会SIGCONT恢复同PID/startticks。当前stage=loading_original_single_gpu_waiting_capacity，仍无正式结果。新全部Write-Off保持相同seed/Fullcanonical/RT/预算/cache/10/32，过后经反向SSH276xx让4090仿真启动，不用失败缓存路径冒充旧推理方案。


### 2026-11-16T16:55:09.615023+00:00：按用户要求实际尝试双卡，不再限单卡容量
此前失败是CPU-first/重复移动及CPU prompt-cache路径Full canonical不一致，不能等同于双卡失败。现保留失败历史，结束仅自有GPU5完整加载等待进程；改4090物理GPU5主体＋GPU6 T5，原生CUDA初始化顺序、原生在线encode_text、原Eager/cache不变，复用既有split的encoder._apply/forward路由。T5完整权重约10.58GiB，GPU6剩约10.7GiB只够权重不够上下文，因此仅token_embedding纯查表保留CPU（约1.96GiB），lookup结果原BF16无算术改变搬GPU6，其余T5矩阵计算仍GPU6；不使用前次预编码缓存。

正式前仍保留原Full两fixture逐元素一致、写回零调用/Read正调用、重复/Full恢复/参数不变及32端口wire验收；新增full_probe记录真实差异供定位，不静默放宽。body实际>=14GiB、text>=10GiB时放置，实际不足暂等，不停止其他任务。原Baseline不暂停，已实际发起远端supervise_remote_split，模型/仿真状态分开记录，尚未通过GPU验收前不称开始rollout。


## 2026-11-16T17:27:43.730176+00:00：历史模型释放、原单卡验收通过并启动两机仿真（当前状态，以本节为准）

用户授权释放的4个历史Piper服务已退出，保留全部结果；释放记录为 outputs/maintenance/release_completed_piper_models_20261116/release.json，约84GiB。真机服务5901及其他作业不动。此前CPU-first方案失败和两次容量等待均保留为历史，未产生正式结果。

当前原完整单卡模型在L20 GPU4，PID2840958，supervisor2840942；Full两fixture与旧canonical逐元素一致，重复/恢复、参数不变、Write-Off零写入且Read仍调用验收通过。额外两fixture中All-Write-Off与Sidecar-Off也逐元素一致、max_abs=0。Guide只改变Sidecar Read，Write是显式Sidecar→action反馈通路，不应解释成Guide绕过Write直接修改主动作；闭环结论仍需实际实验。

17:21UTC开始4090评估，目前6路；17:26UTC新增L20 helper12路，原模型32独立会话分配4090前20、L20后12，串行模型锁及每客户端状态保持隔离。35个尚未启动任务2100条交本地，15任务900条交远端，均沿用同一封存manifest。helper仅发布实际验收10条shard供原控制器按hash/seed/语言逐条导入，失败由远端原生补跑，report按唯一键叠加；无新专家清单、无重选seed、无复用旧成功率。保留真实L20/4090渲染来源，不声称两种GPU渲染位级一致。helper PID2853718/supervisor2853716。

原RT/动作预算/成功判据/scene_fixed_v1/32执行/10去噪/Eager+cache.99/3/Guide.5无视频不变；模型当前已开测，不再处于等待显存。3000新增rollout结束后才触发Clean Pi05 Piper5699，配置见 docs/ROBOTWIN_PI05_CLEAN_PIPER5699_QUEUED_20261116.md。


## 2026-11-16T18:29:58.434351+00:00：实时进展与报表遗漏修复

两10k三任务均完成：Foundation584/600=97.3333%，Midtrain581/600=96.8333%；同套件最终14272分别97.6667%和97.5%。Clean Baseline5210完整1186/1600=74.125%，Clean791/800=98.875%，Hard395/800=49.375%；它只训练Clean，且本测试是selected70结果筛选诊断套件，不能当纯结构公平结论。自动五模型相同600比较见 three_task10k_pair_selected600_20261116/baseline_and_10k_14k_same600.md。

三层Write-Off原reporter于17:21先加载，17:22新增helper叠加代码未生效，旧157条只含远端而漏算L20。仅重启本reporter为2922215，当前正确计506/3000、20active，未改结果/模型。18:28逐条日志配对快照500条：Write-Off395/500=79%，相同seed的Full393/500=78.6%；Clean242/266 vs239/266，Random153/234 vs154/234。未完成全50任务，不能用这个总体与Full最终75.97%直接比较。

同理旧远端scheduler启动早于新增claim过滤；原runner已有handoff会等待真实结果，不会重复执行，但会浪费等候slot。远端updater3260964暂将新派发端口设为空，让现有8路自然完成后再替换父调度器并恢复前20端口；不终止活动rollout、不重选seed，本地12路继续。状态 remote_dispatch_update.json，正式新父PID写remote_process。预计余下约5–7h，按当前约500条/h先估，后续资源共享与尾部长任务可能变化。Clean Pi05 Piper继续按1980条速测排队。


### 2026-11-16T19:18:48.617929+00:00 实时快照
19:18UTC进度890/3000（29.67%），20active=4090八路+L20十二路；原claim-aware远端调度器已于19:04自然排空后更新为3265063，无活动rollout被终止。最新已验收完整shard820条：all-Write-Off635/820=77.44%，同case Full629/820=76.71%，+0.73pp；Clean386/430=89.77% vs383/430=89.07%；Random249/390=63.85% vs246/390=63.08%。尚未全部条件30条齐备，属于已验收配对shard汇总，不能当完整50任务宏平均；运行中其余rollout不计这张成功率表。18:30至19:18约384条/48分钟，约460–480条/h，余约5–7h含收尾预估。Clean Pi05 Piper5699继续1980条排队，未GPU加载。


### 2026-11-16T20:29:50.659603+00:00：20:29UTC快照
1621/3000有效进度、22active。已完成10条shard配对1530条：Write-Off1189/1530=77.7124%，同样本Full1188/1530=77.6471%，净+1条/+0.0654pp；Clean718/790双方相同，Random471/740 vs470/740。先前小幅正差继续缩小，仍无普适增益结论。标准comparison仅满30条件此时90条，不能将该98.89%当全队列。余1379条，近71分钟731条≈618/h，按资源与尾部估2–4h；CleanPi05仍等待。


### 2026-11-16T20:31Z：与三个单层Write-Off同1560条比较
逐episode seed/instruction验证后，同1560条Full1202=77.0513%，浅层1196=76.6667%，中层1190=76.2821%，深层1195=76.6026%，全Write-Off1201=76.9872%。全关闭较三个单层分别+.3205/+.7051/+.3846pp，但较Full−.0641pp（仅−1成功），不支持强增益/结构无用推断；目前810 Clean+750 Random未全量，深层及当前全Off含L20渲染的边界保留。详细matched_all_vs_single_writeoff_latest.json留存在本实验输出。


### 2026-11-16T20:56Z 进度
1916/3000、22active。严格配对已验收1850条：Full1440=77.84%，浅层1432=77.41%，中层1418=76.65%，深层1434=77.51%，全Write-Off1434=77.51%；全Off较Full−6条/−.3243pp，不把未满30条件的部分汇总87.29%当全队列。余1084条，约2–3h含收尾；Pi05CleanPiper仍等待。


### 2026-11-16T21:30Z 进度
2176/3000，运行状态13路=远端hanging_mug Clean最后分片1路+L20 helper12路，其余原远端分配已结束，非全机无空闲。完整shard2130配对：Full1629=76.48%、浅Off1620=76.06%、中Off1609=75.54%、深Off1619=76.01%、全Off1618=75.96%；全关闭净−11条/−.5164pp。待824条多在L20，预计2–3h视长任务/共享资源。Pi05仍待本组完成；并发下降源于两地原任务分配及远端收尾，不声称仍22路。
已将12个从未尝试的10条分片（120条）委派回4090，rebalance_never_started_120.json记录清单，原12路L20 worker保持同PID接管。未动在途rollout/manifest/seed语言；helper remote_delegated仅在父controller真实validated结果后导入。父队列增加CPU-only结果导入，不再为读取已验L20结果等待5632MiB显存。旧lifecycle2853716退休；新helper3147516/远端3436936实际运行，已在4090开始stack_blocks_three Clean。不重复评估/不双计分，保留真实源host与日志。



### 2026-11-17T01:51:45.251864+00:00：按用户慢尾切换授权，保存三层全Write-Off并启动下组Baseline
最新三层全Write-Off近6min仅20条左右（01:42的2931→01:48的2951），stamp_seal Random日志停约17.5min、三碗Random约10.5min，长任务1200控制步及多次初始化重试尾部慢。用户明确异常慢时切下一组，停止时保存2956/3000真实有效条（2239成功75.7442%，同case Full2246=75.9811%），剩44不补零，不称全3000完成。完整场景manifest/seed语言/原log/状态和逐条snapshot及paired_summary留存stopped_tail_20261117，先停私有调度与监督再停自有model/worker，PID命令核对。仅本组，其他Piper和ManiSkill不动。旧final_result不伪造complete，state标stopped_by_user_authorized_slow_tail；后续如需可按原已验前缀补44。
L20显存7–22GiBfree/4090GPU0约6.3GiB及GPU3约5.5GiB，Pi05Piper所有29未完条件已在跑、无queued，不能再盲目对同条件重复开worker。新Clean Piper baseline5705利用释放空间，原A100 GPU3/4两份服务ready+跨机ownership核验后启动3481043；L20 bridge3283354/report3283355，01:50实际4路4090且继续增长，目标33×双域20=1320，无视频/RT/seed/32/10/cache协议保持。详见docs/ROBOTWIN_CLEAN_PIPER_BASELINE5705_QUICK20_20261117.md。

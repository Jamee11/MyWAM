# Baseline21480：收尾期间提前并行补齐100条

2026-11-09T18:05:32.234129+00:00 用户要求续评Baseline21480，并明确无需等当前Baseline10000完全结束，应利用4090空闲槽提前并行。原Baseline10000当时85完整/15运行，所有在途任务保持。

## 权重与原30条

源outputs/1106-baseline+aug/checkpoint_step_21480.safetensors，24813767464 bytes，SHA256 1d0a3eddf7f2f48ada848026a3e02fb37fa8b927280751b6c58eeaaad47a975c，21480 optimizer/42960 microsteps，无Sidecar。复用已有/dev/shm/openwam_baseline_aug21480_full10_20261106完整包并重新hash/size校验；不修改原config/stats/tokenizer、模型或训练。

原30条：baseline_aug21480_full10_all50_30ep_after_grounded15000_20261106，全部100条件/3000条原生日志、退出码、实际30唯一seed、计数及六类renderer错误已复核；2270/3000=75.6667%（Clean1330/1500=88.6667%，Randomized940/1500=62.6667%）。原前缀快照和审计保留。

## 标准补测

98条件保留原30，从最后接受seed+1补70，实际新旧seed零交集；put_bottles_dustbin/dump_bin_bigbin Randomized按统一clutter_bounds_fixed_v1各独立native100，不混旧30。新增7060/保留2940/最终10000条，100条件每条件100。分段语言池/RNG边界不等同一次连续native100，修复两条件的场景版本影响单独注明。

保持相同Full10 denoise10/sync32/CFG1/Eager/cache .99 max3、384×320三视图、EEF20/原归一化、官方expert筛seed/RT/稳定性/动作预算/成功判据，不保存视频。沿用容器实际sim PID准入，8GiB余量/6GiB临时加载预留/已知sim最多3路每卡；renderer六类错误实时中止、20min无进度恢复，完整有效episode来源/RNG记录保留。

## 立即部署与并行

输出/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_aug21480_supp70_parallel_20261109，不挂等待。旧21480两服务已退出，重新部署两副本：body GPU0/T5 GPU3（端口63400–63415），body GPU4/T5 GPU5（63420–63435）。复用已验证split adapter，只分放T5，不改模型数学、无CPU推理或量化；各2fixture×2重复、跨副本及原21480 canonical逐元素相同、两端32端口及4真实action wire验后自动4090动态并行。现有Baseline10000 628xx服务和仿真不动。

Native70/100 CPU分支、100条件唯一、98/2分组、7060/2940总数、重复seed拒绝及跨实验准入/容器PID检查通过。launch650814，models651012/651013已进入加载阶段，当前尚无新SR；实际进度见launch_status/state/comparison及最终独立audit。


### 2026-11-09T18:09:32.181056+00:00：Baseline21480已提前实际并行启动

18:08:04 UTC两份模型ready且验证通过：各2fixture×2重复逐元素一致、跨副本与原21480 canonical一致，cache true/compile false/Sidecar false；L20与4090各32端口身份及4实际32×20动作wire均通过。模型651012(body0/T53)、651013(body4/T55)，新32独立session634xx，与旧Baseline10000 628xx隔离。

4090新scheduler3183181、report3183182，当前新队列{'running': 7, 'queued': 93}，GPU分布{6: 2, 3: 2, 0: 1, 1: 1, 7: 1}；现有10000保持{'complete': 85, 'running': 15}，未等待其全部结束，未中断其模型/在途任务。新sim正在初始化，尚无正式新SR。后续按空闲资源持续派发，目标7060新增/最终10000。


### 2026-11-10T03:13:04.391329+00:00：Baseline两组服务意外退出后的恢复

当前10000补测99完整/1基础设施失败，7083/9900=71.5455%；21480补测26完整/24连接失败/17无有效进度running/33queued，1945/2600=74.8077%仅子集。四个原L20服务441012/441013/651012/651013均已退出，日志末尾无Python异常而中断，退出原因暂无证据，不能断言OOM或用户停止。Tunnel仍在但后端不在，native客户端300s health失败反复重试用尽20次；这些不是策略失败。

用户明确要求恢复，已新增每run recovery_replica目录保留全部旧日志/池文件，重新加载两组各两模型（10000 body0/T52、body1/T53；21480 body4/T56、body7/T55）；原SHA/Full10/cache/Eager/归一化/无视频/场景fixed_v1保持。固定输入重复/跨副本和历史canonical及两端真实wire通过后自动恢复各未完成队列，完整条件不重跑、失败前有效前缀按原RNG来源续跑，不计连接失败为模型失败。只在确认新服务ready后停止本队列等待连接的sim/旧controller，随后把未完成状态重新queued；本次调度尝试上限100用于基础设施恢复，旧20次记录保留。

恢复supervisor674299，outputs/maintenance/eval_service_recovery_20261110/status.json与launch.log，当前加载中。确切显卡利用率高但有空余内存，资源共享下可否加载及真实动作待验，不提前声称恢复成功；服务退出根因/常驻监督仍需后续查明。


### 2026-11-10T03:15:06.195202+00:00：用户指定L20 GPU7已有其他程序，恢复部署避开GPU7

仅停止本轮刚启动的GPU7主干恢复副本674332（命令/start_ticks核对）及旧CPU恢复launcher674299，保留其余已加载中的三副本。该副本移为body GPU5/T5 GPU6，PID675956，独立recovery_replica1_without_gpu7_20261110，日志不覆盖。新恢复supervisor675957读取原三副本身份继续验收，无重复加载：10000(0,2)/(1,3)，21480(4,6)/(5,6)，均不使用L20 GPU7；GPU6承载两份T5，当前余量32GiB级、预期两T5约22GiB，实际加载/fixture仍待验。未向用户其他GPU7程序发信号，不修改其配置或设备。用户限制指当前L20 GPU7，不把同编号4090 GPU7错误视为同一物理设备限制；4090仍按既有可用资源调度。


### 2026-11-10T03:22:32.972746+00:00：用户指出显存充足，恢复改完整单卡部署

重新检查L20余量后，split并非必要；此前沿用紧张时的分放部署造成不必要复杂度。用户要求可完整放单卡，已只停止本轮四个恢复split进程及CPU恢复launcher（尚未恢复仿真队列），保留旧有效数据和所有日志。新Baseline10000两完整副本GPU2/3（679842/679843）、Baseline21480两完整副本GPU4/5（679844/679845），每份主干与T5同卡；不使用GPU7、用户程序不动，也不改任何其他训练/程序。完整模型历史同卡显存约24–27GiB，选卡在释放自有split之后具备约33–39GiB级空间；共享利用率高并非空闲性能，实际加载/峰值和动作canonical仍待验。Full10/cache/统计/权重不变，原serve_checked重复/跨副本/历史canonical以及两端wire检查通过后继续恢复队列。新supervisor679846，维护目录single_gpu_models.json/status.json/resume_single_gpu.log，旧split identities单独保存，不再重复切换部署方式。


### 2026-11-10T04:04:53.609507+00:00：单卡恢复验证通过，两队列已实际继续

03:31:39 UTC维护状态both_queues_recovered，四单卡模型679842/679843/679844/679845分别GPU2/3/4/5均存活，GPU7未使用。原权重canonical重复/跨副本检查通过，两组本地与4090各32端口及4真实wire均通过。连接失败状态重新queued，完整条件不重跑，恢复旧完整episode/RNG前缀；旧失败结果与state快照保留。

04:04 UTC：Baseline10000为99完整/1running（dustbin Randomized有效71/100，剩29），完整99条件7083/9900=71.5455%，Clean87.64%，Randomized55.1224%。Baseline21480为29完整/15running/56queued，完整2221/2900=76.5862%，Clean92.5%、Randomized57%，仅子集；2030整组新增＋659活动有效＝2689/7060，余4371条。活动日志均持续推进，不再把health等待进程数称有效并发。模型推理目前日志约1秒/10步，较历史背景更慢但共享负载未隔离，不据此单独归因单卡布局。服务退出原根因尚未证实，后续需要监督稳定性，不能说永久解决。

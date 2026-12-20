# Baseline10000：接续Grounding15000之后补齐完整100条

2026-11-09T07:31:47.710143+00:00 用户要求将Baseline10000继续补齐100条/条件，以查看综合成功率。原50任务双域×30条已完成：2156/3000=71.8667%，Clean1323/1500=88.2%，Randomized833/1500=55.5333%。全部100条件原始native日志/退出码/30唯一递增seed/成功数及六类renderer错误已复核，快照与prefix30_preparation_audit.json保留。

权重：outputs/1106-baseline+aug/checkpoint_step_10000.safetensors，24813767464 bytes，SHA256 4b0b21fc5f05462957be708eda7d0067d5ecd9729c07a8a8e4480cea03758387。仅无Sidecar的baseline，10000 optimizer/20000 microsteps；原config/stats/tokenizer、旧GAS训练来源保留，不改模型/训练或归一化。

## 队列

/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_aug10000_supp70_after_grounding15000_20261109，等待Grounding15000补齐100条件及其现有独立final audit通过（10000条）后自动接续。队列PID579586，当前只占CPU等待，不抢占现有GPU或停止在途仿真。完成后只退休该已结束Grounding15000的两份自有serve_single服务（核对PID/start_ticks/命令），复用L20 GPU6/2部署两完整Baseline10000，63300–63315/63320–63335共32隔离会话。固定输入重复、跨副本及与历史10000 canonical动作逐元素一致、无Sidecar/cache/denoise设置、两端实际wire验证通过后自动启动4090。其他训练/诊断/Grounding21480修复重测不操作。

## 评测口径

98条件保留原30，从各自最后有效seed+1补70；实际新旧seed零交集。两个受上游可变默认范围累积影响的Randomized条件put_bottles_dustbin/dump_bin_bigbin独立fixed_v1 native100，不混旧30。新增7060、保留2940，最终100条件×100=10000条。原3000条完整成绩归档保留；分段30+70语言池/进程RNG边界并非一次性native100逐输入相同，修复两条件的场景版本变化单独注明。

保持Full10 denoise10/sync32/CFG1、Eager、DiT cache .99/max3、三视图384×320/EEF20/原stats、官方expert筛seed/RT/稳定性/成功/动作预算，不保存视频。

## 本轮部署资源修正

已观察到多进程重测OIDN OOM导致无效记录，所以本队列复用native_episode_resume.ERRORS六类错误清单进行实时尾日志检测和完整结果验收，包括cannot/failed create buffer；发现即停止并只恢复错误前的有效episode前缀，保留20min无进度/15s退出收尾。

不增加全局GPU锁。沿用6GiB启动预留及动态调度，同时以NVML实际GPU计算PID（忽略小于256MiB的附带探测context）加本队列尚未显现的pending starts计数，单卡最多3路（含其他实验已占用），防止多个队列各自只看本队列而塞入第4路。计算自身已可见PID不重复计数；真实错误仍应即时恢复，此上限不能保证消除所有瞬时内存竞争。

## 准备验证

100条件唯一、98补70/2重测100、7060新增/2940保留/10000总数、重复seed拒绝、真实native函数CPU假环境70/100两分支通过，另6个跨实验占用/pending/不重复计数的准入检查通过。NVML接口在4090真实读取验证。这里只验证控制流，不将假环境SR当模型结果。

最终查看state.json/comparison.json/final_independent_audit.json，队列状态launch_status.json。当前尚无新增SR；后续与Grounding15000完整100条结果比较，不能把当前Baseline30条直接当百条结果。


### 2026-11-09T07:51:54.282883+00:00：按用户要求提前并行启动，不等待Guide15000最后条件

Guide15000已99条件完成，最后dustbin Randomized约91/100；用户要求尽快启动Baseline10000、不能闲置4090。已取消只等待的CPU队列579586。曾尝试新GPU3/5加载，但发现旧Baseline10000两服务441012/441013身份仍一致且无客户端占用，已停止仅本轮刚启动的冗余服务/launcher，保留其日志；不停止Guide15000/21480在途模型或sim。

复用旧两个split policy服务（devices0,6与2,4，62800–62815/62820–62835），step10000权重SHA/原训练stats/config及无Sidecar/Full10/cache符合；本轮新staging哈希已通过，重复/跨副本旧canonical及两端32端口/4真实wire请求验收通过。原reverse tunnel仍正常，直接复用。源旧run已写active_service_reuse.json；它的state虽complete，两个服务现在被本补测使用，不能按旧状态退休。新model_processes.json保留实际旧PID及serve_split入口，冗余尝试保存在attempted_new_model_processes.json。

本段记录时：新补测已提前启动，当前{'running': 13, 'queued': 87}，GPU分布{0: 2, 5: 3, 7: 2, 4: 2, 6: 1, 1: 1, 2: 1, 3: 1}；模型已ready，当前新sim正初始化。原Guide15000继续最后9条，未重跑其数据。

准入校正：实际发现NVML报告宿主PID而/proc及调度状态为容器PID，原host/inner PID对比会重复计pending、压低并发。本轮在初始4个新任务阶段已修复为读取当前容器实际run_native/run_piper_native进程和CUDA_VISIBLE_DEVICES，包含其他已知仿真而不双计自身；只重派本轮4个早期任务，完整episode前缀保留，新controller2440929、原reporter2434883不动，两个已有Guide收尾不动。真实helper fake-proc回归通过。按实测renderer OOM将本新队列启动余量改8GiB、仍6GiB短时预留且最多3路已知sim/卡；对其他容器进程通过实际显存余量约束，不声称可完整枚举其他PID命名空间。此资源准入不改policy/math/seed/RT/预算/成功判据。


2026-11-09T08:46:13.502536+00:00：Guide15000已完整76.37%（audit passed）；本Baseline10000已提前并行22路，432新增有效条，78queued，无完整70条条件，暂不报综合。原模型复用状态与动作数学不变。


2026-11-09T09:14:45.222306+00:00：2完整百条条件/22running/76queued，整组新增140条＋活动有效676条＝816/7060。仅两项Clean完整175/200=87.5%，不作为全套综合估计。所有活动日志推进，无终态失败，按有效前缀统计，不计重复尝试。


2026-11-09T10:04:12.227248+00:00：9完整百条条件/22running/69queued，完整719/900=79.8889%（仅子集，不作全套估计）；630整组新增＋798活动有效＝1428/7060。较09:14的816新增612条，约49分钟，约750有效条/小时为本时间窗系统吞吐。无终态失败/超过10min无日志的活跃任务，继续动态并行。


2026-11-09T17:10:42.833804+00:00：80/100条件完整（8000条），5869成功=73.3625%；Clean3752/4200=89.3333%，Randomized2117/3800=55.7105%。同80条件原30为73.125%，变化+0.2375pp，不能当最终全套提升。20running/0queued，整组新增5630＋活动有效601＝6231/7060，剩829条；若计入已验原前缀，共9171/10000，活动阶段记录待完整验收。无终态失败或超过10min无日志任务，两个Baseline模型继续存活。Guide15000完整76.37%、Guide21480修复后完整75.29%已归档。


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


2026-11-10T09:36:37.089943+00:00：最后dustbin Randomized有效88/100、45成功，剩12条；99完整条件7083/9900=71.5455%不变，GPU3服务在线无新退出，最终10000仍待完整验收。

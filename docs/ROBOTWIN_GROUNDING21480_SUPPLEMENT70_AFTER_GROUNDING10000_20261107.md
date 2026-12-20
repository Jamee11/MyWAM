# Grounding最终21480：每条件30+70补齐100条自动接续

2026-11-07用户要求当前Grounding10000实验完成后，追加完整Grounding补70条；经用户明确确认，目标是最终21480（完整训练），不是当前最高15000。

checkpoint：outputs/1106-grounding-guide-sidecar/checkpoint_step_21480.safetensors，SHA815a49bb92c23e9e7f7ae558e89a2ab9fddf8edc52944fad5e52098db326a8ba。原30条根grounding_guided21480_full10_all50_30ep_20261107；目标50任务×Clean/Randomized×100条=10000，原3000条保留，只新增7000条。

## 原30条与接续完整性

已独立复查原100条件全部native退出码0、30完整条数、30唯一递增seed及成功数一致，原2288成功（Clean1339、Randomized949，综合76.2667%），prefix30_preparation_audit.json与prefix30_state_snapshot.json保留。各条件从最后接受seed+1继续，保留官方专家筛选；不重新跑旧30、不以策略成功率挑seed。

复用此前已完成PatchWAM10000条的native70/queue_contract/continuation_adapter/report逻辑，只替换权重与source目录。100个接续合同检查通过：新增70递增seed均从continuation_seed开始，和原30不相交；实际结果仍须在完成时用真实accepted_seeds再验证。只调用官方动作执行/成功/RT/预算/专家判据。

已接入现有native_episode_resume：每完成一条保存计数、指令/Python RNG与来源字节哈希；异常只恢复完整有效前缀、继续未完成条数，不因第68条退出而重跑70。正常失败计入分母，不把基础设施异常当模型失败。分段原30的候选语言池与新增70/语言RNG边界不能宣称等同一次连续native100；与此前补70口径保持一致。

## 自动调度

独立输出outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107。queue466032已运行，每20秒等待当前Grounding10000全部100条件结束，不提前中断当前评估或占其GPU。完成后独立复查当前原生日志/真实exitcode/30唯一seed/计数及renderer错误，再仅退休这次Grounding10000两服务，保留其结果。

之后复用已验证最终21480缓存，完整SHA再查；若缓存缺失，用独立硬链接原完整权重，保留原config/stats/contract/tokenizer，不下载、不删除历史缓存。加载两份完整Guided模型，主体GPU7/T5 GPU0、主体GPU1/T5 GPU7，32交错独立session63000–63015/63020–63035。两fixture必须重复一致、跨副本与原最终21480 canonical一致，Guided三tap强度0.5/mix0.5及前序grounding验证，两端32端口readiness与首末会话真实32×20动作wire验证后才启动4090。

标准Full10保持：denoise10、sync32、CFG1、Eager、DiTcache .99/max3、384×320、此checkpoint归一化与EEF20/80D映射、无视频、原通信/中间采集优化。4090动态6GiB空余起步，32线程按实际显存尽量并行；32为容量，不是实际并行声明。其他训练/服务和baseline实验不改。

## 汇总与最终检查

state.json记录新增70完成状况；comparison.json逐条件合并原30成功数+新增70成功数，统计完整100条条件，最终目标100条件10000。prefix30与tail70按真实seed全100唯一、零交集验证，完整exit0/native结果/renderer及resume_provenance复核；最终final_independent_audit.json。未补齐条件不混入完整100条平均，不能把阶段子集对全套30条直接排名。

目前仅确认自动接续进程运行及原30清单/合同验收，新增70尚未正式启动，不报新SR或结束时间。等待/加载见launch_status.json、launch.log；后续按完成速度更新预计时间。补齐后与原30同任务成功率及baseline对照分析，训练预热/GAS/非逐指令配对等已有边界保留。


2026-11-08 07:18 UTC：baseline10000与Grounding10000均全部100条件3000条完成并独立原生日志审计通过。baseline10000：1323/1500 Clean88.20%、833/1500 Randomized55.5333%、2156/3000综合71.8667%；Grounding10000：1268/1500 Clean84.5333%、846/1500 Randomized56.40%、2114/3000综合70.4667%。同joint10000步Grounding综合-1.40pp，Clean-3.6667pp、Randomized+0.8667pp；不能据此把结构作用单独归因，Grounding预热/旧GAS/历史语言与有效seed非严格配对仍存在。新Grounding21480补70已于00:22 UTC接续，65/100条件4550新增条完整，合并同65条件6500条4976成功76.5538%；同条件原30为77.0769%，差-0.5231pp，非全套最终。24路活动，11queued，活动批次另632条，不混入完整100条平均。下一步继续补齐并汇总完整10000。


2026-11-08 08:50 UTC：补70完成77/100条件，5390新增条完整；同77条件合并7700条5979成功=77.6494%（Clean3666/4100=89.4146%，Randomized2313/3600=64.25%），同条件原30为78.0087%。22路运行，活动批次另894条，0queued。put_bottles_dustbin Randomized在continuation_seed100049初始化088_wineglass不稳定，20次都在首条模型rollout前退出，0新增条；不是模型0/70，不混入成功率。错误来自native eval初始setup在try筛seed前抛UnStableError，继续同配置重启无法解决。原30/其余77完整结果保留，未擅改seed、成功判据或官方任务；需针对初始化/有效seed入口单独处理后才能全100条件闭合，不能报已完整完成。


2026-11-08T09:04:24.710938+00:00：按用户明确要求对异常dustbin Randomized再尝试，启动独立retry supervisor984410，使用原官方native70和原起始seed100049，不跳seed、不改稳定性/专家/成功/预算。私有run_native_dustbin_retry.py仅把episode恢复state指向isolated_dustbin_retry，评测函数不改。借用原服务最后独立端口63035：当前原source最多19个pending job、它按first-free选32端口，index31当前空闲且不可能在<=19个pending时新分配，因此不会共享活跃policy会话；session_allocation.json保存当时证据。新attempt21及状态独立保存，成功后等原controller/report退出再合入canonical，避免写文件与活跃controller内存覆盖；其余已完成结果/在途sim不动。

更正此前异常位置判断：原始eval_policy函数从189行开始，专家setup相对第36行、模型rollout前重建setup相对第68行；resume AST编译traceback第68行实际指后者，不是专家筛选之前。即专家已接受100049，模型场景重建时wineglass不稳定；本次先按完全相同协议重试，尚不能声称修复或擅自跳seed。若再失败需针对复建问题处理，不能把原任务判0/70。


### 2026-11-08T09:09:27.664599+00:00：异常条件第21次原协议重试失败；最小处理方案仅CPU验证，尚未启用

put_bottles_dustbin/demo_randomized 在空闲GPU2、独立63035会话原样重试，仍在seed100049第二次模型场景setup_demo报088_wineglass UnStableError，实际模型rollout为0。专家检查已通过，失败点是其后重建；不能误称专家筛选前失败。其他条件继续运行，未修改canonical状态/官方资产/稳定性阈值/成功判据。

独立proposal/eval_policy_proposed.py仅给第二次setup_demo增加官方UnStableError处理：关闭环境、撤销尚未执行的候选计数和seed列表项、递增seed后重新走专家筛选，直到70条实际rollout。CPU假环境注入该异常，验证70条不同有效seed、保留专家筛选、模型失败仍计入分母；此为控制流测试，24/70是假环境结果，绝不是模型成功率。证据：outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/isolated_dustbin_retry/proposal/cpu_test.json。官方源SHA256仍8b16c766a9c401163418b425e413ebe7f4127d6b132b9c7c4d6b6f8752d57681。

方案未接入实际评测。候选seed处理属于核心评测逻辑，按AGENTS.md第2条需单独确认后才能启用；此前全部有效rollout保留。


### 2026-11-08T09:28:17.413491+00:00：对照历史补70，发现官方干扰物范围存在跨初始化状态

用户指出此前多轮补70成功，要求核对差别。核对同一put_bottles_dustbin/demo_randomized：fullbackward32000补测从100046开始，100049为第2个有效rollout，70条完成37成功；full21480补测从100043开始，100049为第6个有效rollout，70条53成功；PatchWAM42960补测从100045开始，100049为第2个有效rollout，70条55成功；本轮从100049直接开始，第二次setup即不稳定，0有效rollout。故100049并非固有无效seed，不能根据本次失败直接这样解释。

当前run_native与PatchWAM42960已完成补70入口仅ckpt_setting标签不同，continuation_adapter各轮SHA相同db73c74e2e81ea39前缀。runtime/envs/_base_task.py四轮当前所指同一文件，SHA448f7152b65cb9102217cf5463aa821d72810ca56f63d5a797ec7bd43e23e101；历史runtime为共享源符号链接，因此该hash是当前链接一致性证据，不能独立证明历史文件从未变更。

官方get_cluttered_table(xlim=[-.59,.59],ylim=[-.34,.34])在原地执行xlim/ylim+=table_xy_bias，默认list跨调用复用。put_bottles_dustbin偏移[.3,0]。只读提取真实函数到独立CPU命名空间，四次调用的xlim依次[-.29,.89]、[.01,1.19]、[.31,1.49]、[.61,1.79]，证明初始化次数影响干扰物采样范围，同seed不保证同场景，专家setup和模型setup也有不同范围。该复现不加载物理场景，故尚不能把具体wineglass物理不稳定完全归因于此，但它是已证实的协议隐患/本轮与旧轮进程历史差异，优先级高于跳过seed。Base_Task使用非零偏移的任务还包括dump_bin_bigbin；Clean关闭cluttered_table，不经过该入口，其他零偏移任务不受该累加项直接影响。

未修改官方源、未启用跳seed方案、未重写历史成绩。此前仅提出跳过无法重建候选seed处理不充分；应先针对初始化状态漂移进行同seed真实场景复建验证，修复需明确版本和对照，不能混入历史结果冒充同一场景协议。


### 2026-11-08T09:44:11.537508+00:00：按用户授权隔离验证/修复Randomized干扰物范围累积

原因：官方Base_Task.get_cluttered_table的可变默认xlim/ylim会跨setup累积table_xy_bias，已证实影响put_bottles_dustbin和dump_bin_bigbin的Randomized。同seed的专家与policy重建范围不一致，旧补70进程历史不同，不能解释为seed固有无效。用户明确要求尝试处理使评测启动，并核查旧实验是否需重测。

新增独立outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation/bounds_fix.py及私有native入口。仅复制每次调用的xlim/ylim/zlim列表后传给官方原函数，不修改共享官方源码；保持原首调用偏移语义、专家/稳定性/seed/模型/Full10/cache/成功/动作预算和无视频。CPU150次调用、显式传入列表保护及异常路径检查通过。原/修复版真实4090场景对照已发出，先比较seed100049专家/模型重建稳定性与初始actor姿态，再启动修复版两个Randomized各独立native100（不混旧30）。controller1024546，等待实际验证；其余98条件原任务保持运行，旧成绩保留。首个probe因独立目录缺observe_queue导入路径失败，证据保留，已补父目录路径并启动attempt2；不修改模型或评测协议。

风险：该修复是显式场景协议修正，旧Randomized两条件不能直接宣称同一场景；修复后成绩单独版本。对本缺陷而言2/100条件可使全平均最多变化2pp、Randomized平均最多4pp（数学极值，非实测影响）；其他98条件不因此全量重跑。具体模型排序是否变动需这两条件真实新SR，后续比较其他checkpoint也需同修复版本局部重测。


### 2026-11-08T09:46:38.413521+00:00：真实物理对照确认，修复版两条件native100已启动

原版probe seed100049：expert稳定且成功，policy_rebuild报wineglass UnStableError。修复版仅复制clutter范围：expert稳定且成功、policy_rebuild稳定，两个场景初始具名actor姿态在1e-5绝对精度内一致。两个probe退出0（probe用自己的JSON记录环境异常，不作为策略成功率），详细scene_probe.json和validated_physics_evidence.json保留。真实对照支持此异常由范围累积引起，不再仅为CPU推断。共享官方源码SHA保持此前值，未加入跳seed处理。

已实际启动独立修复版put_bottles_dustbin Randomized PID1025830/GPU0/63035和dump_bin_bigbin Randomized PID1025831/GPU3/63034，各从官方100000开始完整native100，Full10/旧缓存参数/真实专家筛选/无视频。状态bounds_fix_validation/corrected100/state.json，后续自动单独生成combined_with_repaired_conditions.json（替换两条件、其余98沿用），不覆盖历史结果。controller1024546与reporter1025737。尚未报新SR；模型有效rollout计数待日志实际记录。

解决：当前失败条件的场景重建根因已通过真实对照确认并隔离修复。仍未解决：历史两Randomized条件的难度/场景可比性，需各checkpoint统一修复版局部重测后更新比较；其他98条件无须为本缺陷重跑。不能把数学最大2pp当实际效果变化，也不能据此宣称所有历史Randomized条件或总体排名失效。


2026-11-08T09:48:24.319861+00:00：修复版真实probe补充核验全部17个具名actor实例（不以name去重，包含重名干扰物），初始姿态均一致。原版expert只有1个wineglass、重建变成2个，修复版两次均同1个wineglass，说明影响不仅位置，也通过采样拒绝/随机数消耗影响实际干扰物组合。两个正式native100的attempt1因resume目录父层级定位错误，在模型rollout前退出，日志保留；修复私有路径后attempt2已连接既有服务并进入官方eval循环，明确preserved=0/remaining=100/language_pool=100。当前远端controller1026646、workers1026751(GPU0)/1026752(GPU3)，reporter1027466；前述旧PID不再活动。官方环境源码未变、无seed跳过，新结果全独立。


### 2026-11-08T10:14:52.426411+00:00：统一修复入口和后续评测规范已落地

用户明确要求整个问题修复并保证后续其他ckpt评测规范，已新增共享benchmarks/robotwin/scene_protocol.py，bootstrap在任务首setup前默认安装clutter_bounds_fixed_v1、幂等且不改官方源。传统/remote/Piper/manifest入口统一；legacy仅全新进程显式复现旧结果。原私有hook改复用共享实现，已运行worker不热改。每runtime记录scene_protocol.json，standard_eval结果包含scene_protocol，旧结果仍legacy_or_unrecorded；manifest写入协议，两个受影响Randomized的缓存key新增版本以自动构建新cache（旧cache保留），误用旧manifest会要求重建，其余98条件缓存兼容。

静态扫描266个env文件的可变默认参数直接修改只发现get_cluttered_table一处；此检查不能证明不存在间接状态/物理解算差异。任务非零table_xy_bias仅dustbin/bigbin，范围影响2Randomized，Clean及其余98条件无须因本缺陷重跑。真实common_entry_probe未启用私有hook，仅使用默认共享入口，专家/模型重建均稳定、全部17actor实例姿态匹配，退出0且协议metadata正确。37项原CPU回归通过；新增结果版本与manifest检查后33项通过，Labtasker集成因本地缺可选labtasker依赖跳过1项；缓存key另用真实函数AST做CPU验证，不冒充完整Labtasker服务测试。

详细规范docs/ROBOTWIN_SCENE_PROTOCOL_FIX_20261108.md，包含单次native100正式口径、30速测/历史30+70分段界限、真实accepted seeds/指令/分母核验、独立会话和无视频、跨ckpt受影响两条件补测要求。未改变模型架构/训练、Full10/cache/compile设置或动作/成功/专家判据。

10:12 UTC阶段：排除两项修复重测，已有91完整100条条件，6966/9100=76.54945%，Clean4177/4700=88.87234%，Randomized2789/4400=63.38636%；不是全50任务最终均值。修复版dustbin1/3、bigbin13/17，低样本不可定性。50任务明细保存在outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/task_success_snapshot_latest.md；剩余原评测及修复版两路继续。


2026-11-08T10:20:50.003400+00:00：完成时间估计（阶段估计，不保证）

截至10:20 UTC，原补70共94完成/5运行/1旧失败（失败Randomized现已由独立修复版完整100替代）。原五路尾数：dustbin Clean61/70、cabinet Clean68/70、cabinet Randomized45/70、bowls3 Clean45/70、bowls3 Randomized34/70；各日志仍推进，预计这些尾部约1.5–3小时。修复版bigbin24/100（20成功），约33分钟含启动，近44条/小时，剩76约1.5–2小时；修复版dustbin5/100（2成功），约33分钟含启动，约9条/小时，最近小窗口约12–16条/小时，95条剩余保守估计约8–11小时（任务1700步预算且当前失败rollout常跑满）。全部闭合主要由dustbin Randomized单路决定，不能用其他任务平均吞吐承诺2小时全套结束；粗略结束窗口11月8日18–21 UTC/北京时间11月9日02–05。未为缩短ETA改变动作预算、专家筛选、seed或success规则。


2026-11-08T10:24:12.546513+00:00：按用户质疑复核修复重测速度，拆开启动与实际执行

真实performance_observer（每约30秒刷盘）与逐步日志对齐，episode完成时间用累计action计数插值，约有30秒误差。dustbin从启动到首动作刷盘139秒（含首轮专家/冷启动），已完成5条中2成功、3失败；三个失败seed100003/100005/100008均1700步，完成间隔分别468.6/541.7/483.8秒；下一成功seed100010为645步、完成间隔195秒。间隔包括中间专家筛选和重建，不是纯GPU推理时间。

累计计时：action6904次1616.35秒，平均0.2341秒/步，约占observer覆盖时间77.66%；RPC220次119.11秒，平均0.5414秒、约5.72%；observation60.39秒约2.90%，其余时间含setup/expert/未覆盖部分。统计项有包含关系，不把所有totals简单相加。近5分钟实际动作速率3.68步/秒。对照本轮dustbin Clean平均0.243秒/步、历史PatchWAM42960 Randomized平均0.219秒/步，修复后未出现成倍的单步性能退化。两进程CPU约92–94%，日志持续推进，无OOM/重启/模型失联证据。

因此初始ETA虽然样本少、未拆启动的论证不充分，但启动仅约2分钟不足以解释总时长；失败rollout跑满1700步是当前主要原因。保留dustbin剩余约8–11小时的暂估，不能由5条推定最终SR或精确完成时刻；后续随10–20条实测更新。独立timing_diagnosis_20261108.json保存明细。未改预算或筛seed以追求更快完成。


2026-11-08T10:27:01.724727+00:00：历史速度对照：同任务dustbin Randomized，原32k补70单attempt无恢复前缀，44644.77秒/70=10.63分钟每条；PatchWAM42960最终成功attempt6亦无恢复前缀，17314.91秒/70=4.12分钟每条（不含之前失败attempt耗时）。当前修复版前5条含启动约6–7分钟每条，落在历史范围；历史场景状态缺陷/模型成功率/并发负载不同，不能当严格性能A/B。当前动作执行0.234秒/步，对比同批click_bell .252、shake_bottle .237、place_empty_cup .267、stack_blocks_two .266，属于同档单步速度。任务总时长差别主要还需结合动作数、失败预算及专家筛选；不将恢复过的其他任务最后attempt除70误作完整条均值。


### 2026-11-08T16:14:20.503241+00:00：进度检查发现修复版bigbin渲染错误，已保留98条补尾

Baseline15000现71/100完整条件，1643/2130=77.1362%（Clean1051/1170=89.8291%，Randomized592/960=61.6667%），同71条件旧Grounding15000为78.5915%，不是全套最终/严格配对。23路运行、6queued。Grounding15000 queue520485仍等待Baseline15000，不提前切模型。

Grounding21480原补70已99完成/1旧失败；剔除两受影响Randomized后98条件真实100条，7409/9800=75.6020%，Clean4392/5000=87.84%，Randomized3017/4800=62.8542%。独立修复版dustbin仍运行，26/47。bigbin虽然native exit0且原始68/100，但第99条前出现OIDN Error，原控制器正确标failed，不能计入正式SR；其有效前缀98条67成功，read_prefix字节证明1520cc19fd2dc49ba81608b3ffa4af6c9fdf7b66fdfb897ae78a8a78add53c5b保留。

新增独立recover_renderer_tails.py复用现有native_episode_resume/validate_result：已在4090启动watcher1492628，GPU2子进程1492665，attempt3只补2条，63034原空闲独立session，原dustbin在途不动。不会重跑原98条，不修改seed、模型或判据；新后续renderer失败亦按有效前缀恢复。原控制器1026646尚维护dustbin内存状态，watcher保存独立overrides并在原控制器退出后协调state/completion，避免旧状态覆盖恢复结果；此前reporter等待complete=true，将自动生成修复后全100条件合并报告。日志/status在bounds_fix_validation/tail_recovery_status.json及recover_renderer_tails.log。此刻只是补尾已启动，未声称新100条验收完成。


### 2026-11-08T16:33:46.496487+00:00：重测速度复核与buffer错误补尾重试修复

16:29 UTC dustbin Randomized修复版50条27成功、23失败，失败均1700步，成功平均645.11步，全条平均1130.36步；同时间Baseline15000同任务11条10成功，成功平均647.9步、全条平均743.55步，样本和权重不同不能据此判最终排名，但当前Guide工作量约1.52倍。最近60分钟Guided约8条，action9600次2833.75秒/3619.87秒=78.28%，平均.295秒/步；最近10/30分钟约.268/.273秒/步，比初始.234增约15–26%。RPC146.07秒约4.04%，obs113.16秒3.13%；不存在把这些包含计时直接相加的结论。Baseline同任务单步约.24–.25秒。额外延迟可能包含轨迹规划复杂度、场景/硬件共享，未做隔离A/B不能把26%全归因并发；4090有效核数71、load35左右，不支持简单CPU全局超载判断。

bigbin补尾attempt3在第一张腕部RGB时cannot create buffer退出，保留的98条不受影响。原补尾monitor只匹配四类renderer错误，遗漏buffer错误导致该失败后未重启，属于恢复调度缺口。已改复用native_episode_resume.ERRORS同一错误清单（含cannot/failed create buffer），增加retry_failed状态；只停止旧CPU watcher1492628，未停止在途dustbin，启动新watcher1514951，按有效前缀继续剩2条并等待可用显存。原失败证据保留，仍不把68/100未验收数当正式结果。当前8–11小时旧ETA未反映后续单步变慢，不能继续承诺该窗口；用最新滚动速度更新。证据corrected100/recent_speed_diagnosis.json及tail_recovery_status.json。


### 2026-11-08T18:03:23.931636+00:00：进度97条件；修复bigbin补尾停滞监控缺口

截至17:59 UTC Baseline15000完整97条件2221/2910=76.3230%，Clean1335/1500=89%，Randomized886/1410=62.8369%；活动三条件Randomized分别dustbin17/27、cabinet9/26、bowls3 18/27，总计另80条，尚余10条且活动条件待完整验收。Guide15000队列仍按Baseline完整结束自动接续。Guide21480修复dustbin42/69=60.8696%，持续正常step日志。

bigbin补尾attempt4(GPU7/1514959)在恢复98条之后、首个新模型rollout之前CPU占用99%且约87分钟无新日志，旧recovery watcher仅child.wait缺停滞超时，导致未自动换卡。已只停止该CPU watcher1514951与该挂起sim1514959，保留全部旧日志/98条有效前缀；未停其他sim/model。新增同现行标准调度器的20min无日志超时/TERM后15s KILL/剩余前缀续跑；加入setup_demo与expert_play_once纯计时标记以定位阶段，不改随机状态/动作/筛选/判据。新watcher1590134，attempt5 GPU1子进程1590146，当前保留98仅补2条，空闲GPU1约24GiB，状态tail_recovery_status.json。原挂起根因仍待新阶段计时，不能把“进程在”当“有进度”；本轮未声明两条已完成。


### 2026-11-08T18:32:08.964963+00:00：Baseline15000最终速测完成，Guide15000补测已自动接续

Baseline15000于18:17 UTC完成100条件3000条并独立原始验收passed：Clean1335/1500=89%，Randomized935/1500=62.3333%，综合2270/3000=75.6667%。原Grounding15000速测2309/3000=76.9667%，差39条/+1.30pp；两Randomized场景版本差异和历史指令/seed非严格配对边界保留，不能单独归因Guide结构。

等待队列已于18:23:59 UTC按授权自动接续Grounding15000：两服务/canonical/Guided三tap/32会话与wire验收后，4090 scheduler1596133、report1596134运行；18:31为28running/72queued，活动已有真实rollout，尚无完成70条的整条件。新总7060，保留2940，目标10000；两个受影响Randomized独立100。

Grounding21480修复bigbin已通过attempt5有效尾部恢复：保留98条，新增2条，最终68/100、exit0、无renderer错误、来源证明通过，18:07完成。dustbin仍运行46/76=60.5263%，剩24条。结合其他98条件7409/9800，当前正式完成99条件7477/9900=75.5253%，不是全套最终100条件。新的watcher1590134协调原controller退出后将自动写最终合并报告。


### 2026-11-09T02:24:19.279939+00:00：进度与修复重测回退的正式更正；已启用实时renderer中止

Grounding15000补齐100：74完成/25运行/1queued，完整7400条5828成功=78.7568%；Clean3696/4100=90.1463%，Randomized2132/3300=64.6061%。同74条件原30为79.5045%，差-0.7477pp；是子集，不替代全100条件原76.9667%。Baseline15000完整结果仍2270/3000=75.6667%，未改。

Grounding21480 bigbin修复100验收68/100保持。dustbin此前报76等是未验收原始日志计数，不能继续当有效进度：attempt2第一条OIDN OOM在2026-11-08 11:10:57，read_prefix仅16条有效；attempt3第一条OIDN OOM在19:58:49，仅22条有效；attempt4第一条OIDN OOM在2026-11-09 02:14:22，仅24条有效（15成功）。这些都是渲染错误后继续生成的未验收结果，严格丢弃错误之后记录，不能混入正式SR或宣称76条已有效。有效前缀及Python RNG/来源字节链均保留，不回滚已验收bigbin或其他98条件。

原因之一是原私有corrected100/补尾恢复仅在child结束后验renderer错误，尽管原大队列scheduler已有实时失败处理，这个独立补尾脚本遗漏，造成重复无效工作。已只停止watcher1590134和已知renderer失效dustbin子进程2195548，保留所有日志。watcher统一使用native_episode_resume.ERRORS，每3秒读日志尾部，首次renderer错误立即TERM、15s后必要时KILL；保留20min无进度重试；CPU提取真实监控AST注入OIDN验证通过（没有向真实进程发测试信号）。多轮实测OOM后本私有补尾重试门槛从6GiB提高12GiB，等待更充裕RTX显存，不改RT/denoiser/模型/成功判据。新watcher2226154，当前waiting_gpu、保留24、剩76；其余Guide15000并行不中断。后续状态查询必须用read_prefix而非裸Success rate最后一行报告这项进度。

因此21480当前仅99条件已正式完整，7477/9900=75.5253%，最后一条件尚未完成；旧8–11小时ETA已不适用。尚待解决：足够显存下完成最后76条及最终10000合并；不能把基础设施异常记为模型失败。证据corrected100/jobs/demo_randomized/put_bottles_dustbin各attempt、tail_recovery_status.json和failfast_monitor_cpu_test.json。


2026-11-09T04:04:25.736639+00:00：修复dustbin在GPU1已于03:08从24条有效前缀恢复，现read_prefix确认31条18成功，无新renderer错误，日志持续推进，剩69条。bigbin已验收68/100不变；99完整条件7477/9900=75.5253%仍非全套最终。后续继续只用有效前缀报告进度。


2026-11-09T07:12:35.064484+00:00：最后dustbin修复read_prefix确认70/100有效、39成功（55.7143%），日志持续推进，无新renderer错误，剩30条；bigbin68/100及其余98条件不变。当前99条件7477/9900=75.5253%，待最后一条件完成后自动完整合并。


2026-11-09T09:14:45.222306+00:00：dustbin修复read_prefix89/100有效、50成功，剩11条，日志推进；bigbin68/100及其余98条件保持。全部100条件最终结果仍待最后11条完成。


2026-11-09T10:04:12.227248+00:00：最后dustbin修复read_prefix94/100有效、51成功，剩6条，日志推进、无新renderer错误；其余99条件正式7477/9900维持，完整10000最终仍待收尾验收。

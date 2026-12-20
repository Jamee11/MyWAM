# 本机Piper baseline结束后接π0.5 Piper2epoch

时间：2026-11-11T13:07:34.880918+00:00。用户授权本机GPU4–7续接π0.5 Piper训练，正常启动而非先跑多轮短测；全局bs64，明确首次更新前OOM才全局48、32回退。北京时间2026-11-12 14:00重点监督，轻量跟进从现在开始，避免前序提前结束而漏接。

## 当前真实状态

监督PID2743320，输出/remote-home/jinminghao/OpenWAM/outputs/pi05_piper/after_baseline_20261111T130410Z，status=watching_predecessor，原baseline torchrun2602130/startticks3440331606仍运行。监督首次运行因冻结副本的相对ROOT层级错误在导入前退出，未启动训练/模型，修正为明确项目ROOT，已用实际冻结脚本--help导入验收再启动；旧报错保留supervisor.log。现在status心跳已确认，尚未启动π0.5 GPU训练。

## 实际训练合同

- π0.5代码/环境：/remote-home/jinminghao/openpi，.venv/bin/python，官方JAX pi05_base/params（现有CRC/CPU checkpoint恢复验收记录）。调用现成examples/openwam/train.py，不修改OpenPI核心、不加Sidecar/Guide/PatchWAM，不另跑测试训练。
- 数据：OpenWAM/datasets/piper_train_rgb_only_20261110/manifest.ready.json，9566条/35任务/1404781窗口，仅train/selected_for_midtrain，三RGB视角、绝对EEF20D，horizon32。与现baseline全Piper集合相同的精简版本；π0.5使用自己独立的全训练集quantile normalization，不套OpenWAM minmax。norm provenance的manifest SHA已复核相同。
- JAX单进程/FSDP4，CUDA_VISIBLE_DEVICES=4,5,6,7，不用torchrun/不做acc。全参数训练、EMA.999，原pi05_libero recipe，LR峰值2.5e-5/warmup1000/cosine2.5e-6、8workers，完整2epoch。
- 用户已纠正batch口径为全局；64/48/32对应每卡16/12/8。总更新依次43898/58532/87798（2×floor(1404781/globalbatch)，原版drop_last），不是每卡64/48/32，也不是全局256。各自独立exp、log和checkpoint目录，低batch重新计算两epoch预算。
- 每5000 loop步及最终保存，沿用原Orbax完整state/EMA、max_to_keep1。官方目录编号为loop index（首Step0已完成一次更新），不与OpenWAM的step号混为一谈。

## 衔接

前序锁定本地Piper baseline实际retry_attempts/001/runs/2026-11-10_12-06-11，最终10976更新。监督每30秒看rank0步数，在10626（剩350次更新，约74分钟）提前顺序读取官方params所有文件到OS page cache，不创建GPU上下文或重复构造模型。模型/JIT正式加载必须等GPU交接，不能谎称CPU page cache就是已加载完整π0.5。Python/JAX依赖CPU配置导入提前预检，GPU模型与首次JIT仅正常启动时一次执行；除明确首步前OOM，不额外做多轮加载实验。

前序launcher退出后复用completion_errors：四rank最终10976、final Saved标记、最终safetensors结构/长度全通过才写predecessor_complete.json。等待GPU4–7每卡>=78000MiB空闲，5秒轮询后直接启动π0.5，清理旧torchrun/Slurm/JAX_PLATFORMS等继承环境，不停止任何外部作业。

正常训练按64开始。失败日志明确OOM且无Step N: loss更新证据、也无Orbax数字保存目录时才降48，再32；任何非OOM、已有更新后OOM或最小batch失败均停止并保存原日志，禁止悄悄重置训练进度。训练状态每10秒记录初始加载/JIT/已观察更新和实际PID。

共享服务器无法做Slurm式GPU预留，不能保证别人在放行后不抢占；目前通过提前权重文件预热/5秒轮询/直接训练缩短空窗。JAX首次模型初始化及JIT仍需时间，不承诺零秒切换或GPU利用率始终100%。原π0.5整模型四卡训练未做过生产验收，bs64能否稳定和步速须实际首更新后确认。原数据控制语义/真实部署frame、对照初始化与预算差异等既有边界保持。

## 文件

- 实际监督脚本：/remote-home/jinminghao/OpenWAM/outputs/pi05_piper/after_baseline_20261111T130410Z/supervise_after_baseline.py
- 规格/状态：spec.json/status.json/controller.json
- 启动：launch.json，recipe_pergpu16/12/8.json（其中global_batch字段明确实际口径）
- 训练日志：train_pergpu16/12/8.log
- 独立权重/状态：/remote-home/jinminghao/OpenWAM/outputs/pi05_piper/after_baseline_20261111T130410Z/checkpoints/pi05_openwam_piper/...
- 指针：outputs/pi05_piper/current_after_baseline.json
- 检查：preflight.json（真实manifest/norm provenance、更新前OOM拒绝重启断言、batch与2epoch预算），openpi_source_sha256.json（准备时源码留证，非声称后来文件绝不会变化）。

新配置/监督脚本仅在OpenWAM outputs/pi05_piper中，不修改远端OpenPI Slurm作业或既有环境。CPU进口检查完成结果另记；新GPU首更新/峰值/最终checkpoint与真实恢复待验。

## 最新口径覆盖：有效全局256，微批64×累积4（2026-11-11T13:17:14.775087+00:00）

用户最新指定每卡微批16/4GPU/acc4以对齐OpenWAM有效batch256；此前全局64/48/32与43898等更新预算均被本节替代，不再执行。现成π0.5官方JAX train_step没有梯度累积设置，不能直接写acc=4而仍每微步AdamW。

新增独立OpenPI适配examples/openwam/gradient_accumulation.py、train_accum.py，官方scripts/train.py、旧examples/openwam/train.py/cluster入口不改，因此远端排队作业仍沿用原版本。新entry仅在当前进程覆盖official.train_step，复用原archive数据/官方model/AdamW/Orbax主循环。

实际--batch-size=256是有效整批，dataloader一次读取256；JIT train_step把输入分4个global64微批，lax.scan依次前后向并累计梯度，平均除4之后只调一次tx.update（含clip/AdamW/LRcounter）、EMA和step+1。每个微批使用fold_in(step,microindex)独立随机键，分布语义一致但不声称和一次性256随机采样逐位相同；每个微批输入显式DATA_AXIS sharding，防scan维被当成设备分布轴。累积态只在一步内部，不改变TrainState或checkpoint格式，不在跨optimizer步保留未完成梯度。

首选global micro64/perGPU16/acc4/effective256；若首个更新前OOM，切global micro32/perGPU8/acc8/effective256。不再使用micro48，因为256不能被48整除，避免不等权尾微批或改变有效batch。两种方案完整2epoch均10974次optimizer更新（原版2×floor(1404781/256)，丢不足尾批），比OpenWAM补齐尾批10976少2次，不能说尾部协议完全一致。

LR预热/衰减、EMA、logging、每5K保存和总步数全部按有效optimizer更新计，不额外乘acc。保留原π0.5权重、三图绝对EEF20D、quantile norm、FSDP4、clip1/EMA.999/peak2.5e-5。不声称只对齐batch就解决初始化、增强/损失/有效样本budget等全部对照混杂。

等待监督2743320已在确认无launch且watching_predecessor后停止，仅更新π0.5待运行规格，原baseline2602130持续训练。新命令构造和已有更新后禁止重启断言通过；CPU数值/四虚拟设备检查完成后恢复监督，真实四卡大模型/JIT和峰值显存仍待生产启动。测试不加载大模型或占GPU，不额外做多轮实际训练加载。

2026-11-11：π0.5有效batch256累积适配最终CPU检查完成：单设备5项与四虚拟CPU设备6项通过（四设备包含scan微批分片/全批梯度数值一致），入口参数转发断言通过。新等待监督2746084已恢复，实际状态watching_predecessor，baseline2602130仍运行。首选每卡16×4×acc4；首步前OOM fallback每卡8×4×acc8，有效batch始终256，2epoch10974 optimizer更新，裁剪/EMA/LR/保存均按macro计数。实际模型四A100显存、JIT、吞吐与真实Orbax恢复仍待，不能用CPU小模型检查替代。证据accumulation_tests.log、accumulation_four_cpu_tests.log、preflight.json及状态。

### 2026-11-11T15:11:32.729239+00:00：π0.5提前加载进程＋OOM显存回收保护

用户要求前序快结束时即启动π加载，监控加载过程；OOM掉进程后先占回空闲GPU显存，再加载小微批。更新的只有待启动本地π监督与独立train_accum入口；原baseline2602130继续运行，无提前中断。新监督PID2753949。

前序达到10626更新时，立即启动真实π训练入口与保护辅助进程：入口先只用stdlib顺序预热官方params文件到页缓存，等待前序完成标记；保护进程预先import torch但不调用CUDA。基线最终10976四rank/保存标记/文件长度/launcher退出验收后，等四卡容量够，保护进程立即持有当前可用显存并留每卡4GiB用于框架上下文；才发前序完成门槛让π加载框架、用原restore_params(...restore_type=np.ndarray)把官方51张量解析到CPU。hook缓存这棵树供正式weight_loader同路径np读取复用，不二次磁盘恢复，不改数值；测试校验对象恒等/只调用一次原restore。

CPU权重ready后，监督要求保护释放并收到确认，再放行π正式GPU模型/优化器/JIT。模型GPU阶段每秒检查进程/训练loss日志，首次更新前OOM才自动每卡16acc4→每卡8acc8，effective256/10974预算不变；观察到OOM退出后先令预载好的保护进程回收当时可用显存，再启动小微批的pagecache/CPU准备。已有更新后OOM不从头重启，保存状态并保持回收的显存等待人工恢复；非OOM不以缩batch掩盖，释放自有保护并报错。

保护只分配实际空闲显存，保留4GiB余量，不结束他人作业、不声称资源独占。guard PID/status/command按sequence确认，CPU加载页缓存/cpu_weights_ready/gpu_release/launch/exit日志按候选目录独立。原state恢复与EMA/clip/gradient平均规则不改。初始完整权重CPU解析是前序结束后在保护下进行，结束前仅页缓存预加载，不能把它误称已经构造GPU模型；首次JIT必须留到正式启动。

3项无GPU检查通过：保护CUDA不提前触碰/hold-release-stop；真实hook对象一致且不重复restore；完整模拟控制器OOM路径中顺序为launch16/hold/release/OOM-hold/launch8/hold/release/stop。6项gradient/四虚拟CPU设备回归此前通过。没有额外大模型短测。实际保护与π在四A100共处、13.4GBCPU树真实预载及GPU峰值/JIT/恢复仍待生产验收。共享竞争可能发生在释放与模型分配的短窗口，无法通过普通进程保证绝不被占。

### 2026-11-12T04:02:13.976136+00:00：π0.5保持有效256的有限微批吞吐比较（用户授权）

用户希望bs16可运行且余量大时，增微批/降acc并尽量连续占用GPU。采用同一π进程的局部host包装，新增examples/openwam/microbatch_tuning.py；仅通过official entry模块的jax代理截获对应train_step的JIT，初始化/其他jit调用及全局jax模块不改变，原upstream源码不改。当前主baseline继续，不额外加载第二套完整训练。

先16/acc4正常更新；首5次热身后同步计时10次完整optimizer更新，得到中位数。若显存足够安全容纳一份当前模型/optimizer/EMA状态副本并另留8GiB，尝试32/acc2，再64/acc1；若初始fallback8/acc8，则可先试16。容量看物理空闲和本JAX进程已知可复用pool（runtime未提供counter时贡献0），不足则跳过，不宣称已测出硬件极限。

候选用逐叶copy并逐设备buffer pointer核验与原状态完全不别名，再按原donate_argnums执行候选一步。成功且loss/grad_norm/param_norm有限才提交结果，这一步就是下一次正式更新，不额外重复样本或计数。原状态保留直到候选异步计算全部block_until_ready成功；候选OOM或其他检查失败，记录具体异常，丢弃副本，继续原训练函数与原模型/optimizer/EMA，不回滚已完成更新、不从Foundation重启。只在可恢复的JAX异常范围内保证该逻辑；进程级/驱动级致命故障仍交原父监督处理，不能承诺硬件故障下不丢未保存更新。

每候选5次热身/10次稳定计时，最终保留实测中位更新耗时最短的compiled函数；较慢配置只切回原函数，模型/优化器状态继续保持最新。全部global256/2epoch10974宏更新、LR/EMA/5K保存预算不变。调节累积改变FM随机键分组，因此不声称与固定微批逐位同随机轨迹，但没有增加或丢弃已提交宏更新。结束后取消逐步同步计时，只保留普通训练调用。编译和副本复制阶段仍持有原模型与状态，显存不会因候选准备主动清空；也不因此保证计算util一直100%。

实际状态写stage_pergpu*/microbatch_tuning.json，父监督读取active_accumulation回报真实perGPU微批，避免launch初始16被误当最终值。等候中的监督已暂时停下修改环境，当前无π模型启动；原baseline2602130仍正常，检查完成即恢复等待。CPU测试覆盖真实donation副本安全、连续参数/Adam/EMA/step、模拟副本已删除的OOM回退、余量不足跳过、局部JIT代理，结果另行记录。原共享资源竞争、JAX大模型首步/峰值及真实恢复未验事项保留。详见docs/PI05_PIPER_LOCAL_AFTER_BASELINE_20261111.md。

2026-11-12：微批调优检查完成：4项CPU真实donation/参数-Adam-EMA连续性/候选副本被删除后OOM恢复/低余量跳过/局部jit代理检查通过（4tests，103.5s）；3项显存保护/CPU预载/完整模拟OOM衔接回归仍通过。初次测试在EMA与参数共享buffer的非生产初始fixture上触发重复donation，修正fixture为独立EMA buffer后复验通过，未操作任何实际GPU或生产模型。新监督2779533恢复watching_predecessor，原baseline2602130仍运行。实际微批变更会写microbatch_tuning.json且父状态读取真实acc/每卡微批；GPU吞吐/峰值/候选OOM可恢复性尚待正式启动验证，不能声称已找到最快batch。

### 2026-11-12 06:52 UTC：前序完成、π首次初始化OOM及保护回退

本地Piper baseline四rank10976已于06:20:20Z到达终点，父状态complete，最终交接验收已放行。π16/acc4 CPU权重51张量/13413735488 bytes已解析，06:23:31Z释放保护并进入官方训练初始化。06:33:50Z在init_train_state的jax.jit(init...)处申请1207959552 bytes时报RESOURCE_EXHAUSTED，尚未进入训练循环/无Step更新，不是已确认的microbatch激活OOM。

监督自动hold（sequence4），保留四卡显存后转入π8/acc8，global256预算不变；当前PID2790513/保护2784736/监督2779533。08候选page_cache_ready存在、predecessor_verified存在，cpu_weights_ready尚未出现，进程D态/wchan=cxiWaitEventWait，符合共享存储I/O等待迹象，但没有完整堆栈证实唯一慢点。保护当前实际持有约80.36/80.36/79.10/79.10GB，未丢四卡；不能把保护显存占用或加载进程存活当GPU训练成功。原16失败日志及候选08目录独立保留。

初始化失败与batch大小关系未定，需在后续初始化前记录JAX allocator bytes_limit/in_use/reserved及物理空闲，区分allocator配置、复制/分片瞬态和外部占用；此刻没有擅自改变官方初始化、权重、dtype或训练损失。首次实际更新/吞吐/动态增微批仍未验，不能继续给π训练完成时间。

### 2026-11-12T07:12:29.407275+00:00：纠正π初始化OOM归因与过早放卡，恢复16/acc4等待

用户指出已有四A100、两视角π0.5 global64/acc1训练成功，要求核对。查原source：模型init_train_state只接受config/rng/mesh，内层init参数为rng/partial_params；未执行batch的forward或gradient。Piper与单臂都使用同Pi0Config(pi05=True,action_horizon32)、原32D动作padding，因此当前初始化错误不能据此归因三相机或每卡16激活。16/acc4在06:33:50Z失败，08/acc8又于07:05:17Z在同init函数申请1207959552 bytes失败，均零正式更新，盲目缩微批没有解决定位。

07:02实查物理4–7各约63200MiB/high util，但π2790513仅424/416/416/416MiB、保护2784736仅414MiB/卡，两者之外约62GB占用未识别。原保护06:23:31释放后，π仍需约10分钟取首batch/trace，造成无自身显存保障窗口；确有严重非本π/保护占用足以使18GB剩余容量无法容纳初始化，不认定是模型不支持4卡。首次16失败的精确外部PID/时序仍不完整，不能唯一归因该次全部峰值。

此前“保住四卡”说法不准确：当前只能保护每卡约14.97GB余量，另约62GB仍由未识别占用持有，不能称四卡独占。两个π失败进程/父监督已自行退出；未对他人发信号。原保护继续hold，无释放，旧输出和日志保留。

修正为独立输出/remote-home/jinminghao/OpenWAM/outputs/pi05_piper/jax_reservation_fix_20261112T070741Z，复用现有保护PID2784736/startticks，避免释放它占有的余量；新监督2799287/新预载2799288，状态waiting_for_four_gpu_capacity。每秒容量检查与增量hold，只有可用＋自有保护>=78000MiB/卡才进入交接。仍从官方pi05_base开始每卡16/acc4/global256，完整Piper9566train/2epoch10974更新，Guide/PatchWAM无，旧稳定梯度累积数学及有限16→32→64吞吐调优不改。

关键变化仅allocator/时序：新运行XLA_PYTHON_CLIENT_PREALLOCATE=true、XLA_CLIENT_MEM_FRACTION=.95（安装的jaxlib0.5.3实际parser支持该新变量，清除旧alias避免冲突）。预载进程在保护下完成framework imports，写backend_ready后等父进程释放保护；放行后立即jax.devices('gpu')＋逐卡scalar device_put，优先建立JAX自己的95% pool，写jax_allocator_ready含四device memory_stats，再恢复CPU NumPy权重树/首batch/初始化。慢CPU和数据阶段显存由真正JAX进程持有，不再先全释放、等待多分钟才分配模型；原CPU weight复用hook保留。该设置改变显存分配/上限，不改权重dtype、loss、optimizer或模型分片数学。参考官方JAX显存说明：https://docs.jax.dev/en/latest/gpu_memory_allocation.html 。

现在仅在日志已出现Initialized train state后、首次更新前OOM才减微批；初始化/allocator OOM保留现场和显存，不再用降batch掩盖。新状态回报allocator/CPU恢复阶段；新7项无GPU测试通过，覆盖先JAX池再restore、旧模式兼容、复用旧guard、不在init OOM时降batch、梯度阶段OOM先hold再小批。真实95%池建立/四A100初始化和首更新尚未验。当前仍有约62GB占用，不能立即开训；共享抢占短窗口与95% pool剩余CUDA库空间是否充分需实际验收，不宣称已修好全程GPU训练。

# Aloha10训练消融五模型：标准100条评估接续

更新UTC：2026-11-18T11:37:09.090175+00:00。源目录 outputs/1118-ablation-for-part，根TRANSFER_COMPLETE.json确认五组54文件SHA验收；每组最终checkpoint_step_2995，5epoch/2995optimizer/5990micro。它们同Foundation154000起点、固定10任务500Clean轨迹、PatchWAM、global256/GAS修复；不是旧15000权重推理Write-Off实验。

## 十个任务（直接来自五组config.dataloader.tasks，完全一致）

1. `adjust_bottle`
2. `beat_block_hammer`
3. `handover_block`
4. `place_bread_skillet`
5. `place_burger_fries`
6. `put_bottles_dustbin`
7. `place_object_basket`
8. `place_cans_plasticbox`
9. `stack_blocks_three`
10. `open_microwave`

每任务demo_clean100＋demo_randomized100=200条，10任务2000条/模型，五模型10000条。原官方专家可解seed扫描从100000，RT/场景fixed_v1/成功/动作预算不变，无视频；每次32步动作、10步去噪、CFG1、三视图384×320、双臂EEF20→原模型80槽位、cache.99/max3。五组统一Eager不compile，减少优化策略混杂，保持既有Aloha原生推理路线；不动任何已测Piper/ManiSkill数学。

## 正确消融含义

|模型|训练配置active_stage_indices|实际tap|Read/Refine/Write|Guide|
|---|---|---|---|---|
|baseline|无Sidecar|无|均不存在|关闭|
|full|[0,1,2]|[7,15,23]|三层均运行|关闭|
|shallow|[0]|[7]|仅浅层完整Read+Refine+Write|关闭|
|middle|[1]|[15]|仅中层完整Read+Refine+Write|关闭|
|deep|[2]|[23]|仅深层完整Read+Refine+Write|关闭|

不是关闭同名stage、不是只Write-Off、不是token reset，也不能用Full权重替代。源码现有normalize_stage_indices先按原顺序初始化再仅注册active模块；单stage state_dict的stages.0对应config中的实际tap7/15/23，不能把middle/deep注册索引0误当浅层。CPU safetensors header读出：Full117个stage张量/0,1,2；单层39个/0；Baseline0个。strict架构加载应保留，serve_stage_checked.py还会检查config/arch.active_stage_indices、tap_blocks、ModuleList长度和guidefalse，两个真实Aloha fixture各重复两次有限32×20，前向hook确认实际Read/Refine/Write只调用训练保留的stage。GPU未验收不得派发，不用旧Guide .5的启动器。

## 资源和接续

当前三组Piper100全部完成且complete100_results.json审计通过才放行，等待PID764125，queue_status.json现waiting_current_three_piper100，不占新GPU/不终止现有rollout。五个已完成旧ManiSkill Sidecar服务按PID/命令精确一对一替换：A100 GPU2旧model6→新baseline，GPU3旧model1/model4→full/shallow，GPU4旧model2/model5→middle/deep。先结束一个旧实例并立即启动对应新实例，等真实加载/验收/服务监听成功再释放下一个；不集中清空A100卡、不使用假占位、不关闭保留的三类Piper模型。旧模型若已经退出则不按同号PID盲目kill。

新五组31xxx–314xx各32独立WAMPolicy会话，模型GPU推理每实例锁串行，A100仅推理无仿真。L20和4090 SSH -L只映射loopback；4090优先仿真，L20余量协同，每实验最多32、L20最多16、每卡4/5632MiB真实容量预算、逐步加载；该预算只影响调度，不影响动作成功。保留当前已运行模型和数据。每个模型ready后可以先启动自己的任务，同时下一模型加载；同一task/domain一条native100续跑队列，未完成前缀按原accepted seed/RNG/provenance恢复，避免整组重测。

同native官方专家协议但跨checkpoint accepted seeds可能不同；本轮不引入预筛选/重选seed、不用模型胜负挑场景，完整日志记录实际accepted seeds/语言。不声称跨模型逐输入严格配对；若分析因果，需保留该边界。推理训练manifest环境变量仅作配置解析，评估不加载训练数据；源训练manifest在本L20未发现原绝对路径，此项不等于RoboTwin资产缺失，实际GPU模型和sim初始化验收仍待。当前source norm/tokenizer和fixture已本地可读。

## 记录与结果

输出 `outputs/robotwin_eval/aloha10_stage2995_five100_20261118`：experiment_plan.json、五组checkpoint软链接及原config/norm/tokenizer、队列状态、model_replacement_receipts.json、每模型validation.json/actual_stage_calls、eval30/state.json（目录名字沿用调度器，目标明确100）、live_report.json、最终final_results.json，根comparison.json合计五组。最终每组检查20条件×100完整、unique accepted seeds、逐attempt provenance及实际模块验收，不按部分均值称最终。watcher每30s检测远端controller，非complete且退出才接管恢复；NVML非阻塞查询避免此前显存查询超时终止队列。没有发布/覆盖历史Aloha默认脚本或训练源码。

目前已完成配置/任务/权重结构核对、私有脚本编译；现有CPU stage计划和模块单层测试正在复查，GPU验收及成功率需当前Piper结束后才有，未宣称已评估。


### CPU准备验收完成
五组config/norm/contract预检查全部passed（preflight_config_contract.json）；确认训练active stage与contract.tap_blocks一致且Guide关闭，baseline确无Sidecar。现有17项stage/config/前向/严格checkpoint重载及监督预算CPU测试全部通过（197.64秒，cpu_stage_tests.json），未新增或修改共享模型/训练逻辑。当前queue764125正常等待三Piper100均完整验收，尚未部署新模型或报告新成功率。


### 2026-11-19T02:11:04.071010+00:00：五组Aloha10部署验证类型错误修复
三Piper100结束后已自动替换第一份已完成ManiSkill服务，A100 baseline加载成功但fixture验证把engine.generate返回的numpy.ndarray调用detach，02:08退出；其余四组未部署，全部rollout仍0/10000，不能称已在评测。仅私有serve_stage_checked.py兼容Tensor/NumPy动作转换，保留32×20/有限值/重复一致/实际stage hook/Guide-off检查，未修改模型或推理参数。编译通过，02:11左右远端loader3655719已重新启动，原waiting进程继续等待manifest后启动仿真；保留旧失败日志和Piper全部服务。GPU验证及真实首rollout仍待通过。


### 2026-11-19T03:16:51.100481+00:00：Full缓存适配遗漏修复，Baseline低成功率待诊断
Baseline已通过GPU验证并20路仿真真实推进，03:15为180/2000，4成功2.2222%，Clean1/98、Random3/82，明显异常低，不能据此宣称模型最终性能。确认实际aloha-agilex、源2995权重、归一化20D/80D映射、32exec10denoise与无视频，后续仍需定位低分根因。Full在generate入口拒绝dit_cache，原因新私有serve遗漏此前Sidecar标准sidecar_fast_runtime.install；已仅补回现有适配，不关闭cache、不改共享模型，Stage hook/重复输入验收保留。Loader增加保留已ready/live模型的接续分支，避免重启baseline；远端loader3660853已启动重试Full，后三组尚待部署，未冒称五组均运行。


### 2026-11-19T04:03:06.862004+00:00：五组全部通过部署验证，但闭环结果异常
04:02报告五组均已启动：Baseline304/2000（5成功1.6447%）、Full64（0）、Shallow30（0）、Middle1（0）、Deep0。并发分别20/17/13/2/1，合53（4090十、L20四十三）；中深层启动较晚且多次出现Robot left/right_planner缺失的场景初始化错误，不可把进程存在称全部健康推进。Full/Shallow同样极低，不足以认定消融真实效果；缓存适配已补回且五份validation.json均通过，模型加载/实际stage hook正确只证明结构路径，不证明闭环输入动作完全正确。后续需检查共享评测输入/归一化/动作及训练成品，不将当前低分用于论文结论。旧错误日志保留。


### 2026-11-19T04:13:50.491589+00:00：五组Aloha10共同低分根因已数值复现并修正
新Aloha配置漏source_quaternion_order:wxyz，默认xyzw同时破坏状态和动作姿态；10真实训练样本证明旧动作旋转约120度错误，修正状态与训练完全相等、旋转往返<5e-6度。旧结果全部排除并保留INVALIDATED标记，独立wxyz_corrected_20261119目录五组重新启动，模型权重/训练/共享默认配置不改。另一故障为跨组启动无共享显存预算导致Curobo warmup OOM→planner属性缺失，新增仅该五组共享启动容量记录。详细docs/ROBOTWIN_ALOHA10_STAGE2995_EVAL_DEBUG_20261119.md。尚待首批闭环结果确认，不能把编码修复等同最终性能恢复。


### 2026-11-19T04:17:22.887280+00:00：修复后的首批闭环验证与并行恢复
修正后最新2026-11-19T04:17:08.843278+00:00真实闭环共10条/10成功，主要来自Full/Shallow/Deep首批任务，尚不能代表10任务最终成功率。新目录所有client日志截至本次检查无Traceback、无OOM。数值证据与首批闭环恢复共同支持四元数接口错误是旧低分的主要原因；训练收敛好坏仍需正确完整评测，不能预先保证最终分数。已将五组private runtime total_simulators从4提至20（全部20条件），L20每组允许16；跨组共享6144MiB启动预算/180秒记录及实际显存约束仍保留，4090优先，不改推理或标准评估逻辑。后续正式数据只来自wxyz_corrected_20261119。

# ManiSkill执行8步与完整32步：历史来源和配对试验

2026-11-13T14:38:17.215132+00:00

73.125%（1170/1600）的旧Sidecar20872实际deploy inference_horizon=8，运行sidecar_contract.json也为8；训练生成长度始终32。其后Baseline、Guide41744亦为8。代码SyncInferenceExecutor只把actions[:inference_horizon]加入buffer，执行8后丢掉其余24、读取最新obs重新生成32。因此8/32是行为差异，并非纯速度开关。

历史来源：docs/MANISKILL_BASELINE_EVALUATION_20261019.md第76–78行记录，原ManiSkill适配为沿用既有DiT4DiT replan8，与OpenWAM默认全32不同。当前已查到的是历史适配记录与实际运行合同，没有8优于32的直接配对实证；不能把该本地选择称ManiSkill/OpenWAM官方强制标准，也不能仅从专家数据采集action_horizon8推出模型评测必须8。原OpenWAM使用说明说明inference_horizon=null即完整chunk，预测32与实际执行长度是不同概念。

用户质疑后新增独立受控对照：当前Guide30000同一checkpoint/同480case，先完成历史exec8后接exec32。新目录outputs/maniskill_eval/guide2epoch30000_exec32_l20_8task30_20261113；原eval不覆盖、不将新32结果混入旧8平均。两份部署配置字典差异仅inference_horizon8→32，plan字节完全相同；Guide/cache/FFN/10denoise/EEF10/native600/20Hz/seed/reset/无视频保持。新32同L20 GPU1主体/GPU5 T5，GPU4/5/6最多24sim，排在当前30000 exec8后自动启动，当前queue_status为waiting，不谎称32仿真已跑。没有安排旧73%模型的32或41744的32，后续若需要应另立同checkpoint配对，不能交叉模型归因。

此安排旨在判断执行窗口是否影响本组Guide30000结果；8会更频繁闭环但不一定更高成功率，32减少推理调用也不保证更高成功率，必须实测。不更改成功判据、600步动作预算或训练数据。


## 用户要求缩成3任务诊断

2026-11-13T14:45:46.200845+00:00：仅pick_cube、push_cube、lift_peg_upright，每任务Clean30/Hard30，每个执行方案180，共360条；不是两组各480。停止原480 dispatcher与24sim，归档其status_before_reduction/原worker日志，源模型1427723保留，已完成选中case1条保留且只按ID补未完成。新exec8_diag3队列接管原GPU1/T5GPU5模型、同policy会话，不重载权重；后续结束正常释放自有模型，exec32同180case自动续上。32原480plan保存在plan_full480_before_reduction.json，未覆盖原已有结果。

当前exec8实际9worker初始化、preserved1；32 watcher首次启动早于新前序status创建而退出，已保留错误记录并在status实际存在后重新启动，没有静默等待死进程。task/cond/seed/EEF/Guide/cache/FFN/native600预算保持，唯受控差异仍为执行8或32。报告结果应称3任务诊断，不能称8任务综合成绩。

## 2026-11-13T16:55:05.928555+00:00 实测进度

Exec8于16:41UTC完成180条，28/180=15.56%（Clean18/90=20%，Hard10/90=11.11%）。Exec32已自动接续，18路L20仿真，当前63条完成、63条成功；早完成样本有成功更早结束的偏差，不将临时100%当最终成功率。相同已完成case在exec8为12/63。两plan完全相同，逐条id/task/condition/split/domain/seed核对一致，deploy配置仅inference_horizon8→32。详见新run paired_live_comparison.json。初步方向32有明显改善，但须完成180条再报告最终效果，不外推到旧73%模型或8任务全评。

## 2026-11-13 17:07UTC 两组完整结束

用户17:08要求终止诊断并切换41744完整1600时，32组已于17:07:31自动完整结束，所有自有模型/仿真已释放，无需截断或重复kill。Exec8 28/180=15.56%，Exec32 169/180=93.89%，+78.33pp。两组都180条，同180case，非之前成功先结束的63条中间值。此为Guide30000三任务诊断，不是8任务成绩或历史73%模型的32步结果。

|Task|Condition|Exec8|Exec32|
|---|---|---:|---:|
|lift_peg_upright|Clean|3/30|26/30|
|lift_peg_upright|HardRandom|2/30|24/30|
|pick_cube|Clean|7/30|30/30|
|pick_cube|HardRandom|2/30|29/30|
|push_cube|Clean|8/30|30/30|
|push_cube|HardRandom|6/30|30/30|

接续：Guide41744采用32执行/10去噪/完整1600原case清单，独立run guide2epoch41744_exec32_l20_8task100_20261113，不复用其旧8步480条成功率。

## 2026-11-14：Guide30000 exec32与Baseline逐条配对

按Guide30000的原180个ID从Baseline20872完整1600中选取，逐条id/task/condition/split/domain/seed一致。Guide169/180=93.8889%，Baseline176/180=97.7778%，低3.8889pp。pick_cube与push_cube各条件成功数相同，净差7条全部来自lift_peg_upright（Guide50/60、Baseline57/60）。配对结果双方成功166、Guide独有成功3、Baseline独有成功10、双方失败1；不能把成功率相同误解为逐条动作/结果都完全相同。原始记录见guide2epoch30000_exec32_l20_8task30_20261113/paired_baseline20872_comparison.json。

|Task|Condition|Guide30000|Baseline20872|
|---|---|---:|---:|
|pick_cube|Clean|30/30|30/30|
|pick_cube|HardRandom|29/30|29/30|
|push_cube|Clean|30/30|30/30|
|push_cube|HardRandom|30/30|30/30|
|lift_peg_upright|Clean|26/30|30/30|
|lift_peg_upright|HardRandom|24/30|27/30|

新Baseline18000正在评估。本次即时snapshot覆盖同180条中的87条：Guide30000同87条78成功=89.6552%，Baseline18000 77成功=88.5057%，Guide多1条；此为未完成且受完成先后选择的共同子集，不外推全部180条或1600条。之后按完整相同样本重算，避免用不同分母比较。

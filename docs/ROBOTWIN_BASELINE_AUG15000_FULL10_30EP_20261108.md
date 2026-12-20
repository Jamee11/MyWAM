# Baseline + aug 15000：完整100条件×30条速测

2026-11-08T10:54:44.424688+00:00 用户要求补测Baseline15000。此前20261107同名计划被用户改为10000后取消（launch_status=cancelled_by_user），无完整SR；保留原取消目录，不复用其状态。

权重：outputs/1106-baseline+aug/checkpoint_step_15000.safetensors，24813767464 bytes，预期SHA256 878f0915da2cb48a3caddd43e335e2eeff5ba2d05ca7466156f14c4aacdc0e2d；15000 optimizer/30000 microsteps，沿用源baseline旧GAS训练，不改训练/权重/归一化。独立硬链接checkpoint目录并复核源和目标hash，保留源config/stats/tokenizer，无下载。

实验目录：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_aug15000_full10_all50_30ep_20261108。复用已完成baseline10000/原15000准备版启动器及fixture/wire验收，Full10 denoise10/sync32/CFG1、Eager、DiT cache .99/max3、384×320三视图、EEF20、官方expert筛seed/RT/动作预算/成功判据，视频关闭。当前共享wrapper默认clutter_bounds_fixed_v1，显式记录版本；与旧30条成绩对比需注明dustbin/bigbin Randomized两条件的场景修复边界。

先尝试两张空闲L20 GPU6、GPU2各部署一份完整baseline（单卡放置，数学不变，固定输入重复/跨副本逐元素验收后才服务），每份16独立session，63100–63115/63120–63135共32端口。保留其他所有模型与诊断/评估，不退休在用服务；按4090实际显存动态增加仿真并发，沿用每路6GiB临时加载预留和无全局worker数8的旧限制，最多32本实验worker。标准50任务×Clean/Randomized×各30=3000条，先测历史困难任务。此阶段仅正在hash/部署，不声称已开始有效rollout或SR。

进程、加载与最终结果见launch_status.json、model_processes.json、remote_processes.json、state.json、comparison.json、final_independent_audit.json。全部完成后与Grounding15000（76.9667%）及Baseline10000/21480（71.8667/75.6667%）对照，不把训练步数或场景版本差异单独归因模型结构。


### 2026-11-08T11:02:00.916666+00:00：Baseline15000已实际启动远程评测

权重双SHA核对通过，L20两完整单卡模型GPU6 PID515164、GPU2 PID515165；各2固定输入×2次重复动作逐元素一致、跨副本一致，无Sidecar、denoise10、cache开启、compile关闭。两端32端口身份/4真实32×20 action wire检查在L20和4090均通过。未停止既有模型/诊断/仿真。

launch_status=evaluation_started，4090 scheduler1070406、report1070407；当前状态{'running': 15, 'queued': 85}，本实验GPU分布{7: 3, 6: 3, 1: 3, 5: 2, 0: 1, 3: 1, 2: 1, 4: 1}，动态按空闲显存继续分配。模型加载阶段约6分钟已结束，真正rollout成功率尚待实际完整记录，不能把fixture成功算任务成功。目标100条件×30共3000；新统一场景协议fixed_v1，旧两Randomized条件对比边界保留。最终结果在comparison.json/final_independent_audit.json。


2026-11-08T16:14:20.503241+00:00：当前71完整条件1643/2130=77.1362%，Clean89.8291%/Randomized61.6667%，23running/6queued；同条件旧Grounding15000参考78.5915%，最终还需余下29条件，场景版本/语言非逐条配对边界保留。


### 2026-11-08T18:32:08.964963+00:00：Baseline15000最终速测完成，Guide15000补测已自动接续

Baseline15000于18:17 UTC完成100条件3000条并独立原始验收passed：Clean1335/1500=89%，Randomized935/1500=62.3333%，综合2270/3000=75.6667%。原Grounding15000速测2309/3000=76.9667%，差39条/+1.30pp；两Randomized场景版本差异和历史指令/seed非严格配对边界保留，不能单独归因Guide结构。

等待队列已于18:23:59 UTC按授权自动接续Grounding15000：两服务/canonical/Guided三tap/32会话与wire验收后，4090 scheduler1596133、report1596134运行；18:31为28running/72queued，活动已有真实rollout，尚无完成70条的整条件。新总7060，保留2940，目标10000；两个受影响Randomized独立100。

Grounding21480修复bigbin已通过attempt5有效尾部恢复：保留98条，新增2条，最终68/100、exit0、无renderer错误、来源证明通过，18:07完成。dustbin仍运行46/76=60.5263%，剩24条。结合其他98条件7409/9800，当前正式完成99条件7477/9900=75.5253%，不是全套最终100条件。新的watcher1590134协调原controller退出后将自动写最终合并报告。

# 两份三任务10k Sidecar完整600条对比

2026-11-16T16:40:12.564861+00:00用户明确要求两个checkpoint_step_10000均在最新修改的ManiSkill eval集测试，完整100每条件，不是只取前30/50。

Foundation源：/remote-home/jinminghao/OpenWAM/outputs/1115-foundation+2epoch+maniskill3tasks/checkpoint_step_10000.safetensors；Midtrain源：/remote-home/jinminghao/OpenWAM/outputs/1116-from-midtrain-maniskill3tasks/checkpoint_step_10000.safetensors。用户Foundation路径中的空格按实际现存1115-foundation+2epoch+maniskill3tasks目录解释，两份文件存在且header/EOF完整，各140 Sidecar张量。两个config均完整Sidecar＋Guide.5/mix.5。10,000编号为microsteps，对应5000次更新、约1.40后训epoch；前置初始化/训练预算不同，不称纯结构单因素。

冻结suite=/remote-home/jinminghao/OpenWAM/datasets/maniskill_diagnostic_selected70_full1600_20261114，SHA e9ef34e45513d9b3678d2b4a4bb9270f61fdbb8b264af49333fdbc00115eef7b；与已测两份14272相同三任务pick_cube/pull_cube/push_cube，每任务Clean/HardRandom各100，共600/模型，两模型共1200。用原frozen plan case/seed/domain/scene/语言/成功/控制/预算，不按本次结果筛；含先前结果选择替换的70条的套件，其三任务子集含24条替换，明确为诊断集。原每任务Hard100为25D/75M；本轮完整100，不采用改变D/M比例的前30/50片段。

复用之前已验三任务launcher和split配置：32exec/10denoise、FFN compile＋cache.99/3、Full Sidecar/Guide保持，无视频；相同plan预期SHA be7080fee32483f47672d0d7edefb2aa9bca0a5794f2372bfa5f0d5a27ea80e9。stats各用自己源配套原20D→有效10D投影，不混Pi05/其他模型统计。

## 动态执行

后台dispatcher2818861；当前单卡无完整模型容量，使用已验主体/T5双卡placement，body至少15GiB、T5至少12GiB，CPU加载结束真正搬GPU前再次核对两卡实际容量。候选0/1/2/3/4/6/7，GPU5留给全Write-Off原完整模型；不停止其他未知作业。每份最多16路L20 sim按空间动态增加，端口Foundation27700–27715、Midtrain27800–27815。若足够两套独立GPU对则并行，否则完成一份释放后接另一份，避免CPU加载期重复承诺同一对GPU。

首次Foundation用GPU4/5在16:08部署时OOM，0正式rollout，完整run/log保存在foundation10000/run.failed_oom_attempt1，原dispatcher状态保存dispatch_failed_attempt1.json。实际显存被新增作业消耗，启动时NVML余量不代表几分钟加载后的余量；据此增加的最终placement检查有实际故障证据，非无限制防御。当前重排两份，Foundation权重和suite不改，不用失败当0成功率。Midtrain 10k之前尚未实际起推。

此前CHECK_ONLY与config检查通过。status.json是两作业排队/加载/完成状态，各目录run/status.json才是真实推理/rollout阶段；完整600后才写summary。dispatcher在两个完整结果都满足same plan SHA后自动生成comparison.md/json，并与旧Foundation14272和Midtrain14272列四列逐任务/条件对照，追加本说明。不将仅加载称评估完成。


### 2026-11-16T16:41:47.856850+00:00：优先CPU预加载、等待实际释放，不阻断现有评估
两10k新版dispatcher2820763，首Foundation10000开始GPU6主体/GPU4文本的CPU预加载，真正CUDA放置仍检查15GiB/12GiB，当前不足时只等待不抢张量空间；Midtrain10000按同600协议接续，可用独立GPU对才并行。第一份失败0rollout的完整目录仍保留。GPU5留给RoboTwin全WriteOff原完整模型，sim新10k也避开5，未修改旧Baseline模型/数据。

全WriteOff原GPU6长期达不到28GiB：实查该卡静态其他作业和新增占用，不把NVML PID未经映射擅判可关闭。因此已停止仅自有等待旧supervisor/model，始终明确SIGCONT恢复Baseline2733749（仍真实推进）；新supervisor2818340在GPU5上CPU预加载原完整单卡模型，等Baseline结束释放容量即原canonical检查后启动4090。未放宽Full逐元素一致门槛/未产生新rollout。旧原等待/CPUstaged失败日志均归档，等待不冒充在评估；当前不再暂停Baseline派发。


## 完整结果

# 同600条三任务：10k与最终14,272对比

替换70后的诊断集；每任务Clean/Hard100，Full Sidecar+Guide/FFNcache/32exec10denoise。初始化前训练预算不同。

|Task|条件|Foundation10000|Midtrain10000|Foundation14272|Midtrain14272|
|---|---|---:|---:|---:|---:|
|pick_cube|Clean|100.00|99.00|98.00|98.00|
|pick_cube|HardRandom|99.00|97.00|94.00|97.00|
|pull_cube|Clean|94.00|93.00|99.00|95.00|
|pull_cube|HardRandom|91.00|92.00|95.00|96.00|
|push_cube|Clean|100.00|100.00|100.00|100.00|
|push_cube|HardRandom|100.00|100.00|100.00|99.00|
|平均|Clean|98.00|97.33|99.00|97.67|
|平均|HardRandom|96.67|96.33|96.33|97.33|
|平均|all|97.33|96.83|97.67|97.50|


## 2026-11-16T18:20:42.860793+00:00 Baseline与四份三任务权重同case对比

# 新诊断集相同600 case五份模型比较

Baseline为Clean4000训练；其余为三任务含Clean/Random训练，初始化预算不同。均32exec/10denoise、无视频；只同case比较，不称纯结构因果。

|Task|条件|CleanBaseline5210|Foundation10000|Midtrain10000|Foundation14272|Midtrain14272|
|---|---|---:|---:|---:|---:|---:|
|pick_cube|Clean|100.00|100.00|99.00|98.00|98.00|
|pick_cube|HardRandom|67.00|99.00|97.00|94.00|97.00|
|pick_cube|all|83.50|99.50|98.00|96.00|97.50|
|pull_cube|Clean|96.00|94.00|93.00|99.00|95.00|
|pull_cube|HardRandom|62.00|91.00|92.00|95.00|96.00|
|pull_cube|all|79.00|92.50|92.50|97.00|95.50|
|push_cube|Clean|100.00|100.00|100.00|100.00|100.00|
|push_cube|HardRandom|80.00|100.00|100.00|100.00|99.00|
|push_cube|all|90.00|100.00|100.00|100.00|99.50|
|all|Clean|98.67|98.00|97.33|99.00|97.67|
|all|HardRandom|69.67|96.67|96.33|96.33|97.33|
|all|all|84.17|97.33|96.83|97.67|97.50|

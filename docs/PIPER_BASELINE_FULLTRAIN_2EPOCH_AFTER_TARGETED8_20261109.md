# Piper完整训练集 OpenWAM baseline 2epoch 自动接续

创建：2026-11-09T12:53:28.347573+00:00。用户要求在本机GPU4–7，当前Piper Sidecar八任务10epoch续训正常结束后，立即接OpenWAM-alpha原版baseline：全midtrain归档Piper train、2epoch、bs64×4×acc1/global256，ColorJitter开、PatchWAM关。不得停当前续训抢卡。

## 训练配置与历史依据

- 初始化官方Foundation154000：assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors。Foundation safetensors结构/长度检查通过，不含Sidecar张量。新optimizer/scheduler/step0，不使用我们Sidecar midtrain或Piper微调权重。
- 原版dual_system/joint_self_attn，Action+Video loss权重1，无Sidecar/Guide/EA辅助头，auxiliary=false不解码/返回EA targets。LR1e-4/5% warmup/cosine，action/video等LR独立组、fused AdamW、initialize_model_on_cpu沿用历史baseline成功配置。
- 数据datasets/multisim_sidecar_archive_v2_20261025/manifest.ready.json，filter group=robotwin_piper/split=train/selected_for_midtrain。共9566条/35任务（robotwin_base7964、robotwin_clutter1602），1404781窗口补齐1404928；每epoch5488次更新，2epoch10976次更新。不是当前八任务子集。
- 原Piper reader复用ManiSkill对齐reader的双臂80D槽0–9/34–43，绝对EEF/原norm/三视图顺序不改，普通ColorJitter brightness/contrast/saturation0.2、hue0，PatchWAM显式关闭。
- 按最近保存偏好：固定每5000次更新保存weights/full state（acc1时文件编号与update相同），周期keep1，结束保留最近完整state。原trainer在最终10976另写final权重，所以最终可能保留10000周期权重和10976最终权重两个文件，但完整state只留10000一份；并未声称10976 safetensors等价完整state。
- 历史ManiSkill baseline相同bs64×4/acc1已完成20872更新，最后一行allocated77845800960/reserved82311118848 bytes，seconds_micro约13.50秒。说明独占A10080GB时该batch已有实际成功依据，不保证新的Piper首步/峰值已测。

## 提前准备与交接

冻结配置：/remote-home/jinminghao/OpenWAM/outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/config/config.yaml。源码快照：/remote-home/jinminghao/OpenWAM/outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/source_snapshot（scripts/configs/openwam及入口必需文件；无复制权重/数据/环境）。源代码哈希与两条真实base/clutter样本合同存preflight.json：9帧384×320、action[32,80]/proprio[1,80]、双臂20有效槽、无EA target、ColorJitter实际启用、无PatchWAM均通过。冻结快照的真实shell入口CHECK_ONLY预检另存launcher_config_check.yaml。

当前前序精确锁定torchrun PID2424942/start_ticks3425404313，run=outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06；最终21200micro/10600update。当前约4659update，近期约7秒/micro，粗估还23小时，波动时不固定承诺22小时。

复用supervise_piper_after_maniskill.py的已有阈值/CPU预加载/前序验收机制，新增可选gpus/min_free_mib，默认旧0–3/70000不变。当前10440update触发，即结束前160update，正常约35分钟；此时才启动4rank在CPU构造并加载Foundation，不提前把整个baseline放到GPU。主机MemAvailable约730GiB，CPU预载约4份模型，临近结束再占用。

复用formal handover：GPU选择与EA_HANDOVER_GPUS必须一致，只允许四张不同卡，本次4/5/6/7；历史默认0/1/2/3仍保持。内存门槛本次78000MiB/卡，旧默认70000不变。CPU准备好后90秒窗口通常在前序仍训练时已过去。前序PID及startticks匹配直到退出；核验四rank21200终点、final Saved标记与最终safetensors完整长度后写predecessor_complete；再等后四卡均达门槛才进入DeepSpeed prepare，5秒轮询，不杀任何其他进程。

不能承诺零秒空窗或阻止其他用户占卡；目标是提前完成共享盘模型加载，将释放后的空窗主要压到GPU初始化/数据首批。前序异常退出/未完成保存则阻止自动启动；不会拿失败当正常结束重开。当前监督等待不是GPU训练。

## 状态与复现

指针outputs/piper_baseline/current_full_train_2epochs.json；spec/status/supervisor.log/train.log都在本输出目录，真实metrics在runs/<timestamp>/metrics_rank*.jsonl。handover/cpu_ready.json和cpu_contract.json证明CPU加载准备；gpu_release.json只证明放行，仍需四rank首次optimizer更新确认实际训练。

启动监督：
```bash
/dev/shm/openwam-sidecar-runtime-20261016.3vRKd9/venv/bin/python /remote-home/jinminghao/OpenWAM/outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/source_snapshot/scripts/supervise_piper_after_maniskill.py --spec /remote-home/jinminghao/OpenWAM/outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/spec.json
```

不重复执行已启动的监督；先核对现存PID/startticks及launch.json。主项目新增Piper baseline config/entry/shell，只将已有调度和handover做可选GPU/容量扩展，既有默认/当前运行进程不变。18项相关CPU回归通过（旧默认、后四卡、容量与前序完成门槛、延迟预加载、baseline配置）。

## 分析边界与后续

本baseline Foundation直训完整Piper两epoch＋ColorJitter，与现Sidecar使用midtrain初始化/PatchWAM/后续八任务长训有初始化、增强、任务覆盖及预算混杂，不能单独归因Sidecar结构；评估需同任务/域/seed协议。真正Piper baseline GPU峰值、持续吞吐、最终权重与状态恢复尚未验；首GPU更新后记录。源Piper next-achieved EEF控制语义、真机共享坐标合同等既有未决保持，不在本轮更改。

### 监督实际启动确认

PID2519872已启动，status=waiting_to_preload，触发阈值10440更新；当前没有launch.json/train.log，尚未加载整个模型或启动GPU训练。原torchrun2424942仍运行。

### 2026-11-09T13:08:33.563664+00:00：依据完成日志估算baseline耗时

旧Piper PatchWAM2epoch的rank0完整21952行，micro1–21952/optimizer10976；seconds_micro总计41.30462668小时，均值6.77371793秒，终端实际21952/21952耗时41:18:16；最终权重2026-11-04 03:47:16.254保存。旧sum使用21952个bs32微步，不能把新acc1步数减半直接解释成耗时减半。

已完成ManiSkill原版baseline（同bs64×4/acc1/global256）20872个micro/update平均12.85784582秒，末1000平均12.94062995秒。按新Piper10976次更新计算约39.2021小时；相比旧Piper约41.3小时，两者均约1.6–1.8天。考虑新Piper首批/保存/共享资源，建议预算40–44小时（1.7–1.8天），不包含前序等待。若前序约剩23小时，则从当前到baseline结束约63–67小时/2.6–2.8天，仅为速度稳定且没有额外争卡情况下的估算。GPU实际新baseline速度仍待首更新后校准。

## 2026-11-10：首次交接OOM及重试修复（2026-11-10T12:03:50.467796+00:00）

前序Sidecar正常完成21200微步/10600更新，最终文件头/长度及四rank完成验收通过，10:56:49Z结束。baseline此前10:21:40Z已CPU准备，10:56:54Z GPU门槛放行（物理4–7均80049MiB空闲），说明交接触发和提前CPU加载实际发生。10:57:10Z在DeepSpeed model.to(device)阶段OOM，无任何metrics_rank*或参数更新记录。OOM报进程自身18.32GiB、设备余量23.19MiB，另有约61GiB非本进程占用；之后GPU4–7各62361MiB占用且高利用，但容器NVML仅列705982服务，无法识别其他占用PID。实际CUDA_VISIBLE_DEVICES=4,5,6,7的设备UUID探测与物理4–7对应，未发现设备编号映射错位。外部资源竞争是当前证据支持的解释，但不能确认具体作业/进程，不终止未知任务。

此前监督对child退出只报failed并退出，未重新等待，这是接续实现的缺口。保留原train.log、handover、failed run及status.first_failure.json，失败原formal源码从记录SHA精确恢复到first_failure_source，源码哈希新旧留证。独立retry_supervisor.py复用completion_errors/same_process/retryable_oom，只在前序确实完成且本baseline从未记录optimizer更新的OOM后重试；任何非OOM错误或已有更新立即停止自动从头重启。各次attempt/spec/config/handover/runs/log独立保存，不修改bs64/acc1/256、Foundation、数据、ColorJitter、损失或保存配置。追加的每rankdevice/localrank/UUID/free记录仅用于下次放行后的定位。

新控制器2602116，helper2602119，训练launcher2602130；retry_attempts/001已开始CPU加载，待物理4–7显存达到原78000MiB门槛后进入GPU。根status.json跟随当前attempt并通过active_attempt.json提供实际metrics路径；原失败材料不覆盖。小型assert检查通过独立输出/提前预载以及有optimizer更新后禁止重启。CPU回归覆盖原handover与OOM判断，真实新GPU首步仍待。

当前已错失一次启动窗口，不能再称首次交接成功；自动重试解决退出后无人等待，但不能替所有共享GPU用户做资源独占预留，未来放行瞬间仍可能有并发抢占。下一步观察CPU ready、placement_rank*和首个真实update，不将CPU预载/门槛放行当成已训练。

2026-11-10：用户明确要求尽快保留GPU6/7。确认每卡约80GB空闲后，预留PID2636923每卡68GiB，实际总占用约71233MiB，持续计算利用率0%。不停止其他作业。仅为显存预留，非训练。独立release_for_baseline watcher在GPU4/5各>=78000MiB且当前baseline attempt CPU ready时核对PID/startticks并TERM本预留，避免阻塞原四卡训练门槛；共享资源不保证独占。脚本/ready/pid/log在原baseline输出gpu_reservation目录。

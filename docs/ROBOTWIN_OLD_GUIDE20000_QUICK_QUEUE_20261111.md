# 旧 Grounding Guide 20000 速测接续安排

2026-11-11，用户要求当前 RoboTwin 测试释放显存后，测试旧 Guide20k。

- 权重：`outputs/1106-grounding-guide-sidecar/checkpoint_step_20000.safetensors`，不是1110 Gradient Recovery20k。
- 前序：`grounding_gradient_recovery21480_supp70_20261111`，100个条件全部完成后，等待前序模型监督交接，释放其自有GPU0模型，再使用GPU0完整单卡部署；不终止正在进行的评测，不占用GPU7或其他作业。
- 50任务×Clean/Randomized×30条，共3000条。复用前序native30任务清单与成熟server/client/动态调度器；seed0入口/官方专家筛选、RT、成功判据和动作预算不变。
- Full Sidecar，Guide强度0.5/mix0.5/taps7,15,23；Eager＋DiT cache .99/max3，10步去噪，sync32，CFG1；384×320三视图、EEF20→80，不存视频。
- 统一`clutter_bounds_fixed_v1`场景修复；历史旧环境两Randomized条件比较需保留场景差异说明。中断续跑只保留渲染错误之前的有效前缀。
- 模型GPU0，24独立会话63800–63823；4090按实际空闲>=6144MiB、跨队列最多3仿真/GPU动态派发，沿用已有显存预留与实际进程检查。
- 新建独立目录，checkpoint使用本地硬链接及配套文件，无下载，无修改共享模型/训练/评估核心代码。复制成熟流程，仅替换实验身份、权重和端口；模型先验证同输入重复一致和Guide实际生效、跨机通信后启动仿真。

目录：`outputs/robotwin_eval/grounding_guided20000_full10_all50_30ep_queued_20261111`。
等待状态：`maintenance/queue_status.json`；启动状态：`launch_status.json`；进度：`state.json`；成功率：`comparison.json`。

当前为已挂接续等待，不表示新模型已经部署或已有成功率。脚本AST、100条件唯一清单、权重字节数和Guide配置检查通过；后台核对SHA256，真实模型和仿真检查在自动接续时执行。队列失败写error并保留日志；若GPU0释放后被其他作业占用，继续等待单卡部署所需33GiB。


## 4090等待期显存预留

2026-11-11T15:40:27.502001+00:00：用户授权等待进程预留空闲显存。复用已有空闲torch buffer方式、新增本实验独立hold脚本，无仿真动作/模型请求/视频或持续计算。实际GPU1预留8GiB、GPU2预留4GiB、GPU3预留3GiB、GPU7预留11GiB，合26GiB；分配前根据实际空闲保留4GiB余量，不抢占/停止已有作业。此处GPU7是4090，不是用户保留的L20 GPU7。

新20k模型pool就绪时每个进程自动释放（1秒检查），供随后4090调度启动仿真；队列报错、手动创建reservation/release或4小时到期也释放。状态和PID均留在reservation/gpu*.json及processes.json。这是显存预留而非评测，不计rollout，不声称资源独占；释放到新仿真分配之间存在短竞争窗口。


## 2026-11-12接续失败与恢复

2026-11-12T02:00:11.572527+00:00核查：前序于11月11日20:01UTC全部100条件完成。原等待器22:27UTC启动新监督，但监督里N仍是旧实验相对路径；创建旧monitored目录时FileExistsError立即退出，未加载旧20k模型、未启动rollout。此前仅AST检查没发现这个目录引用错误，原日志与脚本备份保留。现只将N改为D.parent、允许通过EVAL_MODEL_GPU指定完整单卡；未改模型/训练/评估逻辑。新增恢复容量等待器，在L20 GPU0–6有>=33792MiB空闲后启动新监督，GPU7排除。当前最大空闲GPU3=24844MiB，不停止其他作业，暂未能部署；应查看maintenance/recovery_status.json，而非原队列supervisor_started。4090占位进程已到4小时期限释放，未继续占用。


2026-11-12T02:01:01.761776+00:00：GPU3实查空闲29755MiB（29.06GiB），旧33GiB为预留门槛非实测硬下限。按用户此前允许低风险直接试部署的偏好，恢复等待器降到28GiB并重启，优先实际符合容量的GPU0–6完整单卡；GPU7不动。该调整仅部署门槛，不改模型精度/cache/Guide/动作/评估协议。真实加载峰值尚待，若OOM保留日志，不能称已成功。

# Gradient Recovery20000 RoboTwin Full10速测


### 2026-11-10T15:08:27.690291+00:00：Gradient Recovery20000 同协议速测启动

用户指定同目录20000权重，SHA256 683569eb7808430405076c6c53333648e6fcf0b9ea6c55887da846f3cf7d33be，24862363126 bytes与complete marker一致。新目录outputs/robotwin_eval/grounding_gradient_recovery20000_full10_all50_30ep_20261110，沿用15000的50任务×双域×30=3000、Full10/Eager/cache.99max3/sync32/CFG1、Guide.5/mix.5、fixed_v1、官方expert/RT/成功/预算及无视频。仅换权重、独立状态/端口63600–63623；不复用15000动作reference或任务结果。已完成且独立audit通过的Baseline10000 GPU3服务释放，GPU3完整单卡加载新模型；15k最后在途rollout保留、GPU7不动。常驻Popen监督、fixture重复/Guide三tap/本机与远端wire通过后自动启动4090动态并行队列；未通过前不称已开始正式rollout。沿用有效episode前缀恢复及max3sim/卡实际占用调度，已知场景版本/分段seed语言与旧GAS混杂仍保持此前解释边界。

部署资源更正：释放Baseline后GPU3仅25GiB空余，尚未加载20k至GPU；停止本次GPU3加载尝试，保留目录。15k此时全部完成2275/3000=75.8333%，Clean88.4667%、Random63.2%；释放它的GPU0完整模型后，20k改为GPU0完整单卡。无正式20k rollout被中断。

启动器首次克隆时N目录常量仍为旧15k目录，造成旧部署状态元数据被短暂更新；在启动sim前纠正为独立20k路径。该短命进程未加载GPU/未启动任务，旧plan/state/jobs/comparison未改，旧部署元数据依据model_retained_after_complete恢复，误写状态另存备份。旧15k服务SIGTERM未退出，确认全部完成及PID/start_ticks后SIGKILL释放自身模型，其他服务未动。

2026-11-10T15:16:26.232677+00:00：GPU0完整单卡20k已加载，固定输入重复逐元素一致及Guide三tap检查passed，本机/4090两端24会话身份和实际32×20动作wire通过。launch_status=evaluation_running_monitored；4090队列已启动，当前22路running、78条件queued。常驻监督记录退出码，已有15k最终2275/3000=75.8333%作为后续同条件对照；20k尚无完整条件成功率。


## 2026-11-11T02:36:26.327386+00:00：20k速测已完成
2026-11-10 22:04UTC全100条件/3000条完成，2278/3000=75.9333%；Clean1326/1500=88.4%，Random952/1500=63.4667%。相对同系列15k的75.8333%为+0.10pp（Clean -0.0667pp/Random +0.2667pp），基本持平，不声称显著增益。原始state/comparison/jobs均保留。21480已于22:05自动接续，GPU0模型/Guide验证/24端口两端wire后正式运行；当前2739/3000有效，81完整条件阶段均值77.9835%，不是最终。ManiSkill baseline当前1106/1600阶段72.6944%，24路进程/模型均正常，未最终覆盖，不能直接与旧完整73.125%比较。下一步完成两组收尾，按同条件/同case汇总完整结果。

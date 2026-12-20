# PatchWAM42960 Full Sidecar：20步去噪30条速测

2026-11-05用户明确优先测试Full+20步去噪；All-Token-Reset本轮暂不启动，不与去噪步数混改。

checkpoint：outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z/F_patchwam_ramp100/runs/2026-10-27_14-57-15/checkpoint_step_42960.safetensors。
独立目录outputs/robotwin_eval/patchwam42960_full_denoise20_all50_30ep_20261105。50任务×Clean/Randomized×30=3000。

## 去噪步数由谁规定

OpenWAM官方configs/deploy.yaml设置inference.denoise_steps:10，其benchmarks/robotwin/README.md明确默认评测采用10步、sync、cache .99/max3。来源：https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/deploy.yaml 与 https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/robotwin/README.md 。本地openwam/deploy/engine.py读取conditions.get('denoise_steps',inf_cfg.denoise_steps)，传给make_schedule num_steps，联合视频/动作去噪循环均受影响，不是只单独将动作分支加倍。

RoboTwin负责仿真、专家筛seed、动作预算、成功判据，不为任意外部policy统一规定其内部去噪步数。20步不改变这些官方任务规则，但与OpenWAM默认10步报告属于不同推理设置，须单独注明；不能把20步结果当默认10步复现。20步指每次生成chunk的内部去噪迭代次数，不是机器人执行20个动作；仍执行32步动作chunk。

## 本次唯一实验参数变化

完整Sidecar、不安装消融hook、不置零token/Write。仅denoise_steps10→20；保留Eager、DiT cache .99/max3、sync32、CFG1、384×320、原生expert筛seed/RT/成功/预算、原chunk通信/camera gate、不录像。cache是近似，20个计划时间步不保证每步都完整重算DiT；这一设置同时保持与历史配置的cache一致。增加步数未必提高SR，也不能预先断言耗时恰好翻倍。

复用同权重原Full服务/分卡脚本，主体GPU2/T5 GPU3，44000–44031共32独立session。未停止Write-Off最后一个条件或其他工作。4090动态按6144MiB空余调度，32调度线程/会话为容量，按实际显存尽量并行。

实际启动验收：临时10步复现原同权重两fixture canonical动作，随后恢复20步并验证Full20两个输入各重复两次一致、有限、实际engine.cfg为20，保存10vs20动作差与warm耗时。仅在此检查通过后开放仿真。该临时10步仅启动检查，不混入正式20步评测。

状态launch_status.json、state.json；20步检查replica0/denoise20_validation.json；Full20动作参考denoise20_fixture_actions.json。comparison.json按已完成相同任务范围对比Full10/Refine-Off/Sidecar-Off，不将阶段子集直接对全套排名。旧语言RNG未冻结、专家接受seed可能不完全相同，保持相同协议而非严格逐episode因果配对。

当前模型加载中，尚未声称正式评测有结果。下一步确认真实20步部署与4090仿真，完成后分别比较Clean/Randomized及速度/成功率，再考虑All-Token-Reset。


2026-11-05T16:31:40.785010+00:00：部署验收通过并已真实启动4090调度，模型PID239133主体GPU2/T5 GPU3；Full10两fixture与原canonical逐元素一致，恢复20后两fixture重复一致、实际denoise_steps20/Full，warm生成约0.674–0.697s；10vs20动作maxabs0.017578125/0.0078125，仅固定输入数值诊断，不说明SR改善。remote controller805668，当前20路仿真进程已启动，32为会话容量。新私有调度复用已有Piper三次缺left/right_planner则重启attempt的逻辑，防止最后Write-Off那种setup刷日志；非正式模型失败、不改官方筛seed。完整30条条件/SR仍待。


2026-11-05T17:42:50.887448+00:00：纠正先前启动结论：Full20初始服务在44010端口bind Errno98后整个池退出，先前只验证44000且pool清单先于全部bind成功写出，误将32会话/20进程记作评测启动成功。到17:41 UTC实际0有效rollout、客户端反复300s健康连接失败，不能报SR或吞吐。已停该实验两controller及所有32个无效sim（实际31个仍存活），保存port44010_recovery快照；不改其他评估。两端62000–62031实际bind检查通过，新replica1主体GPU2/T5 GPU3加载中；将逐一核对32个本地/远端端口的readiness身份与chunk协议后再派发，且必须看到真实模型rollout才确认恢复。旧数据/attempt11等日志保留，不计模型失败、不删除。原权重/Full20/cache/官方评测规则未改。


2026-11-05T17:49:16.059012+00:00：端口恢复已实际核验：replica1新服务PID246545，32个本机及4090端口62000–62031逐一readiness token与chunk32协议检查通过（activate_recovered.log）；controller881251，当前28个仿真进程、21个健康客户端、14路已执行模型action step，服务日志可见20/20 joint denoising。到本次采样尚无完整episode计数，不报SR。解决本次端口绑定/无服务空转问题的启动范围，不代表3000条已完成或全程峰值已验收。原始失败attempt、端口失败日志及停止快照全部保留，模型/评测数学不变。


2026-11-05T17:50:35.415834+00:00：恢复后首批真实rollout已出现：28个运行进程、21路已开始action，累计6个完整episode均成功（尚无完整30条条件，不报告正式SR）。同服务两固定输入预热后Full10重复约0.388/0.384秒，Full20重复约0.663/0.660秒，单次生成约1.7倍；这是固定输入模型时间，不是整episode倍数。一路早期性能样例66动作、3次RPC累计23.277秒（约7.76秒/次，含排队/通信/预处理），纯生成约0.66秒，不能将RPC总耗时当纯网络或模型时间。多并发共享服务排队存在，整体稳定episodes/hour仍须更多完成样本，不从启动阶段6条外推。


## 最终结果（2026-11-06）

01:24:24 UTC（北京时间09:24）完成全部100条件3000条。02:00 UTC重新读取每个完成attempt的原生日志、实际exitcode/native结果，完整30条/30唯一seed/成功数与state一致且无指定renderer错误，全100条件独立复核通过，证据final_independent_audit.json。

|同权重Full|Clean|Randomized|综合|
|---|---:|---:|---:|
|10步|1318/1500=87.8667%|968/1500=64.5333%|2286/3000=76.20%|
|20步|1322/1500=88.1333%|961/1500=64.0667%|2283/3000=76.10%|
|20−10|+0.2667pp|−0.4667pp|−0.10pp|

20步净少3条成功，当前不支持增加去噪带来成功率提升。差异很小且历史语言RNG非逐条固定，不解释为确定性变差；固定输入生成时间约1.7倍，当前精度/速度取舍优先保留10步。此为当前权重/当前cache设置结论，不能外推其他ckpt或无cache。All-Token-Reset仍未启动，后续如需应单独实验。

从修复端口后17:45:46 UTC重新启动到01:24:24 UTC约7小时39分钟，3000条约392条/小时（含启动/专家筛选/重试及收尾）；初次失败空转另行保留，不计入该恢复后速度，也不声称整个任务从最初启动仅7小时39分。

# π0.5 Piper checkpoint5000 配对速测（2026-11-13）

## 目的与范围

使用 `/remote-home/jinminghao/OpenWAM/outputs/1113-pi05-piper/5000` 的原生 Orbax EMA 参数，与现有 Piper Baseline10000 的33任务、Clean/Randomized各30条做配对评估，共66条件/1980条。不改 Aloha、OpenWAM、现有 Piper 入口或训练代码。

独立输出：`outputs/robotwin_eval/pi05_piper5000_33tasks30_20261113/`。配置及任务列表在 `experiment.json`；逐条 seed 和 instruction 在 `paired_cases.json`。该清单合并了 Baseline10000 每条件所有有效续跑日志，保证没有因只读取最后一次 attempt 丢掉此前 episode。

## 模型及协议

- 原生 OpenPI π0.5、3.353B参数，官方基座微调；5000是 optimizer update 目录标签，不是最终2epoch权重。
- 原始三路240×320 RGB分别进入训练时OpenPI transform，使用原生图像resize、tokenizer和quantile normalization。不套用OpenWAM拼接画布；去掉客户端OpenWAM提示词模板，只传原始任务指令。
- 双臂实际EEF20：每臂xyz+column-Rot6D+gripper，左臂后右臂。绝对EEF动作，按已有Piper接口转成RoboTwin控制输入，不能作为delta或OpenWAM80维槽位消费。
- 原生BF16模型恢复和JAX JIT；10步去噪，生成/执行32步。无OpenWAM DiT cache。每个WebSocket连接独立噪声RNG，episode reset恢复OpenPI默认key0；共享模型推理加锁，避免不同模拟器互相改写RNG。
- 保留现有官方RoboTwin代码、资产、Piper几何、fixed_v1场景修复、RT渲染、专家验证、动作预算和成功判据；不保存视频。复用已验证的32步chunk通信与chunk内跳过无用RGB渲染。
- seed和instruction逐条复用Baseline10000已完成的清单，每个seed仍重新执行官方专家检查；若参考seed被专家拒绝，当前attempt退出重试，不悄悄替换seed。保留原生生成指令时的随机数消耗，再将文本替换成配对原文。
- 这是一份对齐评估协议的跨模型比较；训练初始化、训练量、增强和模型结构不同，不能将成功率差异全归因于模型架构。

## 启动与部署

所有适配文件放在上述独立输出的 `maintenance/` 下：

- `serve_pi05.py`：原生export loader + 24个独立会话WebSocket端口64300–64323，单模型共享推理。
- `prepare.py`：生成配对case清单和独立native Piper入口、复用动态调度器。
- `start_when_ready.py`：等待GPU真实推理通过，建立L20→4090的反向SSH转发，验证24端口及完整32动作响应，再启动4090动态评估。
- `run_piper_native.py`：只在本次运行内选择固定参考seed/指令，保留原生expert与episode续跑；不改官方checkout。

模型计划在L20 GPU0，仿真4090各卡按实际余量动态派发，最多24个slot、每卡最多3个、约6GiB起步。保留其他实验和L20 GPU7。并行slot上限不是实际启动数量，以`eval/state.json`为准。

本机共享OpenPI `.venv/bin/python` 指向另一台机器的 `/root/.local/share/uv/...`，本机不存在该解释器。此次使用已安装的Python3.11解释器，显式指向共享OpenPI原依赖及源目录，不修改共享venv或下载另一套模型。实际依赖/GPU加载是否可用以server.log和gpu_warmup.json为准。

## 状态与验收

初始状态：SHA/CPU恢复检查已由传输步骤完成；本次已生成66条件×30条精确配对清单，模型GPU加载已启动。尚未将启动或CPU验收当成闭环结果。

必须查看实际产物：

- `server.log`、`model_process.json`：加载进度；`gpu_warmup.json`：真实GPU的有限32×20动作及首次编译时间。
- `model_ready.json`、`wire_validation.json`：服务与跨机协议通过。
- `launch.log`、`remote_process.json`、`eval/state.json`：真实派发进度与完成条件成功率。
- `eval/jobs/<mode>/<task>/attempt*/episode_journal.jsonl`：每条seed、指令、累计成功数、恢复证据。

后续：完成首条闭环后检查动作/seed/指令和原生日志，再按同任务相同条件报告Baseline10000 vs π0.5。正式完整1980条完成前不报全33任务最终平均。

## 真实启动记录

2026-11-13约15:00UTC：L20 GPU0原生π0.5服务PID1440510已就绪，24端口64300–64323全部通过4090侧检查。真实fixture输出有限32×20，首次推理含JIT编译22.07秒；预热后的32步请求实测0.2002秒。与加载前GPU0空闲16837MiB相比，就绪后约8308MiB，增量约8529MiB（含CUDA/JAX工作区，不是参数文件大小）。跨会话交错推理后reset重放maxabs=0，见`session_isolation_validation.json`。

反向隧道与自动启动器通过，4090调度器PID4074516，初始实际启动10路仿真，其余worker按实时余量等待。此时尚未产生首条闭环成绩；启动数/进度后续以`eval/state.json`为准。

约15:03UTC：首批10路已越过初始化与expert阶段，实际进入模型控制步进（例如`beat_block_hammer`约70/400、`blocks_ranking_rgb`约60/1200），并非只有空进程。独立`maintenance/report.py`每30秒对已经产生的episode journal检查seed+instruction逐条匹配，写入`live_report.json`；完整条件结果仍以native result及恢复来源验收为准。

首批闭环审计：27/27成功，已产生记录的seed和instruction全部逐项匹配参考；实际运行条件13路。样本很小，不能代表整体。`beat_block_hammer / Clean`第2个参考seed专家复核首次拒绝，已保留第1条成功记录并自动续跑重试，未替换为其他seed；服务端对应断连日志不是模型加载退出。

## 2026-11-13 16:51UTC 进度复核

逐条原生journal重新汇总并校验seed/instruction：完成782/1980（39.49%），成功529/782=67.65%；Clean289/394=73.35%，Randomized240/388=61.86%。已完整15/66条件，对应309/450=68.67%；同15条件Baseline10000为412/450=91.56%，差−22.89个百分点。当前14条件运行、6等待重试、10失败、21未派发。10失败全是固定参考seed被官方专家再次拒绝、每条件5次attempt耗尽，不是模型rollout失败，未计作策略0分，也未更换seed。首批27/27不能外推整体，当前结果已显示明显任务差异。后续需独立诊断参考seed专家重复拒绝原因（完整候选扫描历史、GPU/规划器状态与恢复边界），保持已完成有效结果；不能仅增加重试或取消专家验证来声称解决。

## 2026-11-13 20:07UTC 状态

队列finished_with_errors：43条件完整、23未完成，当前0仿真在推进，模型仍存活。累计1533/1980条，1033成功=67.38%；Clean545/742=73.45%、Random488/791=61.69%。仅完整43条件pi05为866/1290=67.13%，同条件Baseline10000为1164/1290=90.23%，差−23.10pp。23条件中22因参考seed专家复核拒绝耗尽5次attempt，另open_laptop Random最后attempt有OIDN OOM；未完成不能算0或称完整最终结果，也不能宣称仍自动补测。下一步需修复配对专家复核/候选扫描历史与渲染OOM，再只补尚缺条目，已完成数据保留。

# Clean训练Baseline5210：最新1600诊断套件接续评估

2026-11-16T07:49:33.462880+00:00 用户明确授权L20当前RoboTwin辅助评估接近结束、约3–4小时后有显存释放时接续，不必等全部仿真完成。指定checkpoint：/remote-home/jinminghao/OpenWAM/outputs/maniskill_baseline/foundation_clean_colorjitter_2epochs_20261115T004844Z/attempts/002/runs/2026-11-15_07-59-11/checkpoint_step_5210.safetensors。

## 配方与评估

实际config为dual_system/joint_self_attn，无Sidecar/Guide/PatchWAM；Foundation154000初始化，Clean4000/8任务、ColorJitter .2/.2/.2/hue0、完整2epoch5210更新，单独训练原stats20D配套，部署复用原单臂第一10维映射，不能借旧Sidecar或Pi05norm。检查完整safetensors EOF、无Sidecar参数、config/native action map、20D stats/tokenizer通过，preflight.json保留源size/mtime，后续启动还会重新确认；不加载不完整/正在写的权重。

使用明确固定的/remote-home/jinminghao/OpenWAM/datasets/maniskill_diagnostic_selected70_full1600_20261114，8任务×Clean/HardRandom各100，共1600；SHA e9ef34e45513d9b3678d2b4a4bb9270f61fdbb8b264af49333fdbc00115eef7b。这是替换70条后的outcome-selected诊断集，保留原case/seed/语言/场景/控制/成功判据，不能称官方无偏测试。对照Pi05/历史Sidecar使用同一冻结集合，不按本权重成功与否再筛。

推理32步执行/10去噪、cache.99/3、原版Baseline官方joint MoT compile；复用scripts/eval_maniskill_frozen_suite.py和已验serve_baseline_template.py，正式GPU前真实两fixture有限/重复/compiled loop实际启用检查。compiled/eager差异如实记录，不声称逐位等价。无视频。

## 动态接续

后台wait_and_launch.py PID2584634，每30秒读取L20辅助评估真实进度与NVML显存：
- 原计划约3小时后（2026-11-16T10:48:08.956639+00:00，北京时间18:48）放行；若辅助已完成至少80%或提前结束，可提前放行。
- 放行仍需GPU0–6中某卡空闲至少28GiB，选实际最空的一张单卡完整部署，不停任何当前作业；GPU7永不选择。28GiB只用于本新模型启动预算，原Baseline模板24GiB placement条件保留。
- 仿真可用GPU0–6（模型卡有额外空间也可共享），最多24路，以原runner实际空闲>=1536MiB及1024MiB启动预算动态补位；不是一次固定占满所有卡，也不等待全部RoboTwin收尾。
- 端口默认27400–27423，若占用在512范围内选择另一组空端口。
- 输入suite SHA和权重源size/mtime必须与已准备spec相符；不自动切换别的ckpt/数据。

既有标准入口CHECK_ONLY1600通过。当前仅排队，尚未加载模型或启动新sim，不把此写成已产出评估成绩。run/status.json表示真正模型加载/运行/完成，queue_status.json表示时间/容量等待，eval_process.json记录最终GPU/端口/命令，summary.json只在1600唯一结果完整时产生。若实际执行异常则保留run/日志并报failed，不将缺条当失败或从0静默覆盖。

输出：outputs/maniskill_eval/baseline_clean5210_selected1600_exec32_l20_20261116；文件spec.json、preflight.json、queue_process.json/queue.log齐全。原RoboTwin/ManiSkill模型/训练/共享入口不改，仅增加本次私有接续watcher。后续确认GPU真实compile加载及初条rollout，再根据实时吞吐估计完整结束时间。


### 2026-11-16T07:52:48.693764+00:00：用户授权使用GPU7剩余容量
此前GPU7不纳入调度的限制由本次明确指示解除，仅使用剩余容量，不关闭现有作业。Baseline5210接续spec model/sim候选均改0–7；只重启未加载的等待watcher2584634→2587472，原计划10:48UTC/辅助80%触发不变，不重置等待时钟。GPU7当前NVML已用35414MiB/空闲10176MiB，不能再放完整Baseline模型，但后续ManiSkill小仿真可用。确认本容器有真机ManiSkill Sidecar20872 Flask服务PID1036667、port5901、CUDA_VISIBLE_DEVICES=7,0（主体物理GPU7、T5物理GPU0），非当前RoboTwin评估；compile worker是其辅助进程。其他GPU7驱动PID不在本容器/proc，不擅自断言归属、不终止。

## 2026-11-16T13:32:27.879017+00:00 已实际接续

12:46:20 UTC启动，GPU5完整模型PID2733901，launcher2733749；官方compiled_joint_loop_active=True，cache/32exec/10denoise/真实fixture验收passed=True。GPU0–7按空间24路仿真已实际推进；13:31UTC约254/1600、215成功，仅中间值。不是仍排队，也不称完成。原需28GiB容量在当前RoboTwin释放服务后首次满足，因此实际接续在全部RoboTwin结束约35秒后，不是时间门槛主动拖延。

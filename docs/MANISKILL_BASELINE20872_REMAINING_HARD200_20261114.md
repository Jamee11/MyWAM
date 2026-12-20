# Baseline20872：剩余200条原始HardRandom test

2026-11-14，用户要求优先用已完整测完的Baseline权重测试未选入的200条hard test，并停止当前Baseline18000“训练”（按上下文实际为评估）。

## 停止与保存

仅停止`baseline18000_exec32_l20_8task100_20261114`自有supervisor、模型与仿真；按PID/start ticks及完整run路径核对，不操作任何训练job、Piper模型或4090进程。原18000保留513条完成记录、470成功；完整目标1600未完成，不能标为最终平均。stop快照、逐条记录与停止原因存于原目录`stopped_summary.json`、`status_before_user_stop.json`和原日志。

## 新评估

- Checkpoint：同已完成1600评估的Baseline20872，路径`outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors`。
- 独立输出：`outputs/maniskill_eval/baseline20872_exec32_hard_remaining200_20261114`。
- 仅取archive中`group=maniskill_franka / collection=maniskill_hard / split=test`、且ID不在旧1600清单的精确补集，200unique；8任务各25条，D50/M150。无Clean、无val、无基础随机500条。
- 确认与旧800 hard test ID无交集，合并恰等于原始1000 hard test全部ID；检查与train的ID/family/seed/numeric/media无重叠。复用archive_protocol.build_plan的原生环境JSON/seed/hard_index/reset/预算恢复，仅在准备进程内换选集，不改共享源码。
- 与旧Baseline20872相同deploy、normalizer、10去噪、完整32执行、600步/20Hz、官方joint MoT compile＋cache.99/max3、成功判据/reset；不保存视频。
- GPU5完整模型，L20 GPU1/4/6并行仿真，24slot/10条batch，本200条最多20个初始batch并发，按余量派发。不碰GPU7与Piper两实验。

## 启动与结果

supervisor1614685已启动加载及原Baseline真实fixture加速验证。通过后自动派发；启动不是成绩。

新200条结果见`summary.json`；`maintenance/combine_when_complete.py`在完整结束后按ID核对，并将旧800条（790成功）＋新200条汇总到`combined_hard1000.json`，给出完整1000条HardRandom成绩和逐任务125条结果。

这只补齐原始hard test。原始2000条test中的基础随机500条仍未纳入本轮；后续若要原始纯test总分，应单独处理，不把此前Clean300 val合入test。

## 最终结果：2026-11-14 07:11:04UTC

剩余200条全部完成，199/200=99.5%；与此前800条790成功合并，完整原始HardRandom test为989/1000=98.9%。200条ID及task/condition/domain/split/seed与冻结补集逐项相同，所有仿真退出0，模型正常清理释放；final_independent_audit.json passed。combined_hard1000.json对原始1000 ID做并集核验。原始基础随机500条尚未纳入，不能把98.9%称全部2000 test均值。

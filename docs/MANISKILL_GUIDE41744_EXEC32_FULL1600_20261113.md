# ManiSkill Guide41744：执行32步的完整1600条评估

2026-11-13，用户明确停止30000的8/32诊断并切换最终Guide41744，要求每任务Clean和Random各100条，不影响π0.5。

## 配置

- Checkpoint：`outputs/1112-maniskill-2epoch-guide/checkpoint_step_41744.safetensors`。
- 独立输出：`outputs/maniskill_eval/guide2epoch41744_exec32_l20_8task100_20261113`。
- 使用既有Baseline2epoch完整评估的同1600条清单，字节复制；8任务×Clean100＋HardRandom100。Clean是held-out test优先、不足补val；HardRandom为test，D25/M75。不混用旧8步的480条结果。
- Task：lift_peg_upright、pick_cube、pick_cuboid、pick_sphere、place_sphere、pull_cube、push_cube、stack_cube。
- 原生绝对EEF10、原归一化与80维槽位映射、双视图和遮罩、Guide强度0.5/uniform mix0.5、去噪10步、同步生成32并连续执行32后重新读取观测。
- cache0.99/max_skips3、已验证FFN compile；复用现有数值/Guide实际调用验证，保留600控制步/20Hz、原成功判据与reset，无视频。
- 模型主体L20 GPU1，T5 GPU5；仿真在L20 GPU4/5/6按显存动态派发，24个会话slot、每卡至多8路。GPU0 π0.5及其4090评估、隧道和GPU7均不触碰。
- 仅新增运行私有部署/调度，不改训练、共享模型或原评估入口。权重只读链接，部署配置独立复制；本次部署配置相对旧41744只改inference_horizon8→32。

## 诊断收尾

检查终止操作前，30000 exec32已于17:07:31UTC自动完成180/180并释放进程。因此未实际杀任何仍在工作的进程。其最终169/180=93.89%，对照exec8为28/180=15.56%，差+78.33pp，逐任务表留在`docs/MANISKILL_EXEC8_VS_EXEC32_PROTOCOL_AUDIT_20261113.md`。不得把这三个任务的93.89%当成完整8任务结果。

## 启动与结果

新supervisor已启动。真实加载/验证通过后自动派发仿真，不将进程启动当成成绩。

- `status.json`：加载阶段、真实worker数、完成episode与成功数。
- `grounding_validation.json`、`server_manifest.json`：本checkpoint真实Guide/服务验收。
- `workers/batch*/run/episodes.jsonl`：固定case ID、seed、结果、控制步数。
- `summary.json`：完整1600条结束后的8任务/两条件结果。

下一步：确认真实模型通过、仿真有控制步推进，逐条结果按case ID汇总，完成后报告Clean/HardRandom/平均，并与该checkpoint旧8步同case子集和历史模型分别对比。改变执行窗口会改变闭环策略行为，不将改善简单归因于训练或Guide。

## 2026-11-13 18:02UTC 实际进度

17:16:47UTC开始派发，GPU/Guide/FFN验证通过，24路仿真实际运行（GPU4/5/6各8）。完成474/1600=29.63%，458成功=96.62%；Clean260/267=97.38%，HardRandom198/207=95.65%。完整条件lift_peg_upright Clean98/100、Hard93/100；pick_cube Clean98/100、Hard89/91尚未完成；pick_cuboid Clean63/66、Hard16/16。当前尚未覆盖全部8任务，不能把96.62%称最终均值。按首46分钟约620rollouts/hour，后续任务耗时可能不同。随后只读审计已产生478个ID无重复，task/condition/domain/split/seed逐项符合冻结1600清单。π0.5模型仍存活，其4090调度继续，未被本次ManiSkill操作停止。

## 最终结果（2026-11-13 19:37:12UTC完成；20:07复核）

1600/1600完整，1569成功，平均98.0625%；Clean786/800=98.25%，HardRandom783/800=97.875%。1600 unique case IDs与冻结plan逐项task/condition/domain/split/seed一致，所有仿真退出0，模型-15为完成后的正常TERM清理，非中途断服。详见final_independent_audit.json。

|Task|Clean|HardRandom|
|---|---:|---:|
|lift_peg_upright|98/100|93/100|
|pick_cube|98/100|96/100|
|pick_cuboid|95/100|100/100|
|pick_sphere|100/100|98/100|
|place_sphere|100/100|100/100|
|pull_cube|96/100|98/100|
|push_cube|100/100|100/100|
|stack_cube|99/100|98/100|

本轮是完整8任务且执行32步的成绩；不能把它与历史执行8步的其他checkpoint差异全部归因于训练方案。下一步如比较模型，应统一32步执行、同1600case。

# 新Selected70诊断集：最终Baseline20872与Sidecar20872逐任务表

推理协议为32动作执行后重规划、10步去噪，区别于用户原表的历史8步执行数据。采用固定1600条清单（800Clean＋730旧Hard＋70新增胜负筛选Hard）。两checkpoint均为20872；Baseline指本地ColorJitter2epoch最终模型，不是官方发布权重。统计为已有1530记录与新增70真实配对记录的重组，不是新完整1600闭环重跑，不能作为无偏标准分数。pi0.5此表保留未测--，不得沿用另一Piper模型的成绩。

| Task | Baseline Clean | Baseline Random | Sidecar Clean | Sidecar Random |
|---|---:|---:|---:|---:|
| lift_peg_upright | 100 | 91 | 98 | 96 |
| pick_cube | 100 | 94 | 98 | 97 |
| pick_cuboid | 100 | 95 | 97 | 98 |
| pick_sphere | 100 | 94 | 98 | 99 |
| place_sphere | 100 | 95 | 100 | 99 |
| pull_cube | 98 | 97 | 96 | 98 |
| push_cube | 100 | 93 | 100 | 100 |
| stack_cube | 99 | 93 | 99 | 99 |
| Avg. | 99.625 | 94.00 | 98.25 | 98.25 |

每格分母100。Baseline总1549/1600=96.8125%，Sidecar1572/1600=98.25%。Baseline Clean797/800=99.625%，LaTeX按half-up两位显示99.63，而非Python二进制round的99.62。原Baseline20872保留1530中1518成功，新70成功31；Hard保留721成功＋新31=752/800。Sidecar总与Clean/Hard不变。

LaTeX文件：docs/tables/maniskill_selected70_recomposed_20872.tex。替换用户原表的数值，保留方法名与pi0.5空项；caption及表注明确诊断集和重组性质，以免被当成原始无偏ManiSkill标准结果。

# ManiSkill Baseline20872：执行32步完整1600条

用户追加与刚完成Guide41744一致的完整评估，checkpoint：
`outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors`。

独立输出：`outputs/maniskill_eval/baseline20872_exec32_l20_8task100_20261113`。

- 与Guide41744 exec32完整1600的plan字节完全相同，8任务×Clean100/HardRandom100，1600unique IDs；Clean test优先不足补val，HardRandom test D25/M75。
- 模型完整部署L20 GPU5；仿真GPU1/4/6各最多8路，共24slot，按实际余量启动；不占GPU7。π0.5模型GPU4（与仿真共享余量）、4090评估独立，均保留。
- 原Baseline20872部署投影：绝对EEF10、前10有效80维槽、原stats/双视图；无Sidecar/Guide。仅执行horizon8→32；去噪10，600步预算、20Hz、成功判据/reset保持，无视频。
- 沿用上次Baseline正式1600的官方joint MoT compile+cache.99/max3，加载后两真实fixture做eager_cached与compiled_cached对比并记录重复/数值误差。它与Guide的FFN编译级别不同，不声称所有浮点输出路径相同。过去BF16编译对eager maxabs .0078125，报告总体通过代表原生编译路径真实执行、输出有限和重复一致，不代表bitwise等价；新数值以validation.json为准。
- 复用已验证的数据/控制器，无重做数据集验收，不改训练或共享源码。运行私有单卡Baseline server，独立1600调度器，完整权重只读链接。

当前supervisor已启动进行权重SHA/加载及官方加速验证，完成后自动派发仿真；未将加载当成闭环成功率。过程看status.json，最终看summary.json；后续与Guide41744的1569/1600=98.0625%按相同case比较，再与Baseline自己旧8步1060/1600=66.25%分别比较，避免训练差异与执行窗口混淆。

## 实际启动（2026-11-13 20:20UTC）

模型1518801在GPU5完整单卡加载成功，原生absolute EEF10/80D投影和训练stats已实际生效。官方compiled joint loop真实启用，两个fixture完整32×10有限动作、重复完全一致；compiled与eager_cached maxabs均.0078125，与本Baseline旧8步验收相同，不冒充bitwise等价。compile_fixture_0/1.json保留逐动作证据。

20:20:23UTC supervisor1518690开始真实派发L20仿真，按GPU1/4/6余量逐步增至24；原计划1600不变，当前首条完整episode尚待。π0.5最终10973的4090队列同时推进，两个端口池230xx与644xx独立。

## 最终结果（2026-11-13 22:31:50UTC完成；11-14 05:47复核）

1600/1600完整，1587成功，平均99.1875%；Clean797/800=99.625%，HardRandom790/800=98.75%。1600 ID及task/condition/domain/split/seed逐项符合plan，全部仿真退出0，模型正常收尾释放，独立审计passed。与相同1600case且执行32步的Guide41744相比，Baseline多18条成功，高1.125个百分点（Guide1569/1600=98.0625%）。本组32步协议下没有观测到Guide相对Baseline的平均增益，两者均近天花板，不能与历史执行8步的结果直接混作训练改进结论。

|Task|Clean|HardRandom|
|---|---:|---:|
|lift_peg_upright|100/100|95/100|
|pick_cube|100/100|97/100|
|pick_cuboid|100/100|99/100|
|pick_sphere|100/100|100/100|
|place_sphere|100/100|100/100|
|pull_cube|98/100|99/100|
|push_cube|100/100|100/100|
|stack_cube|99/100|100/100|

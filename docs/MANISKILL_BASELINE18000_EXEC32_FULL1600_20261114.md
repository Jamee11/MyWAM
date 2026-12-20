# ManiSkill Baseline18000：32步执行、完整1600条

2026-11-14，用户要求新增同一Baseline训练run的checkpoint18000测试。

权重：`outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_18000.safetensors`。

独立输出：`outputs/maniskill_eval/baseline18000_exec32_l20_8task100_20261114`。

## 与上次对齐

复用Baseline20872已完整完成的exec32评估，不覆盖历史结果。本轮唯一模型差异为20872→18000；deploy.yaml、原归一化和部署映射字节相同，plan.json字节相同，1600unique IDs、16任务条件各100已核验。与Guide41744 exec32也是同一份1600case及seed。

- 8任务：lift_peg_upright、pick_cube、pick_cuboid、pick_sphere、place_sphere、pull_cube、push_cube、stack_cube。
- 每任务Clean100＋HardRandom100，共1600；Clean held-out test优先、不足补val；HardRandom test D25/M75。
- 生成32步、执行完整32步后重规划，去噪10步，600控制步/20Hz、原成功判据和reset不变。
- 原Baseline，无Sidecar/Guide；原绝对EEF10/80维槽位映射、原双视图、原normalizer。
- 保留上次官方joint MoT compile＋cache0.99/max_skips3；真实fixture检查有限32×10输出、重复及compiled/eager_cached差值，不将编译误差说成bitwise等价。
- 模型L20 GPU5完整单卡，仿真GPU1/4/6按余量最多24路（每卡8）。不保存视频，不占GPU7，不更改Piper模型/4090评估。

配置与小范围检查复用上次，不重复数据集全量验收或改训练/共享模型。完整权重只读链接，部署配置独立复制，旧Baseline20872与Guide结果均保留。

## 启动及查看

后台supervisor已启动进行权重SHA、加载和加速路径验证，通过后自动派发24路仿真。启动状态不等于已完成rollout。

- `status.json`：真实加载阶段、worker数量、完成与成功数。
- `validation.json`、`compile_fixture_*.json`：本次18000实际模型动作检查。
- `workers/batch*/run/episodes.jsonl`：逐条case ID/seed/成功与控制步数。
- `summary.json`：完整1600条最终结果。

比较参照：Baseline20872 exec32为1587/1600=99.1875%，Guide41744 exec32为1569/1600=98.0625%。本轮完成后按相同case比较18000/20872，区分训练步数与执行窗口，不能混用旧8步结果。

## 中止记录与同case比较

用户优先hard200补测，中止18000评估并保存513条/470成功，剩1087未完成。相同513个case/seed在Baseline20872为505成功：91.6179%对98.4405%，后者高6.8226pp。18000独有成功6，20872独有成功41。

|Task|相同样本数|18000|20872|
|---|---:|---:|---:|
|lift_peg_upright|200|159|195|
|pick_cube|199|197|196|
|pick_cuboid|111|111|111|
|pick_sphere|3|3|3|

净增35条主要来自lift_peg_upright：200条中159→195（+36），Clean82/100→100/100，Hard77/100→95/100。pick_cube相同199条197→196（−1），其他已覆盖持平。后三四任务尚未覆盖，不能把此部分结论当成18000全1600最终结果。paired_vs20872_on_preserved513.json保存来源。

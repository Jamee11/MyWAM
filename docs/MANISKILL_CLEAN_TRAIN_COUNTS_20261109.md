# ManiSkill Clean训练集统计（2026-11-09）

统计时间：2026-11-09T11:32:39.146794+00:00。仅统计，不修改/提交训练或生成新训练manifest。

来源：`datasets/multisim_sidecar_archive_v2_20261025/manifest.ready.json`，group=maniskill_franka。现有精简目录`datasets/maniskill_train16k_rgb_only_20261107`的16000个episode ID与完整归档ManiSkill train完全一致，因此直接筛选精简目录亦可，不需重新处理图像/动作。筛选条件：split=train AND selected_for_midtrain=true AND domain=Clean。

|任务|Clean train|全部域train|占比|
|---|---:|---:|---:|
|lift_peg_upright|500|2000|25.0%|
|pick_cube|500|2000|25.0%|
|pick_cuboid|500|2000|25.0%|
|pick_sphere|500|2000|25.0%|
|place_sphere|500|2000|25.0%|
|pull_cube|500|2000|25.0%|
|push_cube|500|2000|25.0%|
|stack_cube|500|2000|25.0%|
|合计|4000|16000|25.0%|

全部ManiSkill归档20000条，含train16000/val2000/test2000。Clean总计5000条：train4000/val500/test500，Clean占全归档25%，允许用于训练的Clean4000占全归档20%。val/test保留评估，不合入训练。

Clean有效训练窗口666699，完整训练窗口2671589，比例24.9551%。按当前global batch256、epoch_alignment256，Clean补齐666880窗口，每epoch2605次参数更新，10epoch共26050次；若另做2K预热，总预算再加2000。这里的epoch是Clean子集一轮，10个Clean epoch约等于完整训练集2.5轮的数据窗口量，不能称与全数据10epoch同预算。

判断：可作为Clean-only→Random泛化对照，不保证强随机场景性能更好；与当前全数据训练同时改变域覆盖和epoch预算，因果归因须保留该区别。Foundation起点可避免midtrain已看过Random的混杂；若使用包含Random预热过的checkpoint，则不能将后续Clean-only微调称为从未见Random。原PatchWAM可能改变指令指定颜色的未决风险仍保留。

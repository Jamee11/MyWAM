# ManiSkill原始test与当前每条件100条清单的覆盖

2026-11-14，逐条按manifest group=maniskill_franka、split=test及case ID对照当前冻结1600 plan。

原始ManiSkill共20000条：train16000、val2000、test2000。当前1600条评估实际是1300条test＋300条val，覆盖原始test的65%；还有700条原始test未被选入，不能说当前已完整评测全部test。

|来源|原始test|已选test|未选test|
|---|---:|---:|---:|
|基础Clean|500|500|0|
|基础随机B/C/O/D/M，每域100|500|0|500|
|HardRandom D|250|200|50|
|HardRandom M|750|600|150|
|合计|2000|1300|700|

Clean评估800条含全部500 test和300 val；HardRandom评估800条全部来自hard test。基础随机500条没有纳入当前Clean/HardRandom两组。8任务各还余87或88条原始test，包含基础随机62/63和hard25。

这是“未放进当前清单”的数量，不等于从未被任何历史诊断跑过。当前Baseline20872与Guide41744在同1600清单上的99.19%/98.06%可互相比较，但不是完整2000条纯test平均，且其采样权重不同于原始test分布。若后续补700条，应按case ID补集单独建清单，最终2000纯test汇总只取当前1600中的1300 test再加新700，排除300 val，不能简单合成2300当test。

计数、manifest SHA与未选700条ID保存在outputs/maniskill_eval/test_coverage_20261114.json。本次仅统计/留存，不更改现有评估配置，也未自动启动额外700条。

# 当前本地Piper Sidecar/Baseline权重与评估覆盖

2026-11-14，扫描实际存在的`outputs/piper_sidecar`、`outputs/piper_baseline`、`outputs/1114-piper-sidecar-guide-1epoch`下checkpoint_step_*.safetensors，并与独立评估state/deployment及文档核对；按文件device/inode去重，共8份。部署副本/软链接不重复计数；π0.5另属模型，不纳此表。只代表当前本地保留的权重，不推断已经删除或未回传的历史中间权重。

|类型/训练系列|checkpoint|闭环评估覆盖|综合成功率|
|---|---:|---|---:|
|旧完整Piper Sidecar 2epoch run|16000|33任务双域各100，原30＋续70完整|89.6667%|
|同run|20000|33任务双域各30完整；尚未补100|88.6869%|
|同run最终|21952|相同33任务双域各100完整|87.2727%|
|新全任务Guide 1epoch|10976|33任务双域各30完整；尚未补100|85.6566%|
|targeted8＋Guide额外续训中间|10600|启动后因用户纠正权重而取消；0完整条件、0有效rollout|暂无|
|targeted8＋Guide额外续训最终|21200|无标准RoboTwin闭环成功率；有离线动作误差/服务输入诊断与真机接口部署|暂无|
|Piper Baseline 2epoch中间|10000|33任务双域各30完整；尚未补100|89.5960%|
|同Baseline最终|10976|33任务双域各100完整|88.1818%|

## 未完成正式闭环的两份

- `outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06/checkpoint_step_10600.safetensors`
- 同目录`checkpoint_step_21200.safetensors`。

此run从旧21952权重在8任务数据上额外训练，10600micro对应额外5epoch，21200micro对应额外10epoch，不是最新全任务Guide1epoch。21200已有离线配对分析，不能称“完全没测试”，但没有任务rollout成功率；见PIPER21200_VS21952_ACTION_ERROR_20261112.md。其非续训任务离线误差曾退化，若后续闭环应区分目标8任务与其余任务，并可用统一33任务评估遗忘。

Baseline当前仅找到10000/10976两份，两者均已有闭环结果，没有尚未启动评估的现存Baseline checkpoint。10000只是30条速测，未有每条件100条完整结果。Sidecar20000和新Guide10976亦只完成速测；“未补全100”与“从未闭环评估”是不同状态。

原始路径/大小/device/inode及计数保存在`outputs/robotwin_eval/piper_checkpoint_coverage_20261114.json`。本次只盘点，未擅自启动targeted8新评估或更改已有结果。


## 2026-11-15后续更新（以上为11-14历史盘点）
Sidecar20000已完成原30＋新70，5921/6600=89.7121%；新Guide1epoch10000也已完整速测1729/1980=87.3232%，现存权重增至9份。Pi0.5最终10973为5115/6600=77.50%。最新所有checkpoint/双域/分母及原始条件复核见[Piper重新审计总表](PIPER_EVAL_INVENTORY_AUDITED_20261115.md)，不可继续引用上文“20000尚未补100”。

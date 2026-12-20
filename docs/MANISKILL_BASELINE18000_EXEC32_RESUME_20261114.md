# ManiSkill Baseline18000：保留513条，继续完整1600

用户要求恢复此前中止的Baseline18000。新独立续跑目录：
`outputs/maniskill_eval/baseline18000_exec32_resume_l20_8task100_20261114`。

源：`baseline18000_exec32_l20_8task100_20261114/stopped_summary.json`，保存513条/470成功。逐条与冻结1600 plan核对ID/task/condition/split/domain/seed，原worker日志没有render error；513 ID唯一。新pending严格为补集1087，不重跑已完成episode，即使所属task只部分完成也只补该task剩余case。

`preserved_episodes.json`保留原结果；`remaining_plan.json`保留补集；`plan.json`仍为完整1600。续跑supervisor的completed从513条初始化，pending仅1087；最终aggregate汇总完整1600，而不是把新1087单独当最终成绩。查看逐条原始数据时须同时读取preserved_episodes和新workers，不能仅数新workers文件。

权重是原同run checkpoint_step_18000.safetensors，原deploy/stats/config保持，32步执行/10去噪/官方joint MoT compile＋cache.99max3/600步20Hz/无视频；8任务Clean和Hard各100。模型L20 GPU5完整单卡、sim1/4/6最多24，端口23100–23123独立，避免干扰仍在收尾的旧Sidecar230xx。GPU7和Piper两组不动。

supervisor1692005已实际后台启动，模型1692136加载/真实fixture验证通过后自动派发；与旧Sidecar收尾并行，不必等它完全结束。日志、status及后续summary均在新目录，旧中止状态与513条历史不覆盖。

本轮完成后再用同1600对Baseline20872 99.1875%比较；此前同513为18000 91.6179%、20872 98.4405%，不能把前者当18000完整均分。

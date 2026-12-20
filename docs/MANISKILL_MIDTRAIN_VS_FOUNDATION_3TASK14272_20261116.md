# ManiSkill三任务：Midtrain14272与Foundation14272对比

2026-11-16T14:01:18.966500+00:00，用户指定outputs/1116-from-midtrain-maniskill3tasks/checkpoint_step_14272.safetensors，并要求与前一份Foundation三任务结果比较。新源为已有Sidecar的Midtrain56892权重继续训练，不是随机Sidecar；两份三任务后训均2epoch7136updates，前置预训练/预热不同，不称相同总训练算力或结构单因素。

固定替换70后的suite，pick_cube/pull_cube/push_cube各Clean/Hard100，共600。旧评价plan SHAbe7080fee32483f47672d0d7edefb2aa9bca0a5794f2372bfa5f0d5a27ea80e9，新run使用同一筛选脚本，自动完整结果后断言SHA一致再出表。原Guide.5/mix.5、Full Sidecar、32exec/10denoise、FFN compile+cache.99/3、无视频、成功/控制/预算不变。不同模型训练统计各用自己的真实norm，不借旧模型norm。

当前各卡无整卡空间，复用已验证ManiSkill split路由：L20 GPU6主体、GPU0 T5，原32×10输出数学不变，真实fixture FFN/重复验收通过才发布服务；新checkpoint140个Sidecar张量/EOF/config/20D原stats检查通过。模型CPU加载已实际开始，尚无成功率。simGPU2/3/4/5/7按空间最多16，不停止正在运行的Clean Baseline5210。

输出outputs/maniskill_eval/midtrain3tasks14272_selected600_exec32_l20_20261116，launcher2758747、模型2759087，自动比较watcher2761268等600完整结果后生成comparison.md/json并追加本说明；失败会留comparison_pending_failure，不生成假表。

|任务|旧Foundation Clean|旧Foundation Hard|旧平均|新Midtrain|
|---|---:|---:|---:|---|
|pick_cube|98%|94%|96%|待测|
|pull_cube|99%|95%|97%|待测|
|push_cube|100%|100%|100%|待测|
|平均|99%|96.3333%|97.6667%|待测|


## 2026-11-16T15:04:37.420431+00:00 完整结果

# 相同600条三任务评测：Foundation1K预热 vs Midtrain初始化

两模型均完整Sidecar＋Guide，后续三任务2epoch、32执行/10去噪、FFN compile＋cache，无视频。使用最新替换70后诊断suite，case/seed/scene/语言相同；初始化先验及前置训练预算不同，不称纯结构消融。

|Task|条件|Foundation14272%|Midtrain14272%|差值pp|
|---|---|---:|---:|---:|
|pick_cube|Clean|98.00|98.00|+0.00|
|pick_cube|HardRandom|94.00|97.00|+3.00|
|pull_cube|Clean|99.00|95.00|-4.00|
|pull_cube|HardRandom|95.00|96.00|+1.00|
|push_cube|Clean|100.00|100.00|+0.00|
|push_cube|HardRandom|100.00|99.00|-1.00|
|平均|Clean|99.00|97.67|-1.33|
|平均|HardRandom|96.33|97.33|+1.00|
|平均|all|97.67|97.50|-0.17|

## 2026-11-16T15:55:37.948877+00:00 固定清单前30/50与完整100的配对分析

N指每任务每条件前N条，三个任务总数6N；原清单顺序，非完成时间、不按胜负筛选。完整600条原始记录均唯一，两个模型same case/seed/domain/instruction identity相符。以下位置不是新仿真重复，而是原完整结果子集统计。

|N|Task|Foundation Clean%|Midtrain Clean%|Foundation Hard%|Midtrain Hard%|Foundation Avg%|Midtrain Avg%|Delta pp|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|30|pick_cube|100.0000|100.0000|86.6667|100.0000|93.3333|100.0000|+6.6667|
|30|pull_cube|96.6667|96.6667|86.6667|90.0000|91.6667|93.3333|+1.6667|
|30|push_cube|100.0000|100.0000|100.0000|96.6667|100.0000|98.3333|-1.6667|
|50|pick_cube|98.0000|98.0000|88.0000|96.0000|93.0000|97.0000|+4.0000|
|50|pull_cube|98.0000|92.0000|90.0000|92.0000|94.0000|92.0000|-2.0000|
|50|push_cube|100.0000|100.0000|100.0000|98.0000|100.0000|99.0000|-1.0000|
|100|pick_cube|98.0000|98.0000|94.0000|97.0000|96.0000|97.5000|+1.5000|
|100|pull_cube|99.0000|95.0000|95.0000|96.0000|97.0000|95.5000|-1.5000|
|100|push_cube|100.0000|100.0000|100.0000|99.0000|100.0000|99.5000|-0.5000|

综合前30：Foundation171/180=95%，Midtrain175/180=97.2222%；前50：287/300=95.6667% vs288/300=96%；完整100：586/600=97.6667% vs585/600=97.5%。前30Midtrain高4成功，前50高1，完整100低1，排序对前缀长度敏感。不能据前30正差替换完整结果。

更重要：HardRandom清单先D后M，按前缀取样改变域配比。每任务前30是25D+5M，前50是25D+25M，完整100是25D+75M。三任务合计75/15、75/75、75/225。outcome-selected场景数量分别14/24/24。因此不同N的差异不只样本数，还包括不同域配比与场景组成；只能报告具体固定前缀敏感性，不声称标准等分布速测/独立泛化优势。

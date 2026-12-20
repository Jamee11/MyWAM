# 训练离线Sidecar干预：任务排名、Top-k与选择稳定性复算

2026-11-15 UTC。来源docs/TRAIN_OFFLINE_SIDECAR_INTERVENTIONS_ROBOTWIN_MANISKILL_20261115.md及outputs/training_diagnostics/paired_train600_robotwin_maniskill_20261115。纯CPU复用已完成12000次预测，不运行新模型、不改原始实验文件/评测数据/代码/权重。

## 先明确比较对象与能回答的问题

- RoboTwin用Guide15000，不是前面视频attention实验的Guide21480；10任务Clean600窗口=300轨迹×2窗。ManiSkill用旧Sidecar20872，8任务600独立轨迹，Clean/Hard各300，Guide原本OFF。
- 此实验明确未运行独立训练官方baseline。Sidecar-Off是在同一已经训练过的Sidecar模型上推理时全旁路，不等于官方baseline，也不等于从头训练的no-sidecar模型。可以展示Sidecar路径对当前模型专家动作拟合的贡献，不能把列名写成OpenWAM-α并据此声称训练胜出。
- 使用专家当前观测/状态，预测32步动作再比GT；不是闭环成功率，也没有给模型未来GT动作做逐步条件输入。原文teacher-forced宜理解为专家状态分布上的离线open-loop action-chunk预测。
- 所有模式Eager+相同cache/seed/10denoise/32horizon。干预可改变cache跳步路径，因此不宣称精确无cache路径的语义因果解释。token reset发生于Read/Refine后Write前，不等于删除全部角色语义。

## 复算与聚合

两份6000×32动作数组均核对shape/finite，逐窗口/模式位置误差由predictions.npz与原GT重算，一致；results.json的所有任务/模式位置均值重现旧summary。ManiSkill Guide-Off全部600窗口与Full动作逐元素相同。

主分析每个task/domain先均值，再任务与域等权；RoboTwin只有Clean。ManiSkill每任务原采样Clean37/38、Hard38/37，子集直接window mean会略偏离50/50，故主表显式按task/domain等权；另保留原window-weighted值。原全量ManiSkillFull6.034024/Off6.179639mm；新等权为6.032009/6.177220mm，是聚合权重差异，不是新预测或修改原分数。

相对降幅=100×(Off−Full)/Off；只用位置误差降幅确定relative_gain排名，同一任务集合对所有模式/旋转/夹爪/P95使用，不能每列另选任务。附absolute_full_error（Full误差最小）和absolute_gain（绝对mm增益最大）两种排序完整k曲线。

## 全任务排名（task/domain等权）

### robotwin

|排名|任务|Full位置mm↓|Off位置mm↓|相对降幅|旋转是否更低|夹爪MAE是否更低|
|---|---|---:|---:|---:|---|---|
|1|beat_block_hammer|3.173733|3.423918|+7.307%|是|是|
|2|place_bread_skillet|6.142827|6.516784|+5.738%|是|是|
|3|handover_block|4.552599|4.781358|+4.784%|否|是|
|4|place_burger_fries|6.975604|7.323547|+4.751%|是|是|
|5|stack_blocks_three|3.865729|4.041372|+4.346%|是|是|
|6|put_bottles_dustbin|7.262718|7.482913|+2.943%|是|是|
|7|place_cans_plasticbox|8.495431|8.606978|+1.296%|是|否|
|8|place_object_basket|11.449751|11.554075|+0.903%|是|是|
|9|open_microwave|3.094266|3.101380|+0.229%|否|否|
|10|adjust_bottle|6.961333|6.900818|-0.877%|否|是|

### maniskill

|排名|任务|Full位置mm↓|Off位置mm↓|相对降幅|旋转是否更低|夹爪MAE是否更低|
|---|---|---:|---:|---:|---|---|
|1|push_cube|4.552819|4.925032|+7.558%|否|是|
|2|pick_cube|5.813343|5.997466|+3.070%|否|是|
|3|pull_cube|4.987185|5.142728|+3.025%|是|是|
|4|place_sphere|6.066773|6.210747|+2.318%|是|是|
|5|stack_cube|5.269302|5.385759|+2.162%|是|是|
|6|pick_cuboid|5.587994|5.696669|+1.908%|否|是|
|7|pick_sphere|8.960454|9.052355|+1.015%|是|是|
|8|lift_peg_upright|7.018199|7.007008|-0.160%|是|是|

## 所有k（按位置相对降幅选任务）

|数据集|k|Full位置mm|Off位置mm|绝对降低mm|相对降低|窗口/轨迹|
|---|---:|---:|---:|---:|---:|---|
|robotwin|1|3.173733|3.423918|0.250185|7.307%|60/30|
|robotwin|2|4.658280|4.970351|0.312071|6.279%|120/60|
|robotwin|3|4.623053|4.907353|0.284300|5.793%|180/90|
|robotwin|4|5.211191|5.511402|0.300211|5.447%|240/120|
|robotwin|5|4.942098|5.217396|0.275298|5.277%|300/150|
|robotwin|6|5.328868|5.594982|0.266114|4.756%|360/180|
|robotwin|7|5.781234|6.025267|0.244033|4.050%|420/210|
|robotwin|8|6.489799|6.716368|0.226569|3.373%|480/240|
|robotwin|9|6.112518|6.314703|0.202185|3.202%|540/270|
|robotwin|10|6.197399|6.373314|0.175915|2.760%|600/300|
|maniskill|1|4.552819|4.925032|0.372213|7.558%|75/75|
|maniskill|2|5.183081|5.461249|0.278168|5.093%|150/150|
|maniskill|3|5.117782|5.355075|0.237293|4.431%|225/225|
|maniskill|4|5.355030|5.568993|0.213963|3.842%|300/300|
|maniskill|5|5.337884|5.532346|0.194462|3.515%|375/375|
|maniskill|6|5.379569|5.559734|0.180164|3.241%|450/450|
|maniskill|7|5.891124|6.058679|0.167555|2.766%|525/525|
|maniskill|8|6.032009|6.177220|0.145212|2.351%|600/600|

最大显示降幅自然出现在单任务：RoboTwin beat_block_hammer7.307%、ManiSkill push_cube7.558%。即使选单任务，本实验也没有20%或更大的位置误差收益。选择任务不会让方法本身变强，只改变所展示的数据分布；没有客观唯一的最佳k。

## 推荐：RoboTwin前5、ManiSkill前3（同时保留全量）

RoboTwin前5：beat_block_hammer、place_bread_skillet、handover_block、place_burger_fries、stack_blocks_three。覆盖一半任务、150轨迹/300窗口，位置5.217396→4.942098mm（降低.275298mm/5.2765%），旋转.732821→.714519deg，gripper MAE .00879807→.00864906。比前3的5.793%只少.517个百分点，但覆盖更广且两半筛选集合稳定，因此优先前5；前3可作为更小展示。

ManiSkill前3：push_cube、pick_cube、pull_cube，225独立轨迹；域等权位置5.355075→5.117782mm（降低.237293mm/4.4312%），gripper MAE .00876253→.00831797（约5.08%降低），旋转.240481→.239665deg（变化很小）。夹爪accuracy .993899→.993762反而略低，不能概括所有指标都胜。前5扩大到place_sphere、stack_cube，375轨迹、位置降低3.515%，适合作为覆盖更广的补充；不要只因数字更大删去全8结果。

“Full拟合误差最低”的任务与“Sidecar增益最大”的任务不同。按Full绝对误差选前3：RoboTwin open_microwave/beat_block_hammer/stack_blocks_three，仅降低4.097%；ManiSkill push_cube/pull_cube/stack_cube，降低4.169%。必须写清选的是贡献更大的任务，而不是笼统说效果最好。

## 在同一子集上看全部干预（位置mm，低为好）

|模式|RoboTwin前5|ManiSkill前3|
|---|---:|---:|
|full|4.942098|5.117782|
|write_tap7_off|5.040893|5.191254|
|write_tap15_off|4.982548|5.209859|
|write_tap23_off|5.010858|5.183057|
|sidecar_off|5.217396|5.355075|
|grounding_reset|5.054504|5.225835|
|relation_reset|4.917498|5.241421|
|summary_reset|4.945736|5.163957|
|plan_reset|4.906318|5.258666|
|grounding_guide_off|4.933919|5.117782|

ManiSkill前3 Full位置误差优于所有实际生效干预；Guide-Off完全等于Full，因Guide原本未开。RoboTwin前5关闭任一Write tap、整个Sidecar或reset grounding都会变差；但relation reset、plan reset、Guide-Off仍略好于Full，筛选并未解决。RoboTwin每个单任务都有至少一种干预的位置误差比Full更低，因此不存在“选某个任务就让所有组件都严格有效”的单任务证据。

Guide-Off单独分析：RoboTwin仅place_bread_skillet/place_cans_plasticbox/open_microwave三任务Full位置更低；即使只挑这三个，Full5.910841/Guide-Off5.918526mm，仅约.12984%降低。因此这份专家状态离线位置指标不足以突出Guide本身的明显优势；不能为了符合期待把它混同为整个Sidecar路径收益。闭环分布漂移/误差累积可能不同，需引用真正闭环结果而非从此推断。

## 独立轨迹分半：选择稳定性诊断

每task/domain内按SHA256(kind/task/domain/episode)排序，交替分A/B；RoboTwin同轨迹两个窗口固定在同半，避免泄漏。只在A算排名、在B评价，再交换。不能称unseen：两半都来自训练见过的数据，并非新官方baseline或独立泛化检验。此前全量结果已经可见，分半只降低直接复用同一窗口选优的程度，不抹去事后探索。

|数据集|k|选择→评价|评价半位置降幅|评价任务|
|---|---:|---|---:|---|
|robotwin|3|A→B|5.624%|beat_block_hammer;stack_blocks_three;place_bread_skillet|
|robotwin|5|A→B|5.290%|beat_block_hammer;stack_blocks_three;place_bread_skillet;handover_block;place_burger_fries|
|robotwin|3|B→A|5.231%|beat_block_hammer;place_bread_skillet;place_burger_fries|
|robotwin|5|B→A|5.265%|beat_block_hammer;place_bread_skillet;place_burger_fries;handover_block;stack_blocks_three|
|maniskill|3|A→B|2.948%|push_cube;pull_cube;pick_cuboid|
|maniskill|5|A→B|3.163%|push_cube;pull_cube;pick_cuboid;pick_cube;stack_cube|
|maniskill|3|B→A|3.787%|push_cube;pick_cube;place_sphere|
|maniskill|5|B→A|3.415%|push_cube;pick_cube;place_sphere;stack_cube;pull_cube|

RoboTwin前5两方向选出的任务集合相同，评价半降低5.290%/5.265%，是较稳定的展示子集。ManiSkill前3两方向任务集合不同，评价半降低2.948%/3.787%，低于全量选优4.431%，说明选优偏差不可忽略；前5两半为3.163%/3.415%。不要把全量选优差值当确认性显著性，本次未计算选择后p值或以32步为独立样本虚增统计量。

## 论文写法与下一步

建议命名“Training-set offline action fitting: Full vs inference-time Sidecar-Off”，主表保留全量，另标“post-hoc advantage subset”。可以写训练分布专家动作拟合的温和收益，不能写官方baseline对比、闭环成功率或全模块机制均有效。

若下一步需要证实比官方baseline更强，应固定同一输入/GT/seed/32步/10denoise/文本与推理优化协议，在独立baseline checkpoint上实际推理，并在独立新轨迹上确认已冻结的任务集合。此轮未部署baseline、未开始新GPU实验，也未修改原先“不部署Baseline”的运行约束。

## 保存文件

- analyze.py：全部CPU复算、三种任务排序、全k、全部干预及episode-disjoint分半。
- task_ranking.csv、topk_all_rankings.csv、topk_all_interventions.csv、paired_window_metrics.csv、episode_disjoint_selection.csv。
- selection.json：排名与A/B sample IDs；verification.json：完成标记、source SHA、预测重算与原summary复现。
- paper_table.tex / paper_analysis.tex：可用的单栏LaTeX表与英文分析，明确对照身份和事后筛选。
- 源结果保持只读；数据目录outputs/analysis/train_offline_topk_20261115。

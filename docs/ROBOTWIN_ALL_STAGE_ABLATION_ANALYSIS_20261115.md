# RoboTwin三层Stage：全部相关消融的统一复算与证据边界

2026-11-15 UTC。此前Top-k仅分析专家状态上的训练拟合，未把完整闭环消融一起解释，范围不足。本轮补齐当前/历史完整的层级、token、读取、写入及上下文干预，按checkpoint/采样协议区分，保留全量与不利结果。没有更改权重/指标/seed/原日志，没有新GPU推理，不中断在跑50任务队列。

## 覆盖与去重

- Grounding15000：完整10任务×Clean/Random×30×10模式=6000条闭环；同权重训练离线600窗口×10模式也全部纳入。
- 旧Full21480（1030-warmup2k-to-full10epoch，非1106 Guide21480）：修复渲染异常后的19模式×200=3800条完整闭环，采用merged10_results.json及通过的final_independent_audit，不使用已被替代的前5条阶段统计。离线18模式×40窗及原7模式里的两个head-only零效应控制分别留存，重复模式不叠加样本。
- PatchWAM42960：完整50任务/每域30条的Write-Off/Sidecar-Off/Refine-Off/Plan-Reset/AllTokens-Reset均纳入，各3000条。Full76.20%；历史语言未逐条固定，因此只做同task/domain汇总，不声称严格episode配对；这不是Grounding15000的单层实验。
- 早期42960的Full/Write-Off18条配对pilot单列，不与当前模型混合。
- Grounding15000的50任务三层Write-Off扩展仍在运行：本次冻结state/comparison及SHA，所有结果为快照。浅层/中层/深层必须比较相同完成条件；不能把不同分母的Full总体均值拿来相减。
- experiment_inventory.csv列出相关目录/summary/plan，历史小样本/被替代/非层级实验不冒充新证据。各完整cohort内部已重新核对相同episode/seed/instruction身份；未跨checkpoint拼接三行以制造一致结论。

## 首要结论

**目前的完整闭环数据不支持“去掉浅/中/深任一Write都会使整体成功率下降”。**Grounding15000全600，三种单层Write-Off均略升；旧Full21480完整200也是相同方向。相比之下，Grounding15000训练离线位置误差三种Off都增加，能说明当前训练观测分布上的拟合贡献，但不能叫闭环掉点。

下表drop=Full SR−Off SR，正数才表示Off掉点；负数表示Off反而更好。百分比单位是百分点pp，不是相对百分比。

## Grounding15000，完整10任务，每模式600条

|模式|Clean SR%|Random SR%|综合SR%|关闭后掉点pp|Full-only / Off-only|
|---|---:|---:|---:|---:|---|
|full|91.000|63.667|77.333|+0.000|0 / 0|
|grounding_guide_off|91.333|64.000|77.667|-0.333|32 / 34|
|grounding_reset|92.667|62.000|77.333|+0.000|35 / 35|
|plan_reset|91.000|67.333|79.167|-1.833|27 / 38|
|relation_reset|92.333|65.667|79.000|-1.667|30 / 40|
|sidecar_off|92.000|66.000|79.000|-1.667|27 / 37|
|summary_reset|91.667|65.333|78.500|-1.167|34 / 41|
|write_tap15_off|92.667|65.667|79.167|-1.833|25 / 36|
|write_tap23_off|90.333|65.000|77.667|-0.333|31 / 33|
|write_tap7_off|93.333|67.333|80.333|-3.000|27 / 45|

## 旧Full21480，最终19模式，每模式200条

|模式|Clean SR%|Random SR%|综合SR%|关闭后掉点pp|Full-only / Off-only|
|---|---:|---:|---:|---:|---|
|all_tokens_reset|91.000|66.000|78.500|-1.500|9 / 12|
|ffn_off|92.000|68.000|80.000|-3.000|5 / 11|
|full|92.000|62.000|77.000|+0.000|0 / 0|
|grounding_reset|92.000|68.000|80.000|-3.000|6 / 12|
|plan_reset|93.000|68.000|80.500|-3.500|4 / 11|
|position_off|91.000|65.000|78.000|-1.000|9 / 11|
|refine_off|93.000|69.000|81.000|-4.000|5 / 13|
|relation_reset|93.000|70.000|81.500|-4.500|4 / 13|
|role_embedding_off|88.000|66.000|77.000|+0.000|8 / 8|
|sidecar_off|92.000|63.000|77.500|-0.500|7 / 8|
|sidecar_proprio_off|91.000|67.000|79.000|-2.000|8 / 12|
|sidecar_text_off|93.000|68.000|80.500|-3.500|7 / 14|
|stage_context_off|90.000|65.000|77.500|-0.500|7 / 8|
|summary_reset|90.000|71.000|80.500|-3.500|8 / 15|
|visual_read_off|90.000|66.000|78.000|-1.000|7 / 9|
|write_off|91.000|69.000|80.000|-3.000|4 / 10|
|write_tap15_off|93.000|68.000|80.500|-3.500|4 / 11|
|write_tap23_off|91.000|68.000|79.500|-2.500|6 / 11|
|write_tap7_off|91.000|66.000|78.500|-1.500|7 / 10|

## 当前Grounding15000逐任务三层Write-Off

每任务60条，Full与3种Off同seed/指令；每行均为同一完整Clean+Random集合。

|任务|Full SR%|浅Off掉点pp|中Off掉点pp|深Off掉点pp|
|---|---:|---:|---:|---:|
|adjust_bottle|83.333|-1.667|+0.000|+1.667|
|beat_block_hammer|80.000|-1.667|+1.667|+1.667|
|handover_block|90.000|+5.000|+3.333|+3.333|
|open_microwave|25.000|-11.667|-8.333|-3.333|
|place_bread_skillet|75.000|-5.000|-6.667|-8.333|
|place_burger_fries|86.667|-1.667|-1.667|-3.333|
|place_cans_plasticbox|96.667|-1.667|+1.667|-1.667|
|place_object_basket|71.667|-5.000|+3.333|+3.333|
|put_bottles_dustbin|80.000|-5.000|-5.000|+3.333|
|stack_blocks_three|85.000|-1.667|-6.667|+0.000|

handover_block确实存在三层都降低SR：Full54/60=90%，浅51/60=85%，中52/60=86.667%，深52/60=86.667%。分别只有净3/2/2条差，作为局部依赖例子有效，不等于全任务显著性。

## 能否选择同一组任务，使三个Off都掉点？

对两个完整10任务cohort各自枚举全部1023个非空任务子集。**三种Off必须用完全同一任务集合和两域权重**；不为每一行另挑任务。全部正负子集均保存，不改变任何结果；各k的展示候选以最大化三层中最小drop为准，同分看平均drop和任务名。此为显式事后探索，不是确认性实验。

|权重|k|同一任务集合|Full%|浅Off%|中Off%|深Off%|最小drop pp|
|---|---:|---|---:|---:|---:|---:|---:|
|guide15000_10task|1|handover_block|90.000|85.000|86.667|86.667|3.333|
|guide15000_10task|2|beat_block_hammer;handover_block|85.000|83.333|82.500|82.500|1.667|
|guide15000_10task|3|adjust_bottle;beat_block_hammer;handover_block|84.444|83.889|82.778|82.222|0.556|
|guide15000_10task|4|adjust_bottle;beat_block_hammer;handover_block;place_cans_plasticbox|87.500|87.500|85.833|86.250|-0.000|
|old21480_19arm10ep|2|handover_block;place_bread_skillet|87.500|82.500|85.000|82.500|2.500|
|old21480_19arm10ep|5|beat_block_hammer;handover_block;place_bread_skillet;place_cans_plasticbox;stack_blocks_three|89.000|85.000|88.000|88.000|1.000|
|old21480_19arm10ep|6|adjust_bottle;beat_block_hammer;handover_block;place_bread_skillet;place_cans_plasticbox;stack_blocks_three|85.000|82.500|84.167|84.167|0.833|

Grounding15000只有9个子集满足三层均严格掉点，最大仅3任务；选4个或更多任务，浅层Off已无法严格掉点。旧21480有16个满足的子集，最大6任务。**没有任何相同任务子集能同时在这两份权重上让三层均掉点。**因此不能把每权重分别选出的有利集合当作跨模型稳健证明。

如果必须展示局部案例，当前权重可用handover_block＋beat_block_hammer：Full85%、浅83.333%、中82.5%、深82.5%，下降1.667/2.5/2.5pp，共120条/模式。标题必须写post-hoc task subset，并同时给完整10任务结果，不能将其替代总体消融主结论。该子集的浅层差只净2条，尚无独立复验。

## 训练离线数据：确有三处注入都使拟合误差下降的结果

|cohort|模式|位置误差mm↓|关闭后误差增加%|
|---|---|---:|---:|
|guide15000_train600|full|6.197399|+0.0000%|
|guide15000_train600|write_tap7_off|6.276640|+1.2786%|
|guide15000_train600|write_tap15_off|6.212236|+0.2394%|
|guide15000_train600|write_tap23_off|6.229505|+0.5181%|
|old21480_train40|full|4.889094|+0.0000%|
|old21480_train40|write_tap7_off|4.939263|+1.0261%|
|old21480_train40|write_tap15_off|4.887573|-0.0311%|
|old21480_train40|write_tap23_off|4.926150|+0.7579%|

当前15000完整600窗已经是浅+1.279%、中+.239%、深+.518%误差增加，无须筛选就能给出三层对专家动作拟合的正贡献。但600窗只有300独立轨迹；不能用32步或两个窗口冒充独立episode。旧21480中层位置误差略降.031%，也不是跨checkpoint统一结论。这里是误差上升比例，不能放到Success Rate列写成掉点。

## 更大范围的历史整体模块消融

PatchWAM42960下面是各3000条、同task/domain、历史语言未严格逐episode配对，不能替换当前15000的层级结果。

|模式|Full综合%|干预综合%|综合掉点pp|Random掉点pp|
|---|---:|---:|---:|---:|
|write_off|76.200|75.133|+1.067|+2.933|
|refine_off|76.200|75.467|+0.733|+2.267|
|sidecar_off|76.200|75.000|+1.200|+2.267|
|plan_reset|76.200|75.333|+0.867|+2.200|
|all_tokens_reset|76.200|75.333|+0.867|+2.533|

这些能支持该权重下整体Write/Sidecar/Refine/token路径与性能有关，但只有global-off，不能证明7/15/23各层分别不可缺，也不能独立证明角色语义。早期42960的18对pilot Full13/18、WriteOff14/18是相反方向，已经单列，不覆盖或混入当前大样本。

## 当前50任务扩展的冻结快照

- full：同完成条件N=960，Full78.854%、Off78.854%，drop=+0.000pp。
- write_tap15_off：同完成条件N=600，Full77.333%、Off79.167%，drop=-1.833pp。
- write_tap23_off：同完成条件N=600，Full77.333%、Off77.667%，drop=-0.333pp。
- write_tap7_off：同完成条件N=930，Full78.817%、Off79.462%，drop=-0.645pp。

快照复算时间2026-11-15T15:27:34.097185+00:00；完整源文件SHA在verification.json。三层共同两域齐全任务数为10，目前主要仍为复用旧10任务，不能称50任务已验证。原50任务队列继续，未停止/换seed/重排。

## “三层有作用”与“不同层提取不同信息”需要不同证据

1. 当前write_tap*_off只关闭指定Action Write，Read/Refine、head、持续tokens及后续stage读取仍保留。它检验该位置的直接动作注入，而非该层提取信息是否必要。
2. 四类token reset在三个stage都执行，会影响后续latent；不是“浅层只删Ground、中层只删Relation、深层只删Plan”的交叉实验。不能用全层token reset给某一层贴独占语义标签。
3. 当前每stage都有同类型共享Ground/Relation/Plan heads，同一15tokens持续更新；不是硬编码Stage1仅Ground、Stage2仅Relation、Stage3仅Plan。默认训练loss是Stage3三类主监督，加Stage1 Ground及Stage2 Relation的deep supervision，说明监督侧重，不证明语义严格分离。
4. 代码证据：architectures/dual_system/relational_sidecar.py:291/300/312（Read与Write顺序）；modules/relational_sidecar.py:114（所有stage相同head）；architecture:358（默认深监督）。

因此目前最准确的主张是“多深度的持续关系latent更新与动作注入”，以及训练拟合中的温和贡献。三个stage都掉点与stage×role的信息分工是两个假设，不能由同一张关Write表同时证明。

## 已准备的下一步验证方案（仅文档，不启动新实验）

目标不是预先保证掉点，而是固定协议检验。沿用同checkpoint/manifest/seed/语言/预算和独立会话，不能改变成功判据。先等当前50任务同条件Full＋三WriteOff完成，报告全量及正负任务，不在结果出来后换任务构造总体。

若验证“提取”，需要3个stage-specific Read-Off：只把指定stage的视觉Read增量置零，保留Refine/FFN、持续z及其他stage；与已有3个Write-Off分开比较。它不等于整stage旁路。

若验证“不同层的信息注入”，需要3stage×3role的9格交叉消融：每次仅在一个stage的Action Write中屏蔽Ground/Relation/Plan组K/V，保留该stage及后续z/heads/Guide输出，避免把角色信息传播破坏与局部注入混淆。使用Write的valid key mask排除目标角色，其余valid不变；不修改权重或共享模型实现，不将输出head关闭当信息删除。比较同一种role跨stage的差异，控制role组token数差异。解读为role-token通路依赖，不假称角色语义只存在于这些token。

3 Read-Off＋9 role×stage=12个新增模式；按10任务/两域/30为7200新rollout，Full只有在相同协议且canonical校验一致时才复用，否则加新Full600。私有eval hook应先通过Full恢复/作用调用/数值有限/跨会话隔离检查。当前只记录可执行规格，未修改核心、未部署新模式、未抢占当前队列。

同时在同一输入上记录三stage的Grounding定位、Relation near/contact与Plan方向/移动预测，使用特权标签仅评分，检测表征随深度的变化。要证明三层优于单/双层架构或监督安排优于交换安排，还需相同起点/数据/预算重训；推理删分支只说明当前联合训练网络依赖，不能替代训练设计比较。

## 产物

closed_loop_all_modes.csv（各完整cohort全部模式/Clean/Random）；closed_loop_stage_task_table.csv；paired_episode_outcomes.csv；offline_all_modes.csv；all_shared_task_subsets.csv（2046子集含不利结果）；best_minimum_drop_by_k.csv；coverage.csv；experiment_inventory.csv；snapshots/及verification.json。原始源文件保持只读。没有为达到预期修改成绩、任务成功定义或评测数据。

# 当前评测总表：Aloha、ManiSkill 与 Piper

冻结时间：2026-11-13T14:46:16.150276+00:00。只读核对已有 docs、eval 状态、原生日志及结果，不启停实验、不修改生产代码或原评测文件。

## 统计口径

- Aloha速测：50任务×双域×30=3000；完整：50×双域×100=10000。未齐套不能进入完整主表。
- Piper统一可比较范围：33任务×双域，速测1980、完整6600；不是35任务全套。旧35任务评测有3条件未完成。
- ManiSkill六任务color-distractors（200步）与八任务Clean/HardRandom（600步）分开，不能横比96%和73%。八任务速测480、完整1600。
- 表中m=microstep、u=optimizer update。通常acc2时m/2为更新数；ManiSkill25410的原marker为12708更新，以marker为准。相同20872/21480/42960文件名不代表相同权重。
- 综合=成功episode数/纳入episode数；齐套且各条件等条数时等于任务域等权平均。部分条件阶段值不作全任务排名。
- 所有Sidecar均保留原MoT主路，三tap7/15/23、15×512 latent；Guide表示上tap预测grounding引导后tap读取，不等同普通grounding辅助头。Baseline为原joint_self_attn、无Sidecar/EA监督。

## Aloha：完整30条速测，我们的Sidecar模型

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Warmup2K initial|24000m|87.13|49.27|68.20|2046/3000|Sidecar；早期隔离式2K预热→joint|[结果](../outputs/robotwin_eval/warmup2k24000_4090_all100_30ep_20261023T081011Z/final_results_20261024.json)|
|Full-backward warmup2K|24000m|85.80|46.47|66.13|1984/3000|Sidecar；完整反传、延迟WAM更新2K→joint；ColorJitter|[结果](../outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z/comparison.json)|
|Full-backward warmup2K|32000m|89.00|53.20|71.10|2133/3000|Sidecar；完整反传、延迟WAM更新2K→joint；ColorJitter|[结果](../outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/comparison.json)|
|Full-backward warmup2K|36000m|89.33|51.20|70.27|2108/3000|Sidecar；完整反传、延迟WAM更新2K→joint；ColorJitter|[结果](../outputs/robotwin_eval/fullbackward36000_4090_all100_30ep_20261026T170539Z/comparison.json)|
|Full-backward warmup2K|42960m|89.93|50.07|70.00|2100/3000|Sidecar；完整反传、延迟WAM更新2K→joint；ColorJitter|[结果](../outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/comparison.json)|
|Heads-only|42960m|90.07|50.67|70.37|2111/3000|上述Sidecar从40000继续；辅助损失仅更新预测头|[结果](../outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z/comparison.json)|
|PatchWAM C2R ramp100|20000m|84.20|55.33|69.77|2093/3000|C2R初始化Sidecar；PatchWAM；2K预热＋100步WAM过渡|[结果](../outputs/robotwin_eval/patchwam_ramp100_20000_20261029/comparison.json)|
|Original Full|21480u|88.67|61.00|74.83|2245/3000|Foundation来源2K预热权重→重置优化器，额外joint10epoch；PatchWAM|[结果](../outputs/robotwin_eval/warmup2k_full10epoch_21480_4090_all100_30ep_20261030/comparison.json)|
|C2R-init|10740u|89.13|61.13|75.13|2254/3000|C2R→2K预热→重置优化器，joint5epoch；PatchWAM|[结果](../outputs/robotwin_eval/warmup2k_fromc2r_5epoch_10740_4090_all100_30ep_20261031/comparison.json)|
|XA|21480u|89.00|56.07|72.53|2176/3000|同Original的2K起点；EMA跨外观对齐＋较弱增强；完整Sidecar|[结果](../outputs/robotwin_eval/xa21480_4090_all100_30ep_20261101/comparison.json)|
|PatchWAM C2R ramp100|42960m|87.87|64.53|76.20|2286/3000|C2R初始化Sidecar；PatchWAM；2K包含于10epoch内＋100步过渡|[结果](../outputs/robotwin_eval/patchwam_ramp100_final42960_all50_30ep_20261103/comparison.json)|
|Grounding Guide 1106|10000u|84.53|56.40|70.47|2114/3000|Foundation→2K预热→joint；完整Sidecar＋预测grounding读引导＋PatchWAM；旧GAS|[结果](../outputs/robotwin_eval/grounding_guided10000_full10_all50_30ep_20261107/comparison.json)|
|Grounding Guide 1106|15000u|89.93|64.00|76.97|2309/3000|Foundation→2K预热→joint；完整Sidecar＋预测grounding读引导＋PatchWAM；旧GAS|[结果](../outputs/robotwin_eval/grounding_guided15000_full10_all50_30ep_20261106/comparison.json)|
|Grounding Guide 1106|21480u|89.27|63.27|76.27|2288/3000|Foundation→2K预热→joint；完整Sidecar＋预测grounding读引导＋PatchWAM；旧GAS|[结果](../outputs/robotwin_eval/grounding_guided21480_full10_all50_30ep_20261107/comparison.json)|
|Gradient Recovery 1110|15000u|88.47|63.20|75.83|2275/3000|沿用旧2K权重；Sidecar＋Guide＋PatchWAM；联合阶段GAS平均修正|[结果](../outputs/robotwin_eval/grounding_gradient_recovery15000_full10_all50_30ep_20261110/comparison.json)|
|Gradient Recovery 1110|20000u|88.40|63.47|75.93|2278/3000|沿用旧2K权重；Sidecar＋Guide＋PatchWAM；联合阶段GAS平均修正|[结果](../outputs/robotwin_eval/grounding_gradient_recovery20000_full10_all50_30ep_20261110/comparison.json)|
|Gradient Recovery 1110|21480u|88.67|63.80|76.23|2287/3000|沿用旧2K权重；Sidecar＋Guide＋PatchWAM；联合阶段GAS平均修正|[结果](../outputs/robotwin_eval/grounding_gradient_recovery21480_full10_all50_30ep_20261110/comparison.json)|

## Aloha：完整30条速测，独立训练Baseline

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Baseline + aug|10000u|88.20|55.53|71.87|2156/3000|原生MoT joint_self_attn；Foundation直训＋PatchWAM；无Sidecar/EA/Guide|[结果](../outputs/robotwin_eval/baseline_aug10000_full10_all50_30ep_20261107/comparison.json)|
|Baseline + aug|15000u|89.00|62.33|75.67|2270/3000|原生MoT joint_self_attn；Foundation直训＋PatchWAM；无Sidecar/EA/Guide|[结果](../outputs/robotwin_eval/baseline_aug15000_full10_all50_30ep_20261108/comparison.json)|
|Baseline + aug|21480u|88.67|62.67|75.67|2270/3000|原生MoT joint_self_attn；Foundation直训＋PatchWAM；无Sidecar/EA/Guide|[结果](../outputs/robotwin_eval/baseline_aug21480_full10_all50_30ep_after_grounded15000_20261106/comparison.json)|

## Aloha：完整100条，我们的Sidecar模型

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Original Sidecar|32000m|87.66|45.30|66.48|6648/10000|早期Foundation直训Sidecar＋ColorJitter；无Guide|[结果](../outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/final_results_20261021.json)|
|Full-backward warmup2K|32000m|88.02|52.36|70.19|7019/10000|完整反传、延迟WAM更新2K→joint Sidecar|[结果](../outputs/robotwin_eval/fullbackward32000_supplement70_4090_20261028T035728Z/final_results.json)|
|Original Full|21480u|88.78|61.86|75.32|7532/10000|原2K权重→重置优化器，额外joint10epoch Sidecar＋PatchWAM|[结果](../outputs/robotwin_eval/full21480_remaining32_supp70_20261104/comparison.json)|
|PatchWAM C2R ramp100|42960m|88.02|64.02|76.02|7602/10000|C2R初始化Sidecar＋PatchWAM，2K包含于10epoch内|[结果](../outputs/robotwin_eval/patchwam_ramp100_final42960_supp70_20261103/comparison.json)|
|Grounding Guide 1106|15000u|88.94|63.80|76.37|7637/10000|Sidecar＋Guide＋PatchWAM；旧GAS；历史两条件已修复|[结果](../outputs/robotwin_eval/grounding_guided15000_supp70_after_baseline15000_20261108/comparison.json)|
|Grounding Guide 1106|21480u|87.84|62.74|75.29|7529/10000|同上；历史两条件用独立修复native100替换|[结果](../outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation/corrected100/combined_with_repaired_conditions.json)|
|Gradient Recovery 1110|21480u|88.74|63.64|76.19|7619/10000|同旧2K起点；Sidecar＋Guide＋PatchWAM，联合GAS平均修正|[结果](../outputs/robotwin_eval/grounding_gradient_recovery21480_supp70_20261111/completed_results_independent_20261112.json)|

## Aloha：完整100条，独立训练Baseline

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Baseline + aug|10000u|87.64|55.04|71.34|7134/10000|Foundation原生MoT＋PatchWAM；无Sidecar/EA/Guide|[结果](../outputs/robotwin_eval/baseline_aug10000_supp70_after_grounding15000_20261109/comparison.json)|

官方发布C2R外部参考（本地归档，非本次新复测）：Clean89.36%、Random48.72%、综合69.04%，10000条。来源docs/ROBOTWIN_SIDECAR32K_FINAL_RESULTS_20261021.md及封存issue46表。

## Aloha：同权重推理消融，不能归入Baseline

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Original Refine-Off|21480u|89.40|62.00|75.70|2271/3000|Original Full同权重推理关闭Refine|[结果](../outputs/robotwin_eval/refineoff21480_all50_30ep_20261103/comparison.json)|
|Patch Refine-Off|42960m|88.67|62.27|75.47|2264/3000|Patch最终同权重关闭Refine|[结果](../outputs/robotwin_eval/patchwam42960_refineoff_all50_30ep_20261104/comparison.json)|
|Patch Sidecar-Off|42960m|87.73|62.27|75.00|2250/3000|Patch最终同权重关闭整个Sidecar|[结果](../outputs/robotwin_eval/patchwam42960_sidecaroff_all50_30ep_20261105/comparison.json)|
|Patch Write-Off|42960m|88.67|61.60|75.13|2254/3000|Patch最终同权重关闭全部Action Write|[结果](../outputs/robotwin_eval/patchwam42960_writeoff_all50_30ep_20261105/comparison.json)|
|Patch Full20|42960m|88.13|64.07|76.10|2283/3000|Patch最终完整Sidecar，20步去噪|[结果](../outputs/robotwin_eval/patchwam42960_full_denoise20_all50_30ep_20261105/comparison.json)|
|Patch All-Token-Reset|42960m|88.67|62.00|75.33|2260/3000|Patch最终每tap重置全部Sidecar token|[结果](../outputs/robotwin_eval/patchwam42960_alltokensreset_all50_30ep_20261106/comparison.json)|
|Patch Plan-Reset|42960m|88.33|62.33|75.33|2260/3000|Patch最终每tap重置Plan token|[结果](../outputs/robotwin_eval/patchwam42960_planreset_all50_30ep_20261106/comparison.json)|

## ManiSkill：早期六任务协议

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Sidecar six-task|25410m|—|—|97.83|587/600|六任务完整Sidecar；200步/replan8/FFN compile；无Guide|[结果](../outputs/maniskill_eval/sidecar25410_six_task_100_replan8_max200_matched_20261022/summary.json)|

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Baseline six-task|14000u|—|—|96.00|576/600|Foundation→原生MoT，无Sidecar；六任务color-distractors、200步/replan8|[结果](../outputs/maniskill_eval/baseline14000_six_task_100_replan8_max200_gpu56_20261019/summary.json)|
|Baseline six-task quick50|14000u|—|—|98.33|295/300|同一14K权重；六任务各50条，独立早期速测|[结果](../outputs/maniskill_eval/baseline14000_parallel12_restart1_20261019/summary.json)|

## ManiSkill：八任务完整1600条

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Archive Sidecar 1epoch|20872m|73.62|72.62|73.12|1170/1600|midtrain56892→ManiSkill16K 1epoch；Sidecar＋PatchWAM，无Guide；600步/replan8|[结果](../outputs/maniskill_eval/final20872_l20_gpu3_novideo_20261102T130608Z/run/summary.json)|

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Archive Baseline 2epoch|20872u|68.12|64.38|66.25|1060/1600|Foundation→ManiSkill16K 2epoch；MoT＋ColorJitter，无Sidecar/Guide；600步/replan8|[结果](../outputs/maniskill_eval/baseline_cj2epoch20872_8task_1600_20261110/summary.json)|

## ManiSkill：八任务速测480条

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Guide 2epoch final|41744m|52.92|50.42|51.67|248/480|midtrain56892→ManiSkill16K2epoch；Sidecar＋Guide＋PatchWAM，GAS平均修正|[结果](../outputs/maniskill_eval/guide2epoch41744_l20_8task30_20261113/summary.json)|

下面旧模型480条成绩从各自1600条原始episode中按本次完全相同case ID截取，不是新增重跑：

|模型|Clean%|HardRandom%|综合%|成功/总数|
|---|---|---|---|---|
|旧Sidecar1epoch / 20872micro|75.00|69.58|72.29|347/480|
|Baseline2epoch / 20872optimizer|69.58|62.08|65.83|316/480|
|Guide2epoch / 41744micro|52.92|50.42|51.67|248/480|

## Piper：33任务完整30条速测，我们的Sidecar模型

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Sidecar midtrain→Piper|16000m|90.00|88.18|89.09|1764/1980|混合midtrain56892→Piper2epoch中间点；Sidecar＋PatchWAM；无Guide|[结果](../outputs/robotwin_eval/piper_sidecar16000_l20_33tasks30_20261112/eval/state.json)|
|Sidecar midtrain→Piper|20000m|89.49|87.88|88.69|1756/1980|同上2epoch训练中间点；Sidecar＋PatchWAM；无Guide|[结果](../outputs/robotwin_eval/piper_sidecar20000_l20_to4090_33tasks30_20261112/eval/state.json)|

## Piper：33任务完整30条速测，独立训练Baseline

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Baseline ColorJitter|10000u|91.62|87.58|89.60|1774/1980|Foundation→Piper；原生MoT＋ColorJitter；无Sidecar/Guide/PatchWAM|[结果](../outputs/robotwin_eval/piper_baseline10000_33tasks30_4090_20261113/eval/state.json)|

## Piper：33任务完整100条，我们的Sidecar模型

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Sidecar midtrain→Piper|21952m|87.76|86.79|87.27|5760/6600|midtrain56892→Piper2epoch；Sidecar＋PatchWAM，无Guide；原35任务取双域齐全33任务|[结果](../outputs/robotwin_eval/piper21952_full100_after_patch_20261104/eval/state.json)|

## Piper：33任务完整100条，独立训练Baseline

|模型/实验|文件step|Clean%|Random/Hard%|综合%|成功/总数|实现/训练区别|证据|
|---|---|---|---|---|---|---|---|
|Baseline ColorJitter|10976u|89.64|86.73|88.18|5820/6600|Foundation→Piper2epoch；原生MoT＋ColorJitter；无Sidecar/Guide/PatchWAM|[结果](../outputs/robotwin_eval/piper_baseline10976_33tasks100_20261112/eval/state.json)|

## 未齐套/中止/尚无正式结果：不进入上述全套平均

|实验|完整条件/计划|纳入完整条件成功/条数|该子集SR%|状态|
|---|---|---|---|---|
|Aloha full-backward20k(m)|35/100|718/1050|68.38|interrupted|
|Aloha PatchWAM16k(m)|4/100|44/120|36.67|stopped_by_user|
|Aloha PatchWAM24k(m)|56/100|1177/1680|70.06|stopped_by_user|
|Aloha旧Guide20k(u)|63/100|1426/1890|75.45|stopped_by_user|
|Aloha Baseline21480(u)补100|38/100|2839/3800|74.71|stopped_by_user|
|Piper Sidecar16000(m)补100|64/66|5721/6400|89.39|running|


以上只计完整条件；旧Guide20k中止归档2158条含partial，不能与本表63完整条件1890条混为同一分母。补100行只计已经凑齐100的条件。

- 自训Baseline10740(u)只完成所选10任务双域100：Clean89.10%、Random46.30%、综合67.70%（1354/2000），不是50任务结果。
- 初始Sidecar42960(m)两个中止批次分别20条件1538/2000=76.90%、21条件1237/2100=58.90%，覆盖不同；不能相加后当全50任务。初始Sidecar20k也有多环境部分评测，未找到可作完整全50齐套的记录。
- 旧Piper21952(m)35任务评测只完成67/70条件：5835/6700=87.09%；主表仅取双域齐全33任务5760/6600=87.27%。
- ManiSkill无Guide续训1epoch 20872(m)中止：625/928=67.35%，非完整1600；同928旧Sidecar为75.97%，不是与旧全套73.13%直接比较。
- ManiSkill Guide30000(m)正在独立480条速测，本快照尚无完整结果；π0.5 Piper5000目前为权重回传/验收，未找到正式闭环结果。
- Piper targeted8 Guide10600因用户纠正权重中止，0/66完整条件，无可报告全套均值；不能冒充原Sidecar16000。
- Aloha allstage最终21480训练/传输记录不等于eval结果；PatchWAM C2R32000在仿真前取消；旧Baseline20000等未找到完整评测结果，不填0%。

## 相同Original21480权重的19组局部诊断

此表仅10个选定任务×双域×10=200/组，同一权重推理干预；不算19个checkpoint或全50任务速测。

|干预|Clean%|Random%|综合%|
|---|---|---|---|
|full|92.00|62.00|77.00|
|write_off|91.00|69.00|80.00|
|grounding_reset|92.00|68.00|80.00|
|relation_reset|93.00|70.00|81.50|
|summary_reset|90.00|71.00|80.50|
|plan_reset|93.00|68.00|80.50|
|all_tokens_reset|91.00|66.00|78.50|
|visual_read_off|90.00|66.00|78.00|
|refine_off|93.00|69.00|81.00|
|sidecar_text_off|93.00|68.00|80.50|
|sidecar_proprio_off|91.00|67.00|79.00|
|write_tap7_off|91.00|66.00|78.50|
|write_tap15_off|93.00|68.00|80.50|
|write_tap23_off|91.00|68.00|79.50|
|role_embedding_off|88.00|66.00|77.00|
|ffn_off|92.00|68.00|80.00|
|position_off|91.00|65.00|78.00|
|stage_context_off|90.00|65.00|77.50|
|sidecar_off|92.00|63.00|77.50|

## 本次修正与解释边界

1. Gradient Recovery21480完整100已完成：7619/10000=76.19%、Clean88.74/Random63.64。旧comparison停在99条件，采用completed_results_independent_20261112.json并重算，不能继续称未完成。该独立验收指出前缀resume元数据未填checkpoint SHA；身份在run级绑定，不把此项写成逐episode checkpoint哈希全部齐全。
2. XA渲染异常修复后2176/3000=72.53%，不能沿用旧state的2178/3000。Refine-Off目录还含一项XA修复，已按kind过滤，不能误算101个条件。
3. 旧Guide21480完整100使用两受影响Random条件修复后7529/10000=75.29%，不能采用旧99条件阶段值。Full-backward32k使用已验收recovery overlay补齐第100条件。
4. 当前Aloha已齐套最高速测旧Guide15000为76.97%，最高完整100仍该模型76.37%。新版Gradient Recovery21480完整为76.19%。Baseline完整100只有10K的71.34%；其15K/21480速测75.67%，缺完整100，不能拿较弱10K对照代表最强最终baseline。
5. ManiSkill八任务完整：旧Sidecar73.13% vs Baseline66.25%，+6.88pp；相同480子集旧Sidecar72.29%、Baseline65.83%、新Guide41744为51.67%。新Guide落后不能仅归因Guide开关，还包含初始化/总预算/增强/GAS等变化。
6. Piper完整33任务：旧Sidecar87.27% vs Baseline88.18%，Sidecar低0.91pp；30条速测Sidecar16000为89.09%、20000为88.69%，Baseline10000为89.60%。与完整100分开，不能宣称Piper结构已优于baseline。
7. 多数Aloha完整100为保留30＋续70，语言池/RNG边界不等同连续native100；历史fixed_v1修复、硬件、cache、初始化和训练步数均须保留。Baseline与Sidecar对比不自动是单因素消融。

## 核验产物

注册表46行，全部逐任务域计数重新汇总；各run首/中/末抽核原生scalar/seed记录230份、client.log终态230份。全量原生验收沿用各run独立audit/修复记录，未声称本次重新读取了所有历史日志。ManiSkill原始JSONL全量重算1600＋1600＋480，身份/计数与summary一致。

- [全部汇总CSV](../outputs/analysis/evaluation_inventory_20261113/all_results.csv)、[逐任务域CSV](../outputs/analysis/evaluation_inventory_20261113/per_task_results.csv)、[ManiSkill同480配对CSV](../outputs/analysis/evaluation_inventory_20261113/maniskill_same480_paired.csv)。
- snapshot.json保存每项来源、逐条件计数及来源SHA；build_inventory.py与render_report.py为本次CPU复算脚本，均在outputs/analysis/evaluation_inventory_20261113。旧结果/日志不覆盖。

# RoboTwin20任务×30独立训练轨迹：全模块及Stage×Role离线干预

2026-11-15 UTC，用户授权测试20任务、每任务30条训练数据，分析各模块和三层结构合理性。进一步澄清：Read-Off只能说明读取分支作用，不足以证明每个模块设计或不同层的语义分工。因此采用全模块干预＋Stage×Role局部注入交叉实验为主要诊断，Read-Off仅辅助。只进行离线前向，不训练、不新增独立baseline、不改变模型核心源码、训练集、闭环数据和成功定义。

输出：`outputs/training_diagnostics/robotwin20x30_all_modules_20261115`。

## 冻结模型、样本和资源

- 模型：Grounding15000，原checkpoint SHA256 `43ed631218dca24b3e311ed2412d3a5d03f7a44fbcb2df06d2357d0ef177b8f9`，复用已存在RAM镜像，不新增共享内存权重副本。没有改为之前attention用的Guide21480。
- 当前10任务全部保留：adjust_bottle、beat_block_hammer、handover_block、place_bread_skillet、place_burger_fries、put_bottles_dustbin、place_object_basket、place_cans_plasticbox、stack_blocks_three、open_microwave。
- 新10任务：blocks_ranking_rgb、dump_bin_bigbin、lift_pot、open_laptop、place_a2b_right、place_dual_shoes、place_object_stand、put_object_cabinet、shake_bottle_horizontally、turn_switch。依据官方50任务剩余40个排序后固定等间隔索引选出，在新结果生成前冻结，不按预测胜负挑选。旧10的历史选择仍限制总体代表性，不声称50任务无偏随机样本。
- 每任务实际训练manifest50条中等间隔取30条独立轨迹，每条仅一个anchor，按固定.25/.5/.75循环分布于有效时间范围。共600独立轨迹/600输入窗口，不是旧600窗口/300轨迹。20任务均Clean真实训练数据，不合成Random。
- 复用原LiteRoboTwinSource、decode、payload与prompt路径，当前状态state[anchor]、GT动作anchor+1:anchor+33；32步双臂20D，仅用于输出后评分。输入不得包含未来GT动作/特权标签。
- GPU1，仅在空闲显存≥34000MiB时放置T5/模型；不停止其他进程，不碰GPU7。当前/dev/shm空间紧张，直接读取现有25GB镜像，不再复制。CPU准备数据与CPU模型加载并行。
- Eager、compile OFF、cache .99/max3、seed42、10denoise、32步、CFG1；文本预先GPU编码并缓存，禁止漏缓存后临时下载。镜像hf-mirror.com并开启HF/Transformers离线模式。

## 32条件，19200次生成

### 20种整体模块条件（含Full）

full、write_off、grounding_reset、relation_reset、summary_reset、plan_reset、all_tokens_reset、visual_read_off、refine_off、sidecar_text_off、sidecar_proprio_off、write_tap7_off、write_tap15_off、write_tap23_off、role_embedding_off、ffn_off、position_off、stage_context_off、sidecar_off、grounding_guide_off。

沿用已验证私有intervention.py实现，reset仍为Read/Refine后、Write前指定tokens置零且传往后续stage；All-token reset不等于整个Sidecar旁路，head-only关闭也不能消除训练监督。

### 9种主要Stage×Role条件

`write_tap{7,15,23}_{grounding,relation,plan}_off`。

每次仅在指定stage的Action Write中，把目标role的valid K/V mask置false，不直接置零或替换tokens、Read/Refine、heads、Guide输出及跨stage latent状态；后续状态可因动作hidden变化与模型反馈自然变化，不能要求干预后整个轨迹的latent逐元素等于Full。Grounding索引0:4，Relation4:8，Plan9:15。与置零tokens不同，这里避免修改persistent z，诊断的是本层该role-token组向动作hidden的直接注入。

同role跨stage比较屏蔽的token数量一致；不同role组4/4/6个token，不能仅凭差值大小就宣称更重要的语义。剔除K/V会使其余key注意力重归一化，属于通路干预，不是完美语义删除。

### 3种辅助Read条件

`read_tap{7,15,23}_off`只使该stage的视觉Read增量为零，Refine/FFN/Write保持。它只回答该位置视觉读取对当前模型的影响，不能单独证明模块整体合理性。

## 预先固定分析方式

- 主要结果是专家当前观测分布下32步位置欧氏误差mm，不是SR；另报SO(3)deg、gripper MAE/accuracy/F1、每窗P95的均值、相对Full动作漂移。
- 所有模式使用相同600输入、seed与推理协议；完整20任务/每任务30条等权为主结果，不预设关闭后一定退化。保存逐窗口原始动作、GT、指标和输入SHA。
- 全模块表说明已训练模型的通路依赖；3个Write-Off说明注入位置影响；9格Stage×Role比较同类token在不同层注入的效果，观察是否存在位置×角色交互，不能默认Stage1只Ground、Stage2只Relation、Stage3只Plan。
- 当前所有stage均有相同类型共享heads，默认Stage1 Ground/Stage2 Relation额外深监督只是侧重，不是独占信息设计。因此角色语义是否准确需另看预测监督指标；三层是否优于单/双层、是否优于交换层位安排，仍需同起点/数据/预算重训。
- 不因期望结果改变seed、指标、任务或归一化；若事后展示子集，另行标明并保留全量。32个模式不把32步当独立episode进行显著性检验。

## 验证和持续执行

CPU32模式作用检查：stage-specific Read仅目标stage清零，stage×role Write仅目标stage mask改变、persistent tokens完全保持，flags作用域退出恢复。实际GPU第一输入：原生unhooked Full与hook后Full逐元素相同，每模式重复一致、每模式后恢复Full一致、raw action32×20有限、target事件计数正确、参数version不变；验证通过才进入正式600。

按窗口保存32模式actions+GT于windows/xxxx.npz和配对JSON，完成窗口支持校验experiment SHA与payload SHA后继续；不跳过失败结果或以重新抽样代替。每5窗口更新summary/results/status。模型退出自动释放本实验进程自己的GPU占用，不动其他作业。

supervise.py管理输入准备与worker；process.json记录PID/start_ticks；supervisor_status.json为监督状态，status.json为真实模型加载/推理状态。checkpoint_validation.json、cpu_hook_validation.json、first_input_validation.json各有独立验收，不把“进程已发起”称为GPU推理成功。

## 时间预期

旧同协议单卡6000次生成约41分钟，因此19200次约2小时10分钟外加checkpoint加载、输入准备和文本编码。该估计来自旧吞吐，不是本次实测。首批完成后以status.json的seconds_per_fresh_window/estimated_remaining_seconds修正；CPU准备/校验/加载时间与纯生成吞吐分开。

## 当前状态

32模式CPU作用检查已通过；supervisor2452176、worker2452181、prepare2452180已启动。初始阶段为数据准备及CPU加载，实际GPU验收和完整指标以输出文件为准。没有声称已完成19200次生成。


指令口径补充：检查原训练reader可见train随机采样seen池；本轮为了沿用旧离线诊断的配对输入风格，使用同一episode元数据unseen首句（缺失则seen首句）。因此严格叫训练episode观测上的离线动作拟合，不叫逐次重现训练loss；各模式同指令，不混入未来GT。没有在看到新结果后更换语言。完成后finalize.py自动生成全模式/逐任务/Stage×Role及同role跨stage配对误差区间，全部正负方向均保留。


## 2026-11-15T15:49:30.206897+00:00：实际GPU首批验收通过
600条独立轨迹/20任务输入完整，checkpoint全SHA正确；32模式真实GPU重复/Full恢复/有限动作/事件检查通过，首条Full与旧600窗口诊断相同输入和预测逐元素完全一致。已进入正式生成；核对时完成10窗口/320生成，不是19200完成。排除首条复用验收输出后，实际连续样本约13.196秒/窗口（32条件），剩余约130.9分钟；共享资源下后续吞吐可变。first_input_validation.json、previous_protocol_validation.json与throughput_audit.json留证。GPU进程结束后自动分析全部模式与交叉矩阵，失败不生成伪完整结果。


## 2026-11-15T17:55:54.530316+00:00：全部完成

600独立训练轨迹，32模式，19200生成。所有任务固定在生成前。原始预测和GT逐窗口保留。下表增加为正说明Off误差更大；不是成功率，也不是独立baseline比较。95%区间为按任务分层、episode配对bootstrap，仅针对该训练样本分布，未进行多重比较调整；不由某个显著单格声称语义分工已证实。

|模式|XYZ mm|增加mm|增加%|配对Δ95%区间mm|旋转deg|夹爪MAE|
|---|---:|---:|---:|---|---:|---:|
|full|6.806693|+0.000000|+0.000|[+0.000000,+0.000000]|1.361600|0.006858|
|write_off|6.975467|+0.168774|+2.480|[+0.140723,+0.199231]|1.376797|0.006896|
|grounding_reset|6.932096|+0.125403|+1.842|[+0.106205,+0.146794]|1.377646|0.006921|
|relation_reset|6.805379|-0.001314|-0.019|[-0.008431,+0.005439]|1.362593|0.006859|
|summary_reset|6.821782|+0.015088|+0.222|[+0.001691,+0.035593]|1.365708|0.006839|
|plan_reset|6.802412|-0.004281|-0.063|[-0.018861,+0.016444]|1.367399|0.006848|
|all_tokens_reset|6.970149|+0.163455|+2.401|[+0.135744,+0.192573]|1.375024|0.006882|
|visual_read_off|6.821008|+0.014315|+0.210|[-0.009682,+0.040796]|1.363584|0.006879|
|refine_off|6.932760|+0.126066|+1.852|[+0.105021,+0.150037]|1.381933|0.006916|
|sidecar_text_off|6.805968|-0.000726|-0.011|[-0.007532,+0.006157]|1.364971|0.006854|
|sidecar_proprio_off|6.851159|+0.044466|+0.653|[+0.023652,+0.068486]|1.368405|0.006820|
|write_tap7_off|6.871302|+0.064609|+0.949|[+0.046216,+0.087567]|1.370546|0.006873|
|write_tap15_off|6.823416|+0.016723|+0.246|[+0.006623,+0.026594]|1.360611|0.006832|
|write_tap23_off|6.866654|+0.059961|+0.881|[+0.042270,+0.081358]|1.368157|0.006857|
|role_embedding_off|6.912010|+0.105317|+1.547|[+0.079453,+0.133715]|1.357777|0.007069|
|ffn_off|6.840736|+0.034043|+0.500|[+0.014051,+0.059181]|1.368316|0.006876|
|position_off|6.802183|-0.004510|-0.066|[-0.018832,+0.016579]|1.362482|0.006853|
|stage_context_off|6.812931|+0.006237|+0.092|[-0.008783,+0.026762]|1.366826|0.006835|
|sidecar_off|6.975467|+0.168774|+2.480|[+0.140723,+0.199231]|1.376797|0.006896|
|grounding_guide_off|6.809627|+0.002934|+0.043|[-0.002865,+0.008782]|1.361051|0.006850|
|read_tap7_off|6.788305|-0.018388|-0.270|[-0.036964,+0.006173]|1.365575|0.006852|
|read_tap15_off|6.835867|+0.029174|+0.429|[+0.009479,+0.053940]|1.364488|0.006857|
|read_tap23_off|6.825249|+0.018556|+0.273|[+0.003886,+0.041351]|1.366481|0.006860|
|write_tap7_grounding_off|6.879763|+0.073070|+1.074|[+0.056991,+0.094620]|1.376820|0.006939|
|write_tap7_relation_off|6.812253|+0.005560|+0.082|[-0.000352,+0.011426]|1.360750|0.006850|
|write_tap7_plan_off|6.818633|+0.011939|+0.175|[-0.001539,+0.031150]|1.365190|0.006850|
|write_tap15_grounding_off|6.835787|+0.029094|+0.427|[+0.021390,+0.036777]|1.361503|0.006870|
|write_tap15_relation_off|6.816195|+0.009502|+0.140|[-0.003861,+0.030297]|1.365188|0.006849|
|write_tap15_plan_off|6.818053|+0.011360|+0.167|[-0.002237,+0.032591]|1.365764|0.006848|
|write_tap23_grounding_off|6.874406|+0.067713|+0.995|[+0.050775,+0.089230]|1.364998|0.006844|
|write_tap23_relation_off|6.819438|+0.012744|+0.187|[-0.002048,+0.035668]|1.366069|0.006860|
|write_tap23_plan_off|6.814292|+0.007598|+0.112|[-0.007445,+0.030134]|1.366157|0.006853|

Stage×Role矩阵和同role跨stage对比单独保留CSV。Read-Off为读取分支诊断；局部role Write-Off只屏蔽本层K/V，不改变persistent tokens。所有stage均有所有类型head，role组含4/4/6token，不能把差值简单解释为完整语义删除或结构最优。三层最优性和监督分配优越性仍需受控重训。使用原训练episode观测，但指令沿用旧诊断优先unseen[0]、fallback seen[0]；不是逐次重现训练seen-pool采样损失。缓存近似可能与干预交互。



## 完成后独立复核与结论解读

## 核心结论

完整20任务无需挑子集，关闭任一Write均使平均XYZ误差上升：Full6.806693mm，浅6.871302（+.064609mm/+.949%），中6.823416（+.016723mm/+.246%），深6.866654（+.059961mm/+.881%）。各自配对bootstrap95%区间的增加均>0，但区间没有多重比较校正，且都是训练观测分布条件结果。各任务方向分别16/20、14/20、18/20变差，并非每任务每指标都降低。

全部Write/Sidecar-Off6.975467mm（+2.480%），19/20任务变差；本实验两者位置误差数值相同不外推任意状态/部署的动作完全一致。Grounding reset+1.842%，20/20任务误差都升；Refine-Off+1.852%、Role-Embedding-Off+1.547%、Proprio-Off+.653%、FFN-Off+.500%，当前位置指标上依赖较明确。

## Stage×Role

各层只屏蔽指定role组的Action Write K/V时，Grounding组影响为浅+1.074%、中+.427%、深+.995%，比相应Relation/Plan更突出。Grounding浅vs中增加差+.043977mm（区间[.027519,.066213]），深vs中+.038619mm（由中vs深对比取负），浅vs深+.005357mm区间跨0。可描述Grounding组在浅/深注入影响更强，不能描述浅层独占Ground。

Relation组为浅+.082%、中+.140%、深+.187%；Plan组浅+.175%、中+.167%、深+.112%。它们各格增加区间均跨0或包含微小负值，同role跨stage的9个contrast中Relation/Plan全部区间跨0。并未显示“中层Relation最重要、深层Plan最重要”的预设分工。所有stage都有全部head/role，角色信息也可能分散到其他latent，不能只凭数值认定语义删除。

全层Relation reset−.019%、Plan reset−.063%、Guide-Off+.043%，各自XYZ增加区间都跨0；Relation reset在14/20任务、Plan reset在16/20任务的误差反而略低。因此当前离线位置指标未显示这几条支路的稳定收益。global reset在3处直接修改latent且向后传播，与单层K/V mask不是同一种干预，9格不能相加预测global reset结果。

浅Read-Off−.270%，中+.429%、深+.273%；浅Read的区间跨0，而中深为正。Read与Write的结论不一样，不能统称所有层“提取和注入”都已证明有用。

## 论文可支持的表述

支持：三处Action Write对训练观测上的平均位置拟合都有温和正贡献；Grounding token组注入和latent refine的贡献更明确。

不支持：三层都提高闭环SR；所有模块都有正贡献；浅Ground/中Relation/深Plan形成已证实的语义分工；Guide在本指标上有显著收益；三层结构优于受控单/双层重训架构。

上述正负结论均引用完整20任务，无任务或模式选优。完整指标和区间在final_all_modes.csv，分任务在final_task_modes.csv，交叉矩阵和同role阶段对比单独保存。下一步若研究角色分工，应检验各stage预测质量/交互作用，再做相同训练预算的语义监督/层位对照；不能将训练拟合误差改善替代闭环结果。


论文单列Write表及英文分析已保存papers/relac_cvpr2027/robotwin20x30_all_modules_20261115/table_stage_write_cvpr.tex、analysis_stage_write.tex；CVPR双栏环境中的单列预览stage_write_ablation_preview.pdf已编译，五行与最终CSV核对一致，无overfull。

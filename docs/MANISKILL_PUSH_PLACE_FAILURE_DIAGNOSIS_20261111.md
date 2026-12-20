# ManiSkill PushCube与PlaceSphere失败诊断


## 2026-11-11T07:37:17.851122+00:00：PushCube/PlaceSphere配对视频诊断
用户授权分析baseline低PushCube及两模型低PlaceSphere并录视频。独立outputs/analysis/maniskill_push_place_video_20261111，正式1600结果不变；7个固定case×baseline2epoch/旧Sidecar1epoch=14段front+wrist20fps视频，原10denoise/cache/各自compile/32→8/native600/seed/reset/判据不变。按预定成功组合bucket取最低seed，含Clean/Hard M、双方成功、双方失败及胜负反转；示例不是随机样本，不据此估计失败类型比例。只记录object/bin/goal与grasp/static信息，模型输入仍仅RGB/EEF/text，不传GT标签。
本地显存不足完整T5+policy，新增仅诊断wrapper：先用原GPU BF16 encode_text预计算所有固定prompt（含2正式fixture），GPU原运算、原权重、原tokenizer；把T5存回CPU后原set_dtype_device仅policy/VAE/Sidecar上GPU2，engine原prompt cache填GPU特征，未规划prompt缓存miss直接报错，不CPU替代计算或改推理。每模型2真实fixture动作与自己正式保存的cache+compile结果逐位比较、重复一致通过才录制；这是部署内存调度，不改共享训练/model/评估源码。GPU1四sim约2.5GiB，GPU7/4090及RobotWin补测不动；若OOM/数值不一致，仅本独立诊断中止，不能把诊断动作当正式复现。
离线已确认：PushCube baselineClean31/Hard23 vs旧80/76，104旧胜2baseline胜，146baseline失败全600；不能仅归因random。PlaceSphere baseline44/51 vs旧36/41，双方同失败82/200；实际evaluate要求XY<=5mm、高度<=5mm、静止lin1cm/s&ang.5rad/s且未抓持。PushCube固定goal+X.15m、radius.1m且obj仍在桌面；不是任意推方向。具体接触/夹取/释放错误尚待视频与物体轨迹，不提前认定。


## 2026-11-11T07:51:15.697371+00:00：已确认的离线分布与数值验收

| Task / domain | 旧Sidecar1epoch | baseline2epoch | 条数 |
|---|---:|---:|---:|
| push_cube Clean |80%|31%|100|
| push_cube D |88%|20%|25|
| push_cube M |72%|24%|75|
| place_sphere Clean |36%|44%|100|
| place_sphere D |40%|44%|25|
| place_sphere M |41.33%|53.33%|75|

PushCube旧成功baseline失败104，反向2，双方失败42。两模型成功步数均值162.81/201.89但各自成功集合不同，不能当同case完成速度因果比较。所有146个baseline失败均600步，没有以基础设施中断充作失败。六种颜色baseline全部下降，非单一颜色类别漏识别。

初态400case的HDF5 extra物体/目标/基座/TCP与物理属性已读取。PushCube按物体相对基座平移X（当前基座朝向保持原任务约定）全200分三等份：X<.59063m旧36/67、baseline2/67；中组旧55/66、baseline17/66；X>=.64546m旧65/67、baseline35/67。Clean内部低X18/35对2/35，高X37/38对22/38，关联不只来自HardRandom混合。该分组是事后探索，位置/颜色/任务几何可能相关，不当独立因果或显著性结论。候选机制是接近点或接触阶段的空间适应性，需world TCP/物体/接触轨迹确认。

PlaceSphere双方失败82，旧独胜23，baseline独胜41。球半径约2cm、容器内半边约2cm，默认物理放置几何紧，判据中心XY/高度各5mm且静止释放；当前失败可能来自未抓取、搬运掉球、目标偏差、未释放或未稳定，不能仅凭最终成功率指定哪类占多数。

baseline诊断的GPU原prompt预计算→CPU保留T5→原GPUpolicy方式，两原正式fixture重复动作均逐元素相同，max_abs_error=0。第一次parent缺ROOT sys.path在任何GPU分配前失败，已修复并保留status_initial_import_failure.json。首个compile预热约227秒期间本机NVML查询也长时间等待，之后恢复并完成4次推理，未使用GPU reset/未停止其他作业，不能确定驱动锁等待根因。07:49UTC四路视频启动；尚不能称14视频都已完成。

解释边界：当前baseline官方完整compile对Eager的XYZ差可达5.84mm、旧Sidecar FFN在两fixture对Eager精确；这与PlaceSphere5mm阈值同量级，不能先验排除数值/闭环放大效应，但也不能据此认定是失败根因。若后续做机制归因，需同checkpoint同seed的compile/cache受控消融，并匹配初始化/增强/训练预算；本次视频仍保持原正式配置，不为提高成功率更换策略。


## 2026-11-11T08:08:31.981422+00:00：baseline7段已复现并完成视频
7/7原case的success及结束步数都与正式结果完全相同，视频均完整ffmpeg解码通过。目录outputs/analysis/maniskill_push_place_video_20261111/baseline；VIDEOS.md及baseline_timeline.jpg提供索引与初态/中段/末态。

- push_cube Clean seed200000000：600步、机器人与目标接触力始终0，目标位移约.001mm，距目标一直150mm；最后TCP比方块后方约60.97mm，高16.89mm，最后100步实际TCP运动范围仅约2.7×1.7×1.8mm，目标/实到跟踪误差中位1.08mm。是接近/接触停滞案例，不能称推力不足、已推偏或IK跟不上。
- push_cube M seed1200500100：同样600步0接触，最后TCP落后目标约59.42mm，追踪误差末100步中位2.03mm。其物体初始X较远(.692m)，所以近基座关联不是所有失败的唯一解释；该类也出现接触前停滞。
- push_cube成功对照seed200000300：第240步首次接触，26接触控制步、峰值约20.14N，把物体推进51.18mm，266步距目标98.998mm而成功。原任务初距150mm、半径100mm，因此无需精确推到中心。
- place_sphere失败Clean205000101、M1205500000：两者600步均0接触/0抓持，球未抬起，最后距bin XY约121.64/178.00mm。不是已放好因5mm判据被误判；这些具体失败发生在抓取之前。
- place_sphere成功对照205000700/205000000：192/163步，球抬至约116/121mm，再释放并稳定，最终XY误差2.94/3.69mm。

PlaceSphere源_initialize_episode把球X限制world[-.1,-.05]，本200case相对基座平移X为.51511–.56484m；PushCube落入同一范围43case旧1epoch成功21、baseline0。该关联与选例接触困难一致，但不能当几何单独因果；PlaceSphere可抓姿态、任务条件、物体形状、后续搬运/释放仍不同。

暂定诊断：当前直接证据支持检查近物体接近精度及接触阶段切换，低层跟踪在两个推物失败中良好。5mm严格放置判据是任务难点，却不能解释上述两个完全未抓取失败。旧1epoch同seed视频尚在准备，不提前声称它在同case的具体策略机制。


## 2026-11-11T08:19:55.043624+00:00：最终14段录制及诊断结论

14/14 case×model全部录制完成，**成功/失败与终止步数14/14均逐项复现原正式结果**；两模型各2真实fixture动作均与保存的正式加速结果逐元素相同。14原片均ffmpeg全量解码通过，另4段并排对照也全部解码通过，原图/trace/3时点缩略图保留；不是18次新episode。诊断模型/仿真按完成流程已释放，不影响RobotWin。

|Task/seed|baseline2epoch|旧Sidecar1epoch|
|---|---|---|
|push_cube Clean200000000|失败600；0接触|成功127；24接触步|
|push_cube M1200500100|失败600；0接触|成功131；25接触步|
|push_cube Clean200000300|成功266；26接触步|成功99；25接触步|
|place_sphere Clean205000101|失败600；0接触/抓持|失败600；0接触/抓持|
|place_sphere M1205500000|失败600；0接触/抓持|失败600；0接触/抓持|
|place_sphere Clean205000700|成功192；80抓持步|失败600；0接触/抓持|
|place_sphere Clean205000000|成功163；90抓持步|成功409；72抓持步|

两PushCube对照，旧模型首次接触分别62/105步，推进约51/52mm后进入100mm目标半径；baseline在物体后方约6cm停滞，后100步末端跟踪中位误差1.08/2.03mm、实际动作范围只有几毫米。**已复现样本的主要区别是接触启动/阶段推进，而不是接触后的推力或命中精度，也不是明显的低层追踪失败。** 接近阶段的空间适应性是候选机制；其接触前停滞也出现在较远X的M样本，不能认定所有失败仅由近基座几何解释。

PlaceSphere两个共同失败及旧模型独败案例均0抓持，球保持桌面高度，未进入搬运/释放阶段；不能把这些失败归因5mm放置阈值。该阈值仍是真实后期难点，成功对照最终XY误差约2.94–3.79mm并完成释放稳定。基于7个按结果挑选的示例，**不能估计200条全失败的阶段占比**，也不能宣称不存在放置/释放失败。

后续优先级：1）对这7个固定seed测同权重cache/compile的受控对照，必要时捕获完整32步预测尾部，区分数值近似和replan8的接触前停滞交互；这是诊断新实验，未混入当前正式分数。2）按初态X/接触距离对训练窗口做分层Action误差及GT接触阶段覆盖审计，判断是否学到了错误接近点或阶段切换，不直接用多训epoch当修复。3）若论文要归因Sidecar，用匹配初始化/增强/训练预算的消融，当前Midtrain1epoch/PatchWAM与Foundation2epoch/ColorJitter不足以独立归因。当前没有修改训练或正式评测控制策略。

视频索引：[VIDEOS.md](../outputs/analysis/maniskill_push_place_video_20261111/VIDEOS.md)；原始分组统计paired_formal_analysis.json、color_analysis.json；400case初态initial_geometry.json和geometry_tertiles.json；baseline/sidecar1epoch的trace_summary.json供审计。

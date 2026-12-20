# ManiSkill Guide最终41744：L20八任务双域30条速测

2026-11-13T10:14:25.193043+00:00。用户指定outputs/1112-maniskill-2epoch-guide/checkpoint_step_41744.safetensors，并明确每任务Clean和Random各30条、按照之前ManiSkill方案。未找到此最终权重既往评测记录。

## 模型与训练身份

41744是microsteps=20872 optimizer更新=完整2epoch。原配置为midtrain56892初始化、fresh optimizer、完整ManiSkill16K训练、Guide strength.5/uniform_mix.5/ramp1000、PatchWAM.8/GAS均值修复，无此run额外1K预热；unused_clean_warmup1k不参与本次。不能用30k中间模型代替41744。原配置、统计、tokenizer/contract与source不改；prepare复用benchmarks/maniskill/archive_eval.py原有部署投影：80D模型保持，只把20D训练统计取前10D、active slots0:10、front+hand两图画布384×320，缺右腕mask保持。

## 原有标准评测方案

8任务：lift_peg_upright、pick_cube、pick_cuboid、pick_sphere、place_sphere、pull_cube、push_cube、stack_cube。
每任务Clean30＋HardRandom30，共16条件480条。使用之前Baseline/Sidecar1600条的原始plan作为只读来源，逐字段完全一致的子集；Clean取原顺序前30；Hard取D前8＋M前22（既有count30执行round(.25×30)=8），与原25/75目标最接近。不是直接原Hard前30（会偏成D25+M5）。无训练集重叠仍沿用原已验证manifest和case清单；不重做数据验收/专家物理回放。

沿用native pd_ee_pose、base-frame panda_hand_tcp绝对EEF10，32步生成、每8步replan、20Hz/最多600控制步、CFG1/10denoise，DiTcache.99/max3、Sidecar FFN compile；按既有serve_sidecar两native inputs执行Eager/FFN及cache数值验证，不能使用不包含Sidecar的whole-MoT compile。新增Guide实际启用/三tap上tap预测检查，无GT object/EA标签输入策略。与旧ManiSkill模型方案对齐，Piper sync32/RT专家筛seed不搬入此流程。不存视频。

## L20部署和并行

模型完整参数拆分至GPU1主体/GPU5 T5，复用现成Piper split CPU→textGPU路由，不改tensor dtype/模型forward。GPU4/5/6放独立SAPIEN仿真，目标24（每卡最多8），按实时空闲>=1536MiB和每新sim1024MiB/90秒启动预留派发。旧实测仿真约613MiB但不是新任务全生命周期峰值；若无空间等待，不终止其他进程/GPU7或当前Piper服务。

每10条case一个独立batch，失败只按ID补缺失，不把基础设施异常记为策略失败；渲染错误批次不接受其条目，日志保留。统一480个唯一ID聚合，用原aggregate严格校验任务/条件/split/domain/seed。只在完成所有480后报告完整均值，成功率task/domain子集不冒充全套。

新目录：outputs/maniskill_eval/guide2epoch41744_l20_8task30_20261113。status.json区分source检查/模型加载/真实eval；server_manifest/validation/result.json及grounding_validation.json保存模型验证；workers/batch*/run/episodes.jsonl为原生episode；summary.json最终480条。process.json记录父进程身份，sourceSHA在checkpoint.sha256。原共享ManiSkill/Piper/Aloha评估代码及环境均不修改，独立supervisor复用旧archive rollout，结束释放本run自有模型/仿真。

目前已启动CPU模型加载，sourceheader/480原plan子集/guide配置检查通过；真实GPU数值、首条episode/峰值及吞吐仍待实际检查。模型加载不等于正式评测完成。


## 首次加载验收与诊断探针修复

2026-11-13T10:23:34.640592+00:00：初次GPU1主体/GPU5 T5实际加载成功，原数值validation passed，4个真实Inductor kernels；ffn_cached与eager_cached两fixture maxabs均0。cache对比uncached本身非零，属于既有近似缓存，不声明cache逐位无损。随后本run新增Guide探针断言失败：sidecar_fast_runtime.compile_sidecar会将read_refine重置为初始化缓存的_evaluation_eager_read_refine，覆盖后挂的探针，所以calls为空。非模型/Guide/FFN计算失败，无正式episode启动。保留server_manifest/validation原报告及status_attempt1_failed、原代码备份。
修复仅run私有探针：同时挂到已缓存_evaluation_eager_read_refine，验证完成恢复原方法/缓存方法，避免正式rollout累计探针状态。不改Guide、模型或数值阈值。第二次server_manifest_retry2独立，原Inductor缓存复用，真实再加载/探针/仿真仍待验。


## 实际部署与正式启动

2026-11-13T10:32:06.459117+00:00：第二次模型加载成功，GPU1主体/GPU5 T5；修正后的Guide探针采集672次三tap调用、预期上tapgrounding存在性全部通过，检查后已恢复原方法。原serve_sidecar标准FFN数值验证passed，4个Inductor kernels，ffn_cached vs eager_cached两个fixture maxabs0，预热约0.3754s/generate；不把cache对uncached差异称为数值无损。证据server_manifest_retry2/validation/result.json、grounding_validation.json与deployment_acceptance.json。

10:30:49UTC开始本机L20正式仿真，当前实际24路，GPU分布{'4': 8, '5': 8, '6': 8}，继续自动最多24路。当前completed_episodes=0，还在首批环境初始化，不把工作进程存在或模型fixture当episode成功。正式480条/16条件和源清单保持，无视频，Piper模型/4090仿真不动。


2026-11-13 12:06UTC：24sim实际运行（GPU4/5/6各8），241/480原生case完成171成功=70.9544%；Clean87/120=72.5%，Hard84/121=69.4215%，无renderer错误批次。此为未齐任务的部分加权值非8任务最终宏平均；模型/仿真继续推进。supervisor.log的旧首attempt探针异常是保留历史，不是现运行新失败。


## 相同case配对比较（阶段）

2026-11-13T12:46:42.902726+00:00：按新模型当前已完成304条ID逐条匹配旧Sidecar1epoch与Baseline2epoch的完整1600记录，task/condition/split/domain/seed全相同。新Guide41744 188/304=61.8421%，旧Sidecar223/304=73.3553%，Baseline225/304=74.0132%；Clean各152条新61.1842/旧76.3158/Baseline76.3158，Hard各152新62.5/旧70.3947/Baseline71.7105。新模型阶段落后旧11.5132pp、落后Baseline12.1711pp。尚未覆盖stack_cube，也没有全部每条件30齐全；不拿此子集代替最终8任务宏平均。阶段平均从此前70.95变化包含新增较难/较慢case，不是已完成episode分数被回改。

|Task|Matched episodes|Guide41744|Old Sidecar1epoch|Baseline2epoch|
|---|---:|---:|---:|---:|
|lift_peg_upright|47|21.28%|72.34%|57.45%|
|pick_cube|60|85.00%|95.00%|85.00%|
|pick_cuboid|60|80.00%|68.33%|83.33%|
|pick_sphere|60|81.67%|85.00%|81.67%|
|place_sphere|28|17.86%|35.71%|50.00%|
|pull_cube|37|64.86%|59.46%|83.78%|
|push_cube|12|8.33%|66.67%|25.00%|

下降主要已见lift_peg_upright/PlaceSphere/PushCube，PickCuboid则改善。说明不是每任务都降低。尚无针对新Guide模型的失败视频或逐因素反事实，不能据此把退化单独归因Guide；初始化/预算/GAS/增强等训练差异仍保留。下一步完成剩余case后按全480配对统计，再选下降任务分析实际抓取/接触轨迹，不改当前评估。


## 最终完整480条

2026-11-13T14:25:30.105468+00:00：14:18:57UTC正式全部完成，模型/仿真按finally释放。本轮新Guide41744 Clean127/240=52.9167%、Hard121/240=50.4167%，总248/480=51.6667%。独立重新aggregate480唯一case、原始任务/条件/split/domain/seed、与保存summary一致通过；同480case旧Sidecar/Baseline配对结果为{"all": {"episodes": 480, "guide41744": 51.666666666666664, "old_sidecar1epoch": 72.29166666666667, "baseline2epoch": 65.83333333333333}, "Clean": {"episodes": 240, "guide41744": 52.916666666666664, "old_sidecar1epoch": 75.0, "baseline2epoch": 69.58333333333333}, "HardRandom": {"episodes": 240, "guide41744": 50.416666666666664, "old_sidecar1epoch": 69.58333333333333, "baseline2epoch": 62.083333333333336}}。完整本轮8任务成绩，不是全部1600条。初始化/增强/训练预算/GAS/Guide混杂仍在，不能单归Guide。正式前修复探针的旧Traceback保留，非运行中模型失败，未产生策略episode。完整结果summary.json及final_independent_audit.json。

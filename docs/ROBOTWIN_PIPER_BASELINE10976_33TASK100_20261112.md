# Piper Baseline10976：33任务双域完整100条评测

用户2026-11-12指定Piper Baseline最终checkpoint，要求先加载新checkpoint再停旧Guide20k。当前采用先完整CPU加载原权重，成功后才保存/停止旧eval，释放旧GPU3服务，再将新模型完整单卡放置到GPU3；没有先中断旧评测。实际阶段以status.json为准。

源权重：`outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z/retry_attempts/001/runs/2026-11-10_12-06-11/checkpoint_step_10976.safetensors`。
Foundation初始化、2epochs、10976 optimizer步；ColorJitter开启，PatchWAM关闭，原生baseline joint_self_attn、无Sidecar/无Guide。配置/统计/tokenizer原样复制，权重硬链接；部署目录仅此最终权重。

任务取自旧Piper21952完整结果中双域均完成的33任务，66条件×100=6600。旧Sidecar同子集Clean87.7576%、Random86.7879%、综合87.2727%。两个排除任务stack_bowls_three/put_bottles_dustbin是此前专家筛选/初始化阻塞；本次限定33任务子集，不能称完整35任务suite。

评估口径与旧Piper对齐：seed-group0，官方expert-valid sequential seed、RT、成功判据、动作预算不变；Piper/Piper0.6、EEF20→80槽0:10/34:44、三视图384×320、10denoise/sync32/CFG1、Eager+DiTcache.99max3、无视频。训练augmentation不带入eval。为与旧Sidecar保持Eager口径，本次没有另开whole-MoT compile；官方compile是可单独评估的加速设置，而非强制协议。统一fixed_v1修复；旧采集mplib_RRT与当前curobo差异仍保留，seed入口相同但不假定跨版本逐bit同场景。

本地GPU3单卡模型，24独立63900–63923会话；原Piper native2fixture重复/形状/有限值验证通过后反向隧道至4090，远端24worker（每GPU3个slot）按实际空闲6144MiB及180秒启动预留派发；resume只保留错误前完整条目。baseline不与Sidecar动作逐位比较，重复一致仅检查同一权重；不修改共享训练/模型/评估入口。

普通baseline没有relational_sidecar_contract.json：部署副本新增Piper adapter输入契约，只记录由训练dataloader manifest/双臂action map确认的schema，sidecar_enabled=false，不从Sidecar复制tap/token架构字段。不改原checkpoint目录。

切换状态：status.json；模型日志：replica0/server.log；CPU权重成功标记：cpu_checkpoint_loaded.json；验证：replica0/validation.json；GPU交接：gpu_handover_ready.json；正式结果：eval/state.json及summary.json。
旧Guide20k归档：旧run/user_stop_for_piper10976_20261112及本run/old_guide20k_preserved.json；完整条件和partial分开保留，不把用户中断计策略失败。

任务清单：
beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size, click_bell, grab_roller, handover_block, handover_mic, lift_pot, move_can_pot, move_pillbottle_pad, move_playingcard_away, move_stapler_pad, open_laptop, pick_diverse_bottles, pick_dual_bottles, place_a2b_left, place_a2b_right, place_bread_basket, place_burger_fries, place_container_plate, place_dual_shoes, place_empty_cup, place_mouse_pad, place_object_stand, place_phone_stand, place_shoe, press_stapler, shake_bottle, shake_bottle_horizontally, stack_blocks_two, stack_bowls_two, stamp_seal, turn_switch


## 实际切换与首批闭环

2026-11-12 07:18:30UTC新权重CPU加载完成、全部参数CPU确认；之后保存并终止旧Guide20k。旧结果2158条1627成功=75.3939%，Clean1012/1131=89.4783%，Random615/1027=59.8832%；63条件完整（34Clean/29Random），其余为部分条目，不能当完整50任务平均。旧run状态stopped_by_user。

07:19:15UTC新模型GPU3完整放置及2原生fixture重复/有限32×20检查通过，24端口跨机ping通过，4090队列启动。07:23UTC实际21路（GPU1–7各3）推进，首14条14成功（Clean9/9、Random5/5），没有条件跑完100条，初期小样本不作整体性能结论。GPU0当前容量不足，3worker等待容量，不计真实并发。已完成真实模型闭环而非仅进程存活；未启用Sidecar/compile，cache与10步保持旧Piper口径。


2026-11-12 15:05UTC收尾调度修复：原固定GPU0三lane自开始等待显存，beat_block_hammer/grab_roller/move_can_pot Clean未运行。归档scheduling_recovery_20261112后，单run私有piper_dynamic_resume.py读取原state保留完整项，仅未完成项继续attempt编号和native episode/RNG前缀恢复，动态选GPU1–7，不等待GPU0，不改协议。停止旧controller及13个在途sim后重新启动，当前有效episode不从头重跑，不把中断当失败。恢复后50条件完整、16条件在跑，上述3任务已分配GPU5/7/4并启动。模型GPU3和24独立会话不重载。新目标Guide10600评测另放本机L20，不占4090资源。


## 完整结果及独立复核（2026-11-12）

2026-11-12T19:00:57.855887+00:00：全33任务/66条件/6600条全部完成；每条件native终态、退出码、成功数、100唯一accepted seed和恢复来源逐项复核通过。Baseline Clean2958/3300=89.6364%，Random2862/3300=86.7273%，综合5820/6600=88.1818%。旧Sidecar21952同33任务Clean2896/3300=87.7576%，Random2864/3300=86.7879%，综合5760/6600=87.2727%。Baseline综合+0.9091pp（多60条成功），Clean+1.8788pp（多62），Random-0.0606pp（少2）。不能归因Sidecar单因素：Foundation直训+ColorJitter vs混合midtrain初始化+PatchWAM+Sidecar；微调各2epoch但总预算不同。结果final_independent_audit.json/final_sidecar_comparison.json保留完整逐任务表。

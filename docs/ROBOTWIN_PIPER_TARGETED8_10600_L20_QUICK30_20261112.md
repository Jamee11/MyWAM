# Piper Targeted8 Guide10600：本机L20双域30条速测

2026-11-12用户授权，模型与仿真均在当前L20；不替换或停止GPU3上Piper Baseline10976及其4090评测。未找到这个精确10600权重已有RoboTwin评测记录；旧21200有离线/真机部署，不混作10600闭环结果。

checkpoint：outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06/checkpoint_step_10600.safetensors。
此文件为10600 microsteps = 5300 optimizer更新 = targeted8额外5epoch中间点；最终21200才是额外10epoch，不能混用。

从原Piper Sidecar21952 weights-only初始化，8任务2153train数据、fresh optimizer、GAS均值修复、Guide strength.5/mix.5/ramp1000及PatchWAM p.8；无额外2K预热。Guide本次eval完整开启，绝非Sidecar-Off。其余Full10/Eager/cache.99max3/sync32/CFG1/384×320三视图/EEF20→80原统计、不存视频、fixed_v1、官方expert seed筛选/RT/判据/动作预算保持。

按当前Baseline对照的33任务子集，Clean/Randomized每条件30条，共1980。另独立汇总8续训任务（16条件480条）与其余25任务（50条件1500条），不将定向续训效果称为所有任务均改善。排除旧35任务中stack_bowls_three和put_bottles_dustbin，理由与当前Baseline/旧Sidecar的33任务比较一致。

GPU安排：本机L20 GPU1完整模型、64000–64023共24会话；本机GPU2/4/5/6动态仿真，目标16路、按>=6144MiB实时空闲和180秒预留、每卡最多4路。GPU0/3保留原服务，GPU7按用户原要求保留，不停止他人任务。并发只是目标；只报state里实际运行数量。模型实际GPU加载/两native fixture同权重重复一致/Guide三tap和24端口ping通过后才启动仿真。

复用已存在serve_checked与Piper native evaluator；单run私有调度副本新增动态分配及resume读取，不改共享模型/训练/Piper/Aloha默认入口。权重硬链接、config/stats/tokenizer/contract原样复制，SHA后台完整核对。场景/硬件小数值与accepted seeds不保证逐bit同4090；旧采集mplib_RRT/current official curobo与训练初始化/增强/GAS差异继续保留。

目录：outputs/robotwin_eval/piper_targeted8_10600_l20_33tasks30_20261112。启动状态status.json，模型日志replica0/server.log、验证replica0/eager_validation/result.json和grounding_guidance_validation.json，仿真eval/state.json及summary.json；实际运行前不能声称已产出成绩。

8续训任务：click_bell, pick_diverse_bottles, pick_dual_bottles, place_container_plate, place_mouse_pad, shake_bottle, stack_blocks_two, stack_bowls_two

33评估任务：beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size, click_bell, grab_roller, handover_block, handover_mic, lift_pot, move_can_pot, move_pillbottle_pad, move_playingcard_away, move_stapler_pad, open_laptop, pick_diverse_bottles, pick_dual_bottles, place_a2b_left, place_a2b_right, place_bread_basket, place_burger_fries, place_container_plate, place_dual_shoes, place_empty_cup, place_mouse_pad, place_object_stand, place_phone_stand, place_shoe, press_stapler, shake_bottle, shake_bottle_horizontally, stack_blocks_two, stack_bowls_two, stamp_seal, turn_switch


2026-11-12T15:12:57.038922+00:00：原选GPU1空闲30331MiB在新模型CPU/import阶段下降到10382MiB，未停止其他作业；原单卡尝试和日志保留，仅结束本次新监督与模型。复用既有Piper optional PIPER_SPLIT_T5实现在replica1改GPU4主体/GPU2 T5，sourceSHA与权重/Guide/cache/Eager/10步不变；GPU1改供仿真，本机sim候选GPU1/2/5/6，仍按真实6GiB余量派发，GPU4主体不加sim，GPU0/3/7不动。T5卡也仅实际足够容量时放sim；共享资源竞争仍可能变化，模型实际验收待完成，不能承诺16路全放下。新增同时将deployment元数据放入实际replica，供已存在serve_checked读取，不改共享实现。


2026-11-12用户纠正权重，取消10600速测。10600模型repeat/Guide校验已通过，9路sim启动后用户叫停；已停止本实验模型/控制器/9sim，状态stopped_by_user_wrong_checkpoint，原日志与cancelled_for_piper16000_20261112归档保留，不把其数据混入新16000。新权重不属于Guide方案，另见ROBOTWIN_PIPER_SIDECAR16000_L20_QUICK30_20261112.md。

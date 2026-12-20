# Piper21952评测归档与训练配置核对

核对：2026-11-11T08:23:34.427273+00:00。原实验stopped_by_user，不改原结果。

计划35任务×双域×100=7000，完成67/70条件6700条5835成功=87.0896%；Clean2971/3400=87.3824%，Random2864/3300=86.7879%。

33个任务双域均完整：Clean2896/3300=87.7576%，Random2864/3300=86.7879%，总5760/6600=87.2727%。如报告此子集，必须注明33/35及排除stack_bowls_three、put_bottles_dustbin的理由，不能称完整35任务。

配置：midtrain→Piper2epoch，完整Sidecar及PatchWAM(enabled=true)，ColorJitter=false；grounding_guided_read未配置、模型默认false。普通grounding/object-goal辅助头存在，但不等于Grounding Guide读取偏置启用。评估为Piper原生100/条件、三视图/EEF20、Eager+cache.99max3/denoise10/sync32，不存视频，官方expert/RT/成功/预算保持。

|Task|Clean|Randomized|双域平均|
|---|---:|---:|---:|
|beat_block_hammer|58%|68%|63.00%|
|blocks_ranking_rgb|79%|79%|79.00%|
|blocks_ranking_size|70%|61%|65.50%|
|click_bell|100%|100%|100.00%|
|grab_roller|98%|99%|98.50%|
|handover_block|76%|78%|77.00%|
|handover_mic|90%|88%|89.00%|
|lift_pot|59%|83%|71.00%|
|move_can_pot|89%|66%|77.50%|
|move_pillbottle_pad|98%|94%|96.00%|
|move_playingcard_away|95%|96%|95.50%|
|move_stapler_pad|91%|83%|87.00%|
|open_laptop|86%|90%|88.00%|
|pick_diverse_bottles|76%|77%|76.50%|
|pick_dual_bottles|99%|95%|97.00%|
|place_a2b_left|91%|92%|91.50%|
|place_a2b_right|93%|90%|91.50%|
|place_bread_basket|94%|82%|88.00%|
|place_burger_fries|98%|97%|97.50%|
|place_container_plate|99%|99%|99.00%|
|place_dual_shoes|91%|76%|83.50%|
|place_empty_cup|83%|84%|83.50%|
|place_mouse_pad|92%|79%|85.50%|
|place_object_stand|95%|88%|91.50%|
|place_phone_stand|86%|86%|86.00%|
|place_shoe|93%|96%|94.50%|
|press_stapler|97%|93%|95.00%|
|put_bottles_dustbin|75%|未完成|—|
|shake_bottle|96%|98%|97.00%|
|shake_bottle_horizontally|99%|99%|99.00%|
|stack_blocks_two|97%|94%|95.50%|
|stack_bowls_three|未完成|未完成|—|
|stack_bowls_two|89%|93%|91.00%|
|stamp_seal|79%|81%|80.00%|
|turn_switch|60%|80%|70.00%|

未完成：stack_bowls_three Clean8/10及Randomized45/63，仅部分诊断，不并入6700；专家规划target_pose反复None导致筛seed极慢。put_bottles_dustbin Randomized为066_vinegar初始化不稳定，20次启动失败、0有效模型rollout，不当策略0%。用户于11月5日要求停止，未自动续测。

依据：原eval/summary.json、state.json、user_stop_20261105T074759Z归档；checkpoint旁config.yaml。论文需区分Piper35任务与Aloha50任务，不能直接横比。

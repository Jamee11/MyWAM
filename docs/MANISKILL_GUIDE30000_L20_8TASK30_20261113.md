# ManiSkill Guide30000中间点：L20八任务双域30条速测

2026-11-13T14:31:06.787007+00:00：用户要求接着测试新Guide模型30k checkpoint，精确source outputs/1112-maniskill-2epoch-guide/checkpoint_step_30000.safetensors。30000micro=15000optimizer，约1.4373epoch，非30k参数更新或完整2epoch。

完全复用上一41744速测的plan.json字节，8任务各Clean30/HardRandom30共480。相同heldout case ID、seed、env/reset kwargs、指令与max600step；Hard为8D22M，旧count30 round规则保持，无训练数据验收重跑。两图384×320/单臂base TCP10/80模型active first10/min-max原统计、generate32/replan8、20Hz、CFG1/10denoise、DiT cache .99/max3、Sidecar FFN compile、Guide .5/mix.5、完整Sidecar，不存视频。新权重config/stats/tokenizer由原archive prepare函数投影，不混另一个unused Clean预热权重。

GPU安排与41744相同：L20GPU1主体/GPU5 T5，GPU4/5/6实际余量派发最多24sim（每卡8）；每新sim1024MiB/90秒预留、>=1536MiB空闲，不动Piper与GPU7。旧41744模型和sim已在完整480完成后正常释放，非中断。新输出独立guide2epoch30000_l20_8task30_20261113，首次诊断探针覆盖问题已在41744修复并验证通过，本次复用修正代码，不重引入首attempt失败；Guide探针结束恢复原函数避免正式评测累积。

复用41744 Inductor缓存目录只加快编译，新30k仍做自己的2native输入Eager/FFN/cache数值检查和实际Guide检查，不复用41744动作/成功率作为验收。status.json区分checking/loading/evaluation_running，实际首episode/模型GPU验收前不报已产出成功率。

对照：41744同480完整结果248/480=51.6667%，Clean52.9167/Hard50.4167；同case旧Sidecar1epoch72.2917%、Baseline2epoch65.8333%。最后30k完成后按同480重新配对比较，区分中间点好坏与Guide单因素因果；初始化/增强/GAS/训练预算混杂仍保持。

状态/结果：status.json、server.log、server_manifest/validation/result.json、grounding_validation.json、workers/batch*/run/episodes.jsonl、summary.json。源SHA写checkpoint.sha256；现已启动加载，formal尚待。共享模型/训练与ManiSkill/Piper默认入口不改。


## 实际启动

2026-11-13T14:39:20.055187+00:00：30000权重SHA与源SHA256SUMS一致；GPU1主体/GPU5 T5真实加载、Guide三tap及FFN数值检查passed，FFNcached对Eagercached两fixture maxabs=[0.0, 0.0]。14:38:59UTC正式L20仿真开始派发，当前8路，按余量最多24；首条episode尚未产出，不报成功率。8步执行方案继续作为同历史对照，同时用户质疑后新增独立同480case exec32队列，见MANISKILL_EXEC8_VS_EXEC32_PROTOCOL_AUDIT_20261113.md；这不是把所有ManiSkill评测改成32或覆盖旧结果。


## 用户要求缩成3任务诊断

2026-11-13T14:45:46.200845+00:00：仅pick_cube、push_cube、lift_peg_upright，每任务Clean30/Hard30，每个执行方案180，共360条；不是两组各480。停止原480 dispatcher与24sim，归档其status_before_reduction/原worker日志，源模型1427723保留，已完成选中case1条保留且只按ID补未完成。新exec8_diag3队列接管原GPU1/T5GPU5模型、同policy会话，不重载权重；后续结束正常释放自有模型，exec32同180case自动续上。32原480plan保存在plan_full480_before_reduction.json，未覆盖原已有结果。

当前exec8实际9worker初始化、preserved1；32 watcher首次启动早于新前序status创建而退出，已保留错误记录并在status实际存在后重新启动，没有静默等待死进程。task/cond/seed/EEF/Guide/cache/FFN/native600预算保持，唯受控差异仍为执行8或32。报告结果应称3任务诊断，不能称8任务综合成绩。

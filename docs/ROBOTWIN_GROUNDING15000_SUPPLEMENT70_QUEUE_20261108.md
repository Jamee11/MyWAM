# Grounding15000：Baseline15000速测之后接续完整100条

2026-11-08T11:35:19.786035+00:00 用户明确要求将此前最高30条速测的Grounding15000挂在当前测试之后，补70条看完整平均。原速测100条件×30条，2309/3000=76.9667%（Clean1349/1500=89.9333%，Randomized960/1500=64%），全部原始日志/退出码/accepted seeds及无渲染错误已复核，prefix30_preparation_audit.json与不可变state快照保留。

权重：outputs/1106-grounding-guide-sidecar/checkpoint_step_15000.safetensors，24862363126 bytes，SHA43ed631218dca24b3e311ed2412d3a5d03f7a44fbcb2df06d2357d0ef177b8f9。原Guide strength.5/uniform_mix.5、Full Sidecar三tap、denoise10/Eager/cache.99max3/sync32/384×320/EEF20/本ckpt归一化不变，官方expert/RT/success/动作预算保持，无视频。

## 等待与自动接续

独立输出：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/grounding_guided15000_supp70_after_baseline15000_20261108。队列PID520485已运行，等待baseline_aug15000_full10_all50_30ep_20261108全部100条件速测完成并原始结果核验。只退休该已完成Baseline15000的两个自有serve_single服务（PID身份/命令核对），不停止Grounding21480补测/修复重测、其他视频诊断或训练。随后使用腾出的L20 GPU6/2各一份完整模型，63200–63215/63220–63235共32独立session，GPU位置不改模型数学；重复/跨副本及与历史15000 canonical fixture逐元素动作一致、Guide三tap强度与前序grounding、两端实际wire检查后自动4090动态并行启动。现在只是等待，不提前占GPU。

## 条数与场景修复口径

98个不受已知非零桌面偏移累积问题影响的条件：保留原30，从各自最后有效seed+1补70，实际accepted seeds与原30零交集；每条日志/RNG恢复，失败仅续未完成部分，语言池保持70。

put_bottles_dustbin/demo_randomized和dump_bin_bigbin/demo_randomized：旧30保留归档但不混入新综合，使用clutter_bounds_fixed_v1从官方100000重新做独立native100，避免新70拼旧30的场景版本差异。所有新worker显式使用fixed_v1，随机化参数/专家/稳定阈值/预算/成功判据不变。

因此新增98×70+2×100=7060条，最终保留2940条旧结果＋7060条新结果＝10000条，共100个完整100条条件。历史30+70语言池/RNG边界仍不等同一次连续native100；只能如实称接续100条，不能宣称逐指令完全配对。两条件场景版本修复可能改变总体均值，需分开报告旧速测与修复后差异。

## 准备验收

plan/experiment/queue_contract/run_native/report复用现有已验证补70实现，仅增加两项replacement100分支。prepare测试通过：100条件唯一、98/2分组、7060新增/2940保留、10000最终分母、所有接续seed零交集、重复seed拒绝、真实native函数CPU假环境70/100分支均完成指定条数。未将CPU假环境的成功率当模型SR。

状态见launch_status.json；plan.json与preparation_test.json描述待运行内容；启动后state.json/comparison.json，全部完成后final_independent_audit.json重新核验每条件真实数量、seed唯一性/原30来源与resume字节证明/renderer错误。当前无新增SR。


### 2026-11-08T18:32:08.964963+00:00：Baseline15000最终速测完成，Guide15000补测已自动接续

Baseline15000于18:17 UTC完成100条件3000条并独立原始验收passed：Clean1335/1500=89%，Randomized935/1500=62.3333%，综合2270/3000=75.6667%。原Grounding15000速测2309/3000=76.9667%，差39条/+1.30pp；两Randomized场景版本差异和历史指令/seed非严格配对边界保留，不能单独归因Guide结构。

等待队列已于18:23:59 UTC按授权自动接续Grounding15000：两服务/canonical/Guided三tap/32会话与wire验收后，4090 scheduler1596133、report1596134运行；18:31为28running/72queued，活动已有真实rollout，尚无完成70条的整条件。新总7060，保留2940，目标10000；两个受影响Randomized独立100。

Grounding21480修复bigbin已通过attempt5有效尾部恢复：保留98条，新增2条，最终68/100、exit0、无renderer错误、来源证明通过，18:07完成。dustbin仍运行46/76=60.5263%，剩24条。结合其他98条件7409/9800，当前正式完成99条件7477/9900=75.5253%，不是全套最终100条件。新的watcher1590134协调原controller退出后将自动写最终合并报告。


### 2026-11-09T02:24:19.279939+00:00：进度与修复重测回退的正式更正；已启用实时renderer中止

Grounding15000补齐100：74完成/25运行/1queued，完整7400条5828成功=78.7568%；Clean3696/4100=90.1463%，Randomized2132/3300=64.6061%。同74条件原30为79.5045%，差-0.7477pp；是子集，不替代全100条件原76.9667%。Baseline15000完整结果仍2270/3000=75.6667%，未改。

Grounding21480 bigbin修复100验收68/100保持。dustbin此前报76等是未验收原始日志计数，不能继续当有效进度：attempt2第一条OIDN OOM在2026-11-08 11:10:57，read_prefix仅16条有效；attempt3第一条OIDN OOM在19:58:49，仅22条有效；attempt4第一条OIDN OOM在2026-11-09 02:14:22，仅24条有效（15成功）。这些都是渲染错误后继续生成的未验收结果，严格丢弃错误之后记录，不能混入正式SR或宣称76条已有效。有效前缀及Python RNG/来源字节链均保留，不回滚已验收bigbin或其他98条件。

原因之一是原私有corrected100/补尾恢复仅在child结束后验renderer错误，尽管原大队列scheduler已有实时失败处理，这个独立补尾脚本遗漏，造成重复无效工作。已只停止watcher1590134和已知renderer失效dustbin子进程2195548，保留所有日志。watcher统一使用native_episode_resume.ERRORS，每3秒读日志尾部，首次renderer错误立即TERM、15s后必要时KILL；保留20min无进度重试；CPU提取真实监控AST注入OIDN验证通过（没有向真实进程发测试信号）。多轮实测OOM后本私有补尾重试门槛从6GiB提高12GiB，等待更充裕RTX显存，不改RT/denoiser/模型/成功判据。新watcher2226154，当前waiting_gpu、保留24、剩76；其余Guide15000并行不中断。后续状态查询必须用read_prefix而非裸Success rate最后一行报告这项进度。

因此21480当前仅99条件已正式完整，7477/9900=75.5253%，最后一条件尚未完成；旧8–11小时ETA已不适用。尚待解决：足够显存下完成最后76条及最终10000合并；不能把基础设施异常记为模型失败。证据corrected100/jobs/demo_randomized/put_bottles_dustbin各attempt、tail_recovery_status.json和failfast_monitor_cpu_test.json。


2026-11-09T04:04:25.736639+00:00：88/100条件补齐100条，6828/8800=77.5909%；Clean4133/4600=89.8478%，Randomized2695/4200=64.1667%。同88条件原30为78.3712%，变化-0.7803pp。12路运行、0queued，活动有效新增547条；已完成新增6190＋活动547＝6737/7060，尚余323条（阶段记录待整条件验收，不当最终SR）。日志均推进，最后10000最终平均仍待尾部完成。


2026-11-09T07:12:35.064484+00:00：99/100条件完整，7568/9900=76.4444%；Clean4447/5000=88.94%，Randomized3121/4900=63.6939%。同99条件原30为77.1380%，差-0.6936pp。仅剩put_bottles_dustbin Randomized，read_prefix确认86/100有效、61成功，无新renderer错误；尚余14条。新增6960整组＋86活动＝7046/7060，最终10000尚未全部验收。


## 2026-11-09T08:46:13.502536+00:00：Grounding15000完整补测最终完成

2026-11-09 08:40:58 UTC，100/100条件、10000/10000条，final_independent_audit passed；真实native前缀/尾部、RNG恢复来源、100唯一seed及renderer错误核验通过。Clean4447/5000=88.94%，Randomized3190/5000=63.80%，总7637/10000=76.37%。原30条2309/3000=76.9667%，变化-0.5967pp（Clean-0.9933、Randomized-0.20pp）。98条件原30+70，dustbin/bigbin Randomized各独立修复版100，不能把全部变化只归因样本扩大或宣称一次连续native100逐输入相同。结果文件comparison.json/final_independent_audit.json归档，未替换旧30成绩。

08:44 UTC并行Baseline10000补测22running/78queued，已新增432条有效记录，尚无整条件完成70，不报全套SR；实时renderer失效中止和有效前缀恢复保持。Grounding21480最后修复dustbin read_prefix85/100、49成功，无新renderer错误，剩15条；bigbin已验收68/100，其余98条件保持，仍待完整100条件收尾。

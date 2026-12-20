# Baseline+Aug10000：立即并行标准Full10速测

2026-11-07用户明确将排队baseline15000替换为10000，现在就测，尽量用满4090。旧15000 queue433573已核对PID/start_ticks/命令后TERM，状态cancelled_by_user，未生成state/rollout，原计划文档保留但不再自动启动。

指定权重outputs/1106-baseline+aug/checkpoint_step_10000.safetensors；24813767464bytes，SHA4b0b21fc5f05462957be708eda7d0067d5ecd9729c07a8a8e4480cea03758387，transfer/step10000/status.json及verification.json已verified、15文件；本包该步未附complete.json，不伪造marker，不要求不存在文件，按已验完整SHA/结构使用。只加载10000，不因同目录有15000/21480而误选。

10000optimizer=20000micro，global batch256、原GAS实现、Foundation baseline+PatchWAM增强、无Sidecar。按本run21480=10epoch估算约4.66epoch；用户意图向官方训练量靠近，但只按step数字不能声称官方训练预算已完全匹配，仍需核对官方batch/数据/LR/增强/GAS。

## 协议与比较

相同标准Full10：50任务×Clean/Randomized×30=3000，denoise10、sync32、CFG1、Eager、DiTcache .99/max3、384×320三视图、此run原始EEF20归一化/80D映射、官方专家筛seed/RT/成功/动作预算、chunk通信与中间采集优化、不保存视频。完整原版OpenWAM，无Sidecar或reset干预。

输出outputs/robotwin_eval/baseline_aug10000_full10_all50_30ep_20261107。当前Grounding21480已有99条件，仅剩一路，保持其模型和sim；只释放已完整结束baseline21480两份闲置服务397687/397688，结果保持。新两副本0主体/6T5和2主体/4T5，32独立会话62800–62815/62820–62835交错，启动前两端bind可用。

内存盘499GiB占用、仅5.2GiB空余，不删除历史缓存；本次在独立checkpoint目录硬链接完整10000权重，读取SHA核对及原小型config/stats/tokenizer保持，不占额外24GB内存盘。加载到GPU仍为完整权重，无量化或CPU推理。

复用已完成baseline21480部署路径，固定两fixture重复/跨副本新canonical一致、模型eval且无Sidecar/实际10步cache开启，两端32端口readiness身份及首末4个会话动作wire验证通过后才派发。4090动态6GiB起步、32调度线程按显存尽量并行，旧Grounding最后一路不暂停。planner初始化错误监视/渲染错误重试保持；32容量不当32实际并发。

状态launch_status.json/launch.log，正式state.json/comparison.json。结果按相同已完成任务范围对比baseline21480及Grounding15000/21480，历史语言/seed非严格逐条配对、训练预算/预热/GAS限制保留。当前仅已启动加载，无正式SR。

下一步确认两模型真实GPU/wire/4090 action推进，再汇报整体Clean/Randomized及逐任务。baseline15000不再排队；原10000source不修改。


2026-11-07T09:51:08.490555+00:00：实际部署成功，两副本PID441012（主体0/T5 6）、PID441013（主体2/T5 4）；完整10000权重SHA复核通过，模型无Sidecar、eval、10step/cache开启，固定两fixture重复/跨副本新canonical一致，两端32端口身份与4个真实Full10 wire动作对照通过。4090 controller3573059，21路新仿真覆盖GPU0–7，初始化中，按余量继续派发。baseline15000旧接续已取消，当前Grounding21480最后一路保留。共享盘硬链接权重加载阶段有读取等待，已完成加载，不误报为推理速度或失败；未增额外24GB内存盘缓存/未删旧数据。当前尚无完整rollout/SR。证据launch_status.json、launch.log及replica*/eager_validation/result.json。


2026-11-07 15:36 UTC：baseline10000完整87/100条件2610条，1958成功=75.0192%；Clean1261/1410=89.4326%、Randomized697/1200=58.0833%。同87条件baseline21480为78.0460%（89.7872/64.25）、Grounding15000为79.3870%（90.9220/65.8333）、Grounding21480为78.6973%（90.2837/65.0833）。10000较baseline最终阶段综合-3.0268pp、Clean-0.3546pp、Randomized-6.1667pp，当前较短训练的差距主要在Randomized。13路均已启动、0queued/failed，另229条活跃批次尚未整组验收。不能把阶段75.02与全套75.67直接比较；训练量/GAS/指令非严格配对限制保持，待全套结果再判。


2026-11-08 07:18 UTC：baseline10000与Grounding10000均全部100条件3000条完成并独立原生日志审计通过。baseline10000：1323/1500 Clean88.20%、833/1500 Randomized55.5333%、2156/3000综合71.8667%；Grounding10000：1268/1500 Clean84.5333%、846/1500 Randomized56.40%、2114/3000综合70.4667%。同joint10000步Grounding综合-1.40pp，Clean-3.6667pp、Randomized+0.8667pp；不能据此把结构作用单独归因，Grounding预热/旧GAS/历史语言与有效seed非严格配对仍存在。新Grounding21480补70已于00:22 UTC接续，65/100条件4550新增条完整，合并同65条件6500条4976成功76.5538%；同条件原30为77.0769%，差-0.5231pp，非全套最终。24路活动，11queued，活动批次另632条，不混入完整100条平均。下一步继续补齐并汇总完整10000。

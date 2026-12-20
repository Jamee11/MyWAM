# Grounding-guided10000：与baseline10000并行的标准Full10速测

2026-11-07用户要求已有Grounding1w checkpoint也立即部署、利用4090空闲评估，保留baseline10000收尾。

指定权重outputs/1106-grounding-guide-sidecar/checkpoint_step_10000.safetensors，24862363126bytes，SHAb2cda94d0d2190d193aa70735a5d13899b290b9d11f50ced43a62c5f6e6d5da3。transfer/step10000已verified/16项；原始complete marker缺失已记录，不伪造marker，按完整SHA/结构核验。10000optimizer=20000micro，joint中间模型，另有此前2000optimizer Sidecar预热；与baseline10000相同joint更新数不等于总训练完全匹配，原GAS实现边界保留。

输出outputs/robotwin_eval/grounding_guided10000_full10_all50_30ep_20261107。50任务×Clean/Randomized×30=3000条。完整Guided Sidecar强度0.5、uniform_mix0.5；标准Full10=denoise10/sync32/CFG1/Eager/DiTcache .99max3/384×320/此run EEF20归一化与80D映射/官方专家筛seed、RT、预算与成功判据/原chunk通信与中间采集优化/不录像。不做reset/off，不使用旧权重动作参考强求新权重一致。

只退休已完成Grounding21480两闲置服务413234/413235，结果保持；baseline10000当前89条件/11路保留。部署两副本：主体GPU7/T5 GPU0、主体GPU1/T5 GPU7。按当前GPU3近满而GPU7大空余做容量放置，同一GPU7供一份主模型和另一份T5，模型数学/精度/参数不变；部署检查及新canonical跨副本实测通过后才称可用。32端口62900–62915/62920–62935交错分配，启动前两端bind通过。

内存盘不足，不删除旧缓存；独立checkpoint目录硬链接指定10000，完整SHA重读核对，复制原config/stats/contract/tokenizer，无新下载，无量化/CPU推理。两真实输入各重复2次/跨副本动作、Guided Read真实三tap0.5及前序grounding、两端全部端口身份及4个会话真实32×20动作wire对照通过后派发4090。

4090动态6GiB空余起步、最多32会话线程，按实际余量尽量并行，baseline收尾不中断。planner初始化及renderer基础设施失败沿用既有重试、不混进模型失败。32容量不当实际sim数量。

状态launch_status.json、launch.log、model_processes.json；结果state.json/comparison.json。新增same_conditions_baseline10000_comparison，只对共同完整条件比较，baseline未完成的条件不凑成全套。另与Grounding15000/21480及baseline21480同任务比较；历史语言RNG/接受seed非严格配对、预热及GAS差异保持。

当前处于权重校验/加载，不报告正式SR。后续确认真实action推进，再观察10000→15000→21480的变化以及同joint更新数相对baseline效果，不将阶段子集对全套直接排名。


2026-11-07T15:51:27.333359+00:00：两份Grounding10000实际加载和验收通过，PID456652主体7/T5 0、PID456653主体1/T5 7；模型完整Sidecar/Guided0.5mix0.5，三个tap每个16次真实调用、前序grounding状态正确，两fixture重复与跨副本动作一致。两端32端口身份、4个首末会话真实32×20动作wire对照通过。4090 controller3997742，13路新仿真初始化；baseline10000当前92完成/8运行保留。共享GPU7的放置已在这些固定输入范围数值验收，不外推全闭环逐位一致。尚无Grounding10000正式SR，后续随余量增加并发。


2026-11-08 07:18 UTC：baseline10000与Grounding10000均全部100条件3000条完成并独立原生日志审计通过。baseline10000：1323/1500 Clean88.20%、833/1500 Randomized55.5333%、2156/3000综合71.8667%；Grounding10000：1268/1500 Clean84.5333%、846/1500 Randomized56.40%、2114/3000综合70.4667%。同joint10000步Grounding综合-1.40pp，Clean-3.6667pp、Randomized+0.8667pp；不能据此把结构作用单独归因，Grounding预热/旧GAS/历史语言与有效seed非严格配对仍存在。新Grounding21480补70已于00:22 UTC接续，65/100条件4550新增条完整，合并同65条件6500条4976成功76.5538%；同条件原30为77.0769%，差-0.5231pp，非全套最终。24路活动，11queued，活动批次另632条，不混入完整100条平均。下一步继续补齐并汇总完整10000。

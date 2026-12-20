# Grounding-guided最终21480：标准Full10完整50任务速测

2026-11-07用户先要求都测完后接最终checkpoint，随后明确有收尾也可以并行启动。本轮立即启动，不等待baseline最后两条件，保留其正常评估。

checkpoint：outputs/1106-grounding-guide-sidecar/checkpoint_step_21480.safetensors，24862363126 bytes，SHA815a49bb92c23e9e7f7ae558e89a2ab9fddf8edc52944fad5e52098db326a8ba；transfer/step21480已verified、原训练已完成。21480optimizer=42960micro、joint10epoch最终，另有此前2000optimizer Sidecar预热。与当前baseline+aug21480同属原GAS训练，不是后续GAS修复实验。

原关键模型实现与导出provenance比对继承已通过15000包结果；共享config/stats/tokenizer/contract不因checkpoint改变而替换其他实验配套。只stage指定最终21480及marker，不会误选同目录15000。完整SHA与RAM读回SHA再核验，无下载。

## 协议

完整50任务×Clean/Randomized×各30=3000。完整Grounding-guided Sidecar，strength0.5/mix0.5，非reset/off实验。标准Full10：denoise10/sync32/CFG1、Eager、DiTcache .99/max3、384×320三视图、EEF20→80、此run原始归一化、官方expert筛seed/RT/预算/成功判据、chunk通信/中间采集优化、不存视频。历史语言RNG/接受seed不逐episode强制配对的边界保持。

## 并行部署

独立目录outputs/robotwin_eval/grounding_guided21480_full10_all50_30ep_20261107。只退休已完整结束PlanReset闲置服务328135（结果保留），baseline两服务不动。两份新副本：replica0主体GPU2/T5 GPU3，端口62600–62615；replica1主体GPU1/T5 GPU0，62620–62635。与baseline部分GPU共用可用容量，启动实际验收不改变模型数学；新旧服务隔离端口/状态。两端所有新端口启动前bind通过。

同15000成熟启动路径：两原生fixture重复及跨副本完全一致、真实guided read每tap强度0.5/前序grounding状态正确、两端32portreadiness身份及4个首末会话真实32×20动作wire核验后才派发4090。没有用旧checkpoint动作要求新权重一致。

4090最多32独立会话线程、6GiB空余起步，按实时余量尽量并行；既有baseline最后两条件不暂停，其后显存释放自动接更多任务。32是容量不是实际并行声明。planner初始化异常复用既有监视重试，正常失败仍计SR。

状态launch_status.json/launch.log/model_processes.json；结果state.json/comparison.json。新报告加入同完成条件的grounded15000和baseline_aug21480比较。当前启动stage加载中，不报正式SR。

## 启动时已知成绩

Grounding15000完整3000：Clean89.9333%、Randomized64.00%、综合76.9667%，已审计（前baseline接续时）。baseline21480仍98条件2940条，2238成功76.1224%，不能直接对完整15000；剩dustbin Clean22/30、cabinet Randomized28/30。

后续比较最终Grounding与最终baseline的完整双域及逐任务结果；Grounding含额外预热、训练有效步/GAS/历史语言不同等限制不抹去。若需结构因果，进一步固定语言/seed与训练预算，不据单次小差异下确定结论。


2026-11-07T03:33:59.158329+00:00：两份最终Grounding21480实际部署通过，PID413234主体2/T5 3、PID413235主体1/T5 0；完整源/缓存权重SHA一致，guided read0.5/mix0.5、Full10、两fixture重复和跨副本动作一致。两端32端口身份及4个首末会话真实动作wire验证通过（launch.log）。4090 controller3129026，当前20路新仿真初始化，32容量按余量扩展，baseline最后两路未停止。实际完整rollout/SR待，不把端口/进程当成绩。


2026-11-07T03:36:24.707832+00:00：真实闭环确认：20路客户端健康、19路已执行模型action，首批2条rollout完成且成功，不将2条当正式成功率。模型/仿真均已越过初始化，后续按显存派发。


2026-11-07 09:53 UTC：最终Grounding21480全部100条件3000条结束，2288成功=76.2667%；Clean1339/1500=89.2667%、Randomized949/1500=63.2667%。中间15000为76.9667%（89.9333/64），最终综合-0.70pp；同训练baseline21480为75.6667%，最终Grounding+0.60pp。此为原调度逐条件验收汇总，独立全套终审尚待。baseline10000新实验当前27路、20路已action、完成首2条均成功，尚无完整30条条件，不报告正式SR。

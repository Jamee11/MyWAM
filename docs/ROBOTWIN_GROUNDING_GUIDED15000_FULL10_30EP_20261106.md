# Grounding-guided Sidecar15000：标准Full10完整50任务速测

2026-11-06用户授权checkpoint_step_15000.safetensors，明确按标准Full10，尽量多并行4090。沿用近期速测口径：50任务×Clean/Randomized×各30条=3000条，非每条件100条。

权重：outputs/1106-grounding-guide-sidecar/checkpoint_step_15000.safetensors，24862363126 bytes，SHA256 43ed631218dca24b3e311ed2412d3a5d03f7a44fbcb2df06d2357d0ef177b8f9。15000是optimizer updates，30000microsteps，另有此前2000optimizer预热；此是中间checkpoint，不是10epoch最终21480。与旧42960（21480optimizer）训练预算不同，不将差异只归因Guided Read。源作业1310504使用原梯度累积实现，不属于GAS平均修复新训练。

## 实现和配置核对

Grounding-guided read enabled，strength0.5、uniform_mix0.5。当前modules/relational_sidecar.py、architectures/dual_system/{relational_sidecar,joint_self_attn,mot_driver}.py与本包provenance逐字节一致。eval模式guidance强度直接0.5，不因优化步未恢复而归零。只用前一tap模型预测grounding，不引入真值EA输入。

导出包deploy.yaml关闭cache仅为参考；本轮明确使用历史统一Full10：完整Sidecar、不安装任何消融hook，denoise10/sync32/CFG1、Eager、DiT cache .99/max3、384×320三视图、原始EEF20→80统一映射/本checkpoint归一化、官方expert筛seed/RT/动作预算/成功判据、不存视频、相同chunk通信和中间RGB采集优化。历史指令RNG及有效seed非强制逐条配对的边界保持。

源包17文件已有transfer/verification.json；本轮RAM复制再次流式核对完整权重SHA与大小，并重读RAM hash，配套config/stats/contract/marker/tokenizer保持本权重原文件。无新下载、不使用旧42960的归一化或权重。两份服务共享一份新权重RAM缓存，避免重复24GB存储。

## 部署

输出outputs/robotwin_eval/grounding_guided15000_full10_all50_30ep_20261106。只退休已完成AllReset和Sidecar-Off的闲置模型275015/63734，成绩全部保留；PlanReset最后一个条件和其他作业不动。

两份L20模型：replica0主体GPU0/T5 GPU6（端口62400–62415），replica1主体GPU2/T5 GPU4（62420–62435）。32独立会话交错分配到两个模型；模型predict串行锁和每会话action deque隔离。两端所有新端口启动前实际bind通过，服务后逐端口readiness身份核验，首末会话真实Full10 chunk动作与新权重参考一致才派发4090。

每副本先对两真实fixture各重复2次生成，首次完成副本创建本新checkpoint共享canonical，其他副本逐元素对照；不要求新权重动作匹配旧权重。临时探针核对每tapGuidance0.5/mix0.5以及tap0无前序grounding、tap1/2确有前序预测。探针检查后移除，不替代正常read/forward。

4090动态6GiB空余启动、32线程/会话容量，按实际显存尽量并行，既有PlanReset不暂停；缺planner异常重试沿用现有修复。不将进程数/manifest当真实rollout成功。

## 状态及后续

launch_status.json、launch.log、model_processes.json；每副本eager_validation/result.json、grounding_guidance_validation.json；正式进度state.json、comparison.json。部署加载中暂不报告SR。

后续先确认两份模型实际加载/固定输入/wire和4090真实action推进，再与旧最佳Full10及原Original21480在相同已完成条件对比；全部3000后判断阶段效果，注意训练量/GAS与训练起点混杂。


2026-11-06T14:58:53.955640+00:00：实际部署成功，两副本PID377789（0/6）和377790（2/4）均Full Sidecar、cache开启、denoise10；固定两输入各重复一致、跨副本新权重canonical逐元素一致。Guided Read strength0.5/mix0.5、每tap各16次调用且tap1/2前序grounding存在，验证通过。两端32端口readiness+4个真实Full10 wire输入动作对照通过（launch.log）。4090 controller2275180，当前22路新仿真初始化，各模型11路，32为容量；尚无完整rollout，不报SR。权重RAM完整SHA复核通过，新归一化/原三视图合同保留，PlanReset最后条件未停。证据两replica的grounding_guidance_validation.json及eager_validation/result.json。


2026-11-06 18:11 UTC：Grounding-guided15000标准Full10当前62/100条件1860条，1454成功=78.1720%；Clean918/1020=90.00%，Randomized536/840=63.8095%。同62条件旧最佳Patch42960 Full10为综合76.5591%、Clean88.2353%、Randomized62.3810%；阶段差+1.6129pp/+1.7647pp/+1.4286pp。两模型live、23路运行、15排队、0终态失败，活动批次另290条尚未整组验收。不能将78.17直接与旧全套76.20比较或据阶段子集判断全套胜出；新15000训练量/旧GAS等混杂继续保留。

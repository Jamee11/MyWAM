# 最佳PatchWAM42960 All-Token-Reset：完整50任务速测

2026-11-06用户明确要求对当前最佳权重测试全部Sidecar token reset。最佳指完整100条综合76.02%的PatchWAM42960 Full10，不是旧Original21480或旧full-backward42960。

checkpoint：outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z/F_patchwam_ramp100/runs/2026-10-27_14-57-15/checkpoint_step_42960.safetensors。
独立输出outputs/robotwin_eval/patchwam42960_alltokensreset_all50_30ep_20261106。50任务×Clean/Randomized×30=3000。

## 干预语义

复用此前19组诊断intervention.py中all_tokens_reset：每个tap（block7/15/23）的read_refine之后、Write之前，执行tokens.clone()，tokens[:,0:15]=0。包含Grounding4、Relation4、Summary1、Plan6，共15个token全部维度置零。不是只在episode起点置零，也不是仅第一次生成置零；每次实际执行各tap都会重置。DiT cache跳过主干forward时tap本身不执行，保持原cache数学。

保留完整Sidecar初始化/Read/Refine/FFN/预测头路径、valid mask和Write，主干视频/语言/proprio/action tokens不重置。Write LayerNorm/MHA bias/gate保持训练值，因此全零token不能被当作零Write残差；不等价Sidecar-Off或Write-Off。

## 评测与部署

完整同权重、denoise10/sync32/CFG1、Eager、DiT cache .99/max3、384×320、官方专家筛seed/RT/动作预算/成功判据、不存视频、中间RGB采集/通信优化同历史。模型无参数更新。历史语言RNG及有效seed集合未强制逐条冻结，不把非配对的小差异当确定机制因果。

服务复用私有serve_modes线程局部scope、整predict锁，各端口独立policy/action deque；客户端对真实predict_once携带sidecar_intervention=all_tokens_reset。已完成的Write-Off闲置模型PID155216按身份退休，其结果/日志保留；其他工作不动。

首份主体L20 GPU0/T5 GPU6，62200–62231共32session；部署前两端32端口实际bind可用。启动先验Full两fixture与本权重旧canonical逐元素一致，再在AllReset模式重复输入验证一致，并逐tap检查Write输入token shape=15/非零元素数0、记录Write残差RMS。随后本机/4090全32端口验证readiness身份，首末端口真实chunk请求动作须匹配AllReset fixture参考后再启动队列。此前Full20端口冲突教训保留，不把manifest或单端口ping当全部服务可用。

4090动态按6GiB空余起步、最多32调度线程，实际并行以state为准；复用缺planner初始化错误重试，不改变专家拒绝seed/策略正常失败判据。0有效rollout的历史启动失败不当模型失败。

## 状态与结果

launch_status.json、state.json、comparison.json。replica0/all_tokens_reset_validation.json、zero_token_write_evidence.json、all_tokens_reset_fixture_actions.json保存实际干预证据；activate.log的ALL_ENDPOINTS_VERIFIED及RESET_ACTION_WIRE_VERIFIED为两端检查。当前模型加载中，未声称已生成正式结果。

## 后续分析

全部完成后对比Full10 76.20%、Refine-Off75.47%、Sidecar-Off75.00%、Write-Off75.1333%、Full20 76.10%的相同任务条件；结合零token下实际Write残差解释，先完成本3000条再决定是否扩样。与旧21480的19组诊断不混用成同权重因果结论。


2026-11-06T02:23:27.531972+00:00：部署与真实wire验收通过，模型PID275015（GPU0/T5 GPU6），32本地端口和32远端端口readiness/chunk协议核验通过；两端首末端口AllReset动作匹配同输入参考。两fixture实际Write前全部15token为0，三个tap共48次记录全部通过；Write输出−输入特征RMS约0.002029–0.002899（hidden特征单位，非动作毫米），实证全零token仍有非零Write残差，不能据此单独推断成功率。重复一致、Full canonical一致。4090 controller1306659，当前21路仿真启动初始化，尚无完整rollout/SR，不把32容量当32实际并行。证据replica0/zero_token_write_evidence.json及activate.log。


2026-11-06T02:26:10.207923+00:00：实际闭环启动复核：21路客户端健康、16路已进入模型动作执行（含Clean/Randomized），camera gate出现FIRST_BUFFERED_ACTION，确认不是仅端口/进程存在。当前尚无完整rollout计数；后续按显存释放继续派发，不将首批action推进当完整SR。


2026-11-06 14:46 UTC：All-Token-Reset全部100条件3000条完成且原生日志独立复核通过（exit0、完整30条、30唯一seed、计数一致、无指定renderer错误），2260成功=75.3333%；Clean1330/1500=88.6667%，Randomized930/1500=62.00%。Full10为76.20%（87.8667/64.5333），综合-0.8667pp、Clean+0.80pp、Randomized-2.5333pp。没有整体提升证据；Write-Off75.1333%仅少6条成功，AllReset与Off差异不能据不严格配对的小差值作确定因果。PlanReset另99条件2251/2970=75.7912%，最后cabinet随机域19/30待完成，不混入本最终成绩。证据final_independent_audit.json。

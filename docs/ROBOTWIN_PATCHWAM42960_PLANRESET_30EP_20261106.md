# 最佳PatchWAM42960 Plan-Reset完整50任务速测

2026-11-06用户初始要求AllReset收尾且4090空闲时接续，随后明确现在能部署就先部署、尽量并行；本次立即利用已完成Full20闲置模型资源部署，AllReset不停止。

checkpoint：outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z/F_patchwam_ramp100/runs/2026-10-27_14-57-15/checkpoint_step_42960.safetensors。独立目录outputs/robotwin_eval/patchwam42960_planreset_all50_30ep_20261106。

完整50任务×Clean/Randomized×各30=3000条。仅在每个tap（7/15/23）read_refine之后、Write之前重置tokens[:,9:15]=0，六个Plan token全部维度；Grounding4、Relation4、Summary1共9token保留。复用既有19组诊断的plan_reset，不改训练/权重/共享模型/任务代码。保留Write、Read/Refine/FFN、有效mask，不等价预测头关闭或整Sidecar关闭。

与Full10和AllReset对齐：denoise10、sync32、CFG1、Eager、DiTcache .99/max3、384×320、官方专家筛seed/RT/动作预算/成功判据、通信和chunk中间采集优化、无视频。历史指令RNG及有效seed集合不强制逐episode匹配，避免将小差异当确定因果。

主体L20 GPU2/T5 GPU3；只退休Full20已全部完成服务PID246545（保留成绩），AllReset GPU0/T5 GPU6保持。32独立会话62300–62331部署前两端bind检查可用。部署先验Full canonical匹配，然后PlanReset重复一致、三个tap Write输入Plan6token为零且其余9token确有非零值，保存残差证据，再做两端32端口readiness及首末会话真实wire动作对照。通过才开放4090队列。

4090动态6GiB空余起步、32调度线程，按容量立即并行，新实验与AllReset任务/目录/端口隔离。缺planner异常复用既有重试逻辑。32为会话容量而非保证32实际在跑；现有正式AllReset不暂停。

状态launch_status.json/state.json/comparison.json；验证replica0/plan_reset_validation.json、zero_token_write_evidence.json及activate.log。当前加载中，无新SR。

后续：完整结果按同任务范围比较Full10、AllReset、WriteOff、SidecarOff，再判断Plan信息作用；不把旧21480小样本诊断混成此权重结果。


2026-11-06T07:26:25.928939+00:00：实际部署验收通过，模型PID328135主体GPU2/T5 GPU3；两fixture重复动作/Full canonical一致、48个tap记录均Plan6为0且其他9有非零元素（最少4603元素），Write保留。两端各32端口身份及首末会话真实PlanReset动作匹配通过。4090 controller1690267，当前4路新仿真初始化，AllReset仍18路收尾，不因新实验中断。32为容量，按空余显存继续派发；尚无PlanReset完整rollout成绩，不把进程/端口当SR。


2026-11-06 18:11 UTC：PlanReset调度汇总已全部100条件3000条完成，2260成功=75.3333%；Clean1325/1500=88.3333%、Randomized935/1500=62.3333%。较Full10综合-0.8667pp，Clean+0.4667pp、Randomized-2.20pp。与AllReset总成功数相同但逐任务/两域分布不同；当前仅调度逐条件验收汇总，完整独立终审尚待。

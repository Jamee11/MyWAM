# Clean Piper Sidecar+Guide5705：33任务每条件20条

UTC 2026-11-17T02:56:50.203345+00:00，用户明确尽快利用4090/L20空闲容量，不释放A100上的Pi05、Baseline、Sidecar三类Piper服务，后续可能补测。新权重 outputs/1117-clean-piper-sidecar/checkpoint_step_5705.safetensors，Foundation衍生Clean500warmup后reload联合5epoch/5705optimizer/11410micro，Guide+PatchWAM+GASfix。源TRANSFER_COMPLETE与配套通过，两个完整A100模型GPU2/5、端口30000–30023及30100–30123，原FFN/cache真实fixture检查passed；跨4090反向SSH转发ownership再次验证通过。不重新下载或改变训练模型。

输出 `outputs/robotwin_eval/piper_clean_sidecar5705_33tasks20_a100_20261117`。33任务×Clean/Random各20=1320，任务列表和native seed/RT/fixed_v1/成功预算/EEF20三视图/32执行10去噪/无视频与当前Clean Pi05/新Baseline同口径；不同权重仍按原专家筛选accepted seed，保存真实列表，不伪称逐seed严格配对。使用已跑通Baseline双机private脚本仅换checkpoint/模型ports/GuideFFN元数据，默认Aloha未改。

启动进程：4090 dispatcher3537599；L20 bridge3372466/reporter3372467。当前真实开始4路4090初始化，每3秒最多补2路，按actualfree5632MiB、每GPU4、本实验最多32路，其中L20最多24，优先4090，再L20。用户空闲容量催促不等于立即并发已32，状态以eval30/state.json active_by_host为准。Pi05刚完成1320/1320=53.1818%（Clean74.5455/Random31.8182），其原30额外样本保留；Baseline仍在跑，不中断。

结果live_report.json，全部66条件完成20条后quick20_results.json。所有A100上的三类Piper已部署权重继续保留，实验完成不自动卸载这三组；本次不停止任何Baseline/Pi05模型。模型ready不能冒称闭环完成，暂无本Sidecar成功率。

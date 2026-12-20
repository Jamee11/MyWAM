# Clean Piper Baseline5705：双A100服务、两机仿真、33任务各条件20条

启动UTC 2026-11-17T01:51:45.251864+00:00；用户要求检查剩余容量并尽快利用，且允许慢速全Write-Off异常尾部保存后切下一个。源Clean1988/5epoch5705updates，Foundation baseline+ColorJitter，无Sidecar/Guide/PatchWAM。实际源与训练信息见既有piper_clean_baseline5705_tworeplicas_20261116T225237Z/deployment.json。复用A100 GPU3/4原两服务3494303/3494304，不重新加载；45900–45947独立Policy会话，两个基础端口经4090SSH真实readiness核验通过才派发。

输出 `outputs/robotwin_eval/piper_clean_baseline5705_33tasks20_a100_20261117`；相同33可运行Piper任务，Clean/Randomized各20，共66条件1320；native官方候选100000+专家筛seed、fixed_v1/RT/成功/预算、32exec10denoise/Eagercache.99/3、三真实视图/EEF20、无视频，与当前Pi05Clean20速测协议对齐。accepted seed/指令记录不强行历史逐条相同；旧Pi05部分30取前20的语言pool差异保留。复用本轮已运行双主机原生controller/前缀续跑，未改共享Aloha/Piper实现。

4090优先，L20有空间辅助，每机按空闲5632MiB与4/卡限制，实验最大32同时，L20最多16。实际01:50UTC已4路4090，后续动态增；1.5/6GiB等只是加载调度预算，不影响实验成功判定。baseline reporter实时live_report.json，均匀1320完成后quick20_results.json；当前无成功率，不把模型ready称完成。

当前Pi05Piper仿真继续，未中止。全Write-Off保存2956真实有效条后停止，剩44不填零不当失败；75.7442% vs同样本Full75.9811%，不是完整3000条终分。证据旧run/stopped_tail_20261117/verified_episode_snapshot.json及paired_summary.json；所有旧原生日志保留，后续可从实际未完成前缀恢复。

# Piper Guide1epoch中间10000：33任务双域30条

用户2026-11-14追加：L20部署、4090按旧Sidecar20000补测逐渐释放的空位并行速测。权重outputs/1114-piper-sidecar-guide-1epoch/checkpoint_step_10000.safetensors，来自同run最终10976的中间10000micro=5000optimizer≈0.911epoch，源/目标SHA与配套已验收。

独立run：outputs/robotwin_eval/piper_guide1epoch10000_33tasks30_20261114。复用10976相同33任务/66条件，共1980条；相同Piper、Full Sidecar+Guide .5/mix .5、FFN+cache .99/3、10denoise/32exec、native expert连续候选从100000、RT/成功/预算/fixed_v1不改，不存视频。新64700–64723端口与独立session，动态共享4090实际GPU占用，每卡最多3个RoboTwin sim，按5632MiB余量派发，允许原20000正常收尾。

只释放已完整66条件且audit通过的自有Guide10976闲置模型1595963；结果保留。新10000复用GPU2主体/GPU0 T5（原10976同摆放），PID1748555，自动启动器1748556等待真实fixture与跨机chunk验证。未停止Sidecar20000补70，也不碰GPU7。模型加载/4090首rollout待检查，不能把24slot当作24实际进程。

查看server.log、grounding_validation.json、validation/report.json（实际目录内容）、wire_validation.json、launch.log、eval/state.json。完成后对原生日志重新验收30/唯一acceptedseed与权重一致。


### 首次部署诊断与修复
10000原完整validator拒绝因未使用的FFN无cache对eager无cache fixture0 maxabs.005859375未过allclose；实际评估FFN_cached对eager_cached两个fixture均过，maxabs分别.0078125/0（rtol+atol判据）。保留validation_first_attempt_uncached_mismatch与原server/launch日志，不改原validator或模型数学。仅本run追加actual cached runtime验收：两fixture同原allclose阈值、finite和重复逐元素一致，确认生成compile kernel；cached_runtime_acceptance.json独立记录，原全报告false不覆盖。保持FFN+cache开启，没有降为Eager或放宽阈值。重启模型1750913、启动器1750914，真实cached复验/wire仍待。

第二次加载的cached重复检查遇到返回actions已经是NumPy的适配错误（不涉及模型数值），修正tensor/NumPy双路径；静态检查补回独立验收需要的_init_policy。此前未开始任何正式episode，失败日志分别保留。当前1756805/1756806重新加载；复用同权重第一次真实eager_cached数值作为reference，并在新实际进程重跑两fixture cached精度/shape/finite/exact-repeat与Guide调用验证，原FFN uncached失败报告仍留存，不伪造全报告passed。


### 2026-11-14T16:01:08.639191+00:00：模型和4090正式队列已启动
1756805实际GPU2主体/GPU0 T5已就绪；cached_runtime_acceptance.json passed，两个fixture actual FFN_cached相对先前同权重eager_cached最大差.0078125/0，原atol.005/rtol.01均通过，重复两次逐元素一致，32×20有限。Guide.5/mix.5及全部tap调用检查通过。24跨机端口/32步chunk通过，远端队列1432855存活，当前实际5路（不是24路），共享旧20000补70释放余量。无视频，其他原评估继续；正式结果尚未完成。


### 2026-11-14T20:16:59.041392+00:00：速测完整结束
66条件各30、1980条完整，独立逐条件原生日志/returncode/真实accepted seeds与恢复来源复核通过。总1729/1980=87.3232%，Clean884/990=89.2929%，Random845/990=85.3535%。final_independent_audit.json留存；与同run最终10976的1696/1980=85.6566%相比多33成功、+1.6667pp（native seed序列协议一致但不承诺跨运行accepted逐条完全相同）。保持实际FFN+cache、Guide.5/mix.5、10去噪32执行与no video。

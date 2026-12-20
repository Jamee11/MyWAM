# Foundation＋1K预热→三任务2epoch Sidecar14272评估

2026-11-15T11:54:50.362552+00:00，用户指定权重outputs/1115-foundation+2epoch+maniskill3tasks/checkpoint_step_14272.safetensors，原配套config/norm/tokenizer保持，编号14272micro/7136updates，额外1K Sidecar预热单列。

仅pick_cube、pull_cube、push_cube，Clean/HardRandom各100，共600。最新冻结数据datasets/maniskill_diagnostic_selected70_full1600_20261114原case/seed/scene/语言直接按任务过滤，不重新采集、不按本模型结果筛选。三任务含原套件按结果筛选替换的Hard场景，数量保持原plan，详见下方统计。该1600套件为结果筛选的诊断集，不能称独立无偏官方benchmark；引用必须保留此标签。

过滤统计：{'pick_cube': 5, 'pull_cube': 10, 'push_cube': 9}。原suite1600SHA沿用，同时新600的plan另记evaluation_plan_sha256，三任务条件分别100，独立服务ownership验证，正常rollout无视频。

部署：L20 GPU1完整模型，L20 GPU0/2/3/4弹性16路sim worker，端口27200–27215；不碰GPU7，不影响RoboTwin GPU5/6模型和4090调度。真实空间允许才加worker，1024MiB启动预算/1536MiB可用门槛沿用既有ManiSkill框架。

推理Full Sidecar＋原Guide enabled/strength.5/uniform_mix.5，32步chunk执行、10步去噪、cache.99/3、FFN compile并沿用原真实fixture数值检查，不直接取消cache或Sidecar。仅生成run私有启动副本，加三任务过滤和固定项目root；共享评测/模型/训练源码及数据不修改。旧完整suite作为validation_plan提供真实输入，最终成绩只包含当前600 case，不混验证fixture。

输出outputs/maniskill_eval/foundation_warmup1k_3tasks2epoch14272_selectedsuite_exec32_20261115/run：status.json、server_manifest/validation、workers/batch*/run/episodes.jsonl、summary.json；启动process.json PID2395221。目前已通过600身份/计数与原权重20D→有效10D部署契约检查，启动加载中；GPU真实推理和成功率须以后续实际status/结果为准。

## 2026-11-15T13:37:30.254887+00:00 完整600条完成

实际12:49:37 UTC完成，600唯一case/600原始结果，586成功，综合97.6667%；Clean297/300=99%，Hard289/300=96.3333%。FFN真实fixture验收passed，Sidecar/原Guide保持，32exec/10denoise/cache开启，无视频；模型及worker由本次launcher完成后自动释放。

|Task|Clean|HardRandom|平均|
|---|---:|---:|---:|
|pick_cube|98/100|94/100|96.00%|
|pull_cube|99/100|95/100|97.00%|
|push_cube|100/100|100/100|100.00%|
|综合|297/300|289/300|97.67%|

这是最新outcome-selected诊断suite的三任务结果，不与原全8任务/不同执行步长混合对比。保留600的case身份与SHA，后续比较同样的三任务/seed/控制设置。

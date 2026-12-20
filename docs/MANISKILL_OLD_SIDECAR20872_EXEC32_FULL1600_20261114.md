# 旧Sidecar 1epoch20872：完整32步评估

用户要求把此前8步成绩最好的旧Sidecar权重用完整32步重测。权重：
`outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors`。

独立输出：`outputs/maniskill_eval/sidecar1epoch20872_exec32_l20_8task100_20261114`。

## 保持与变化

该权重是midtrain初始化、PatchWAM、1epoch的Full Sidecar，原配置没有Grounding Guide。保留Guide关闭，未置零token/Write，不换成后来的Guide41744，也不与Baseline同名20872混淆。

旧8步完整1600为1170/1600=73.125%，Clean589/800=73.625%、Hard581/800=72.625%。本轮只把执行窗口8→32，10步去噪、原normalizer/绝对EEF10/80维槽、原双视图与Guide关闭保持；复用现有FFN/cache.99max3，真实两fixture数值/finite/shape验证后发布服务。

plan字节复制已完成Baseline20872 exec32的同1600清单，确认也与旧Sidecar8步有相同1600case IDs；8任务×Clean100/HardRandom100，原600步/20Hz、成功判据/reset、无视频。当前只测共同1600，Baseline额外200 Hard不混进配对。

## 部署

当前各卡空闲不足整模单卡峰值，因此沿用已验证的分卡placement：L20 GPU6主体、GPU1 T5；仿真在GPU3/4/5按余量最多24路，每卡至多8。GPU7及Piper两组模型/4090仿真保持。共享源码与训练不修改，权重只读链接、运行配置独立复制，旧8步结果保留。

后台supervisor1633840已启动，随后模型加载、Sidecar开启/Guide关闭和原有FFN/cache验证，通过后自动派发。当前未有新闭环成绩，启动不能当完成。

产物：status.json、sidecar_validation.json、server_manifest/validation/result.json、workers/batch*/run/episodes.jsonl、summary.json。完成后按同case比较Baseline20872（1587/1600）及Guide41744（1569/1600），同时对照该同checkpoint旧8步1170/1600。分卡/单卡浮点路径、近似cache与训练初始化差异按原协议报告，不先承诺收益。

2026-11-14约08:35UTC实际启动：模型1634183 GPU6主体/GPU1 T5加载成功，Full Sidecar且Guide关闭检查通过；既有两真实fixture FFN_cached对eager_cached maxabs均0，validation passed、selected_strategy ffn。08:33:56开始L20派发，现24路实际sim（3/4/5各8），初始化/首rollout阶段，完整episode0，不报成功率。无supervisor错误，Piper两组继续。

2026-11-14 10:41UTC：1552/1600=97.0%，1525成功=98.2603%；Clean776/790=98.2278%，Hard749/762=98.2940%。剩48条，15worker收尾、无supervisor错误。此时仍为部分完成，不冒充最终成绩；对同checkpoint旧8步73.125%的改善方向明显。

# Grounding、梯度平均修复与学习率下一步分析

记录时间：2026-11-07T08:56:32.995228+00:00。本轮仅分析/记录，无代码、配置、任务提交或运行中作业变更。

用户提供全套30条综合结果：Grounding15000 76.97%、旧最佳PatchWAM42960 76.20%、新无Sidecar Baseline21480 75.67%。本轮未重新汇总rollout或核验评测清单；按已有协议每组3000条，前者约领先23/39条，旧最佳相对baseline约16条。不是显著性或模块因果证明；旧评测指令/有效seed非严格逐条配对，任务内相关性与Clean/Randomized分拆需沿用原审计边界。

已核对保存配置与既有配方审计：42960旧文件按micro编号，相当于21480参数更新；新两组按optimizer编号。Grounding15000是joint15000，之前另有2000预热；旧最佳是同run总21480、内含2000预热。Grounding源joint为预热权重重新加载、新optimizer/scheduler再联合10epoch，而原定GAS修复版基础Sidecar为同run总10epoch。不能把这三组当仅有Grounding开关不同，尤其不能从旧GAS模型成功率推出平均修复会降低性能。

数学判断：GAS平均修复不改变global256、参数更新次数或scheduler计数，不能称batch翻倍/训练速度减半。在全程同一常数缩放、未触发裁剪且epsilon影响小的近似下，AdamW一阶矩/平方根二阶矩的相应尺度抵消，sum梯度2倍不等于学习率2倍。实际BF16、epsilon、随时间变化的裁剪及optimizer历史使其并非完全等价；maxnorm1时旧acc2 sum路径相对均值梯度的有效裁剪门槛约.5，修复后为1，不能简单认定修复减弱更新或必须补偿LR。参考PyTorch AdamW公式：https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW 。

建议以提升成功率为目标：首先评测已导出的Grounding21480与15000对比，识别收益是否维持/过训，优先查看Clean、Randomized与逐任务差异。下一组完整训练优先Grounding+正确GAS，主干/Action峰值LR1e-4、Sidecar5e-5保持，batch32×4×acc2/global256、增强/guide强度等保持。若要隔离GAS修复，复用胜出Grounding的两阶段流程，从Foundation重新以正确GAS做2K预热，再weights-only新optimizer/scheduler进入joint10epoch；不要直接加载旧sum语义2K权重却称纯修复对照。它与旧最佳同run总10epoch预算不同，需明确标注。

LR上调为第二优先级而非修复补偿：若后续需要独立探索，建议1.25倍（主干/Action1.25e-4、Sidecar6.25e-5），其他不变；不直接2倍、不同时加guide强度/EA权重。是否采用应依据早中期同协议闭环表现与action loss、裁剪前norm/裁剪比例、相对参数更新量，不仅看total loss或梯度绝对值。检查点沿用每5000及最终，至少在joint10000/15000比较泛化，不要求全部训练完才判断。

原定基础Sidecar修复版若已运行，保留为对照、不因当前小分差中断；若尚未启动，性能优先时建议将下一训练位用于Grounding修复版，但本轮没有擅自改作业。不能由分析推断当前作业仍排队，本轮未刷新Slurm。GPU数值修复验证与成功率收益仍是两件事。

补充已有裁剪审计证据（本轮从docs/思考与隐患.md核对，未重算）：旧SSH预热2000次更新中1683次norm>1，joint仅1/12695、baseline10/13487，最近1000均无clip。提示GAS修复对预热阶段裁剪与后续初始化的影响值得优先观察，而非先假定联合训练全程更新减半；这些是旧轨迹统计，不等于修复版反事实，不能据此推断修复后SR必升或必降。

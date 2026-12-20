# RoboTwin Aloha近期完整评测汇总（2026-11-06）

本次按已有原始state/comparison及历史已核查快照汇总，范围均为Aloha50任务×Clean/Randomized=100条件。每条件30条共3000，每条件100条共10000；综合为两域等权平均。不是跨实验再平均，部分条件/Piper35/19组10任务诊断/本地baseline10任务子集均不混入。

## 30条速测：从Full-backward32k起

|实验|Checkpoint|Clean|Randomized|综合|
|---|---:|---:|---:|---:|
|Full-backward warmup2K (30 episodes)|32000|89.00%|53.20%|71.10%|
|Full-backward warmup2K|36000|89.33%|51.20%|70.27%|
|Full-backward warmup2K|42960|89.93%|50.07%|70.00%|
|Heads-only from40000|42960|90.07%|50.67%|70.37%|
|PatchWAM C2R ramp100|20000|84.20%|55.33%|69.77%|
|Original Full21480|21480|88.67%|61.00%|74.83%|
|C2R-init joint5epoch|10740|89.13%|61.13%|75.13%|
|XA21480 corrected|21480|89.00%|56.07%|72.53%|
|Refine-Off21480|21480|89.40%|62.00%|75.70%|
|PatchWAM42960 Full10|42960|87.87%|64.53%|76.20%|
|PatchWAM42960 Refine-Off|42960|88.67%|62.27%|75.47%|
|PatchWAM42960 Sidecar-Off|42960|87.73%|62.27%|75.00%|
|PatchWAM42960 Write-Off|42960|88.67%|61.60%|75.13%|
|PatchWAM42960 Full20|42960|88.13%|64.07%|76.10%|

## 完整100条

|实验|Checkpoint|Clean|Randomized|综合|
|---|---:|---:|---:|---:|
|Original Sidecar|32000|87.66%|45.30%|66.48%|
|Full-backward warmup2K (30+70 episodes)|32000|88.02%|52.36%|70.19%|
|Original Full21480|21480|88.78%|61.86%|75.32%|
|PatchWAM42960 Full10|42960|88.02%|64.02%|76.02%|

官方历史发布参考（OpenWAM-C2R，100条）：Clean89.36%、Randomized48.72%、综合69.04%，来源 https://github.com/OpenWAM-Official/OpenWAM/issues/46#issuecomment-6118279946 。这不是本地重新跑的完整50任务baseline。

## 当前结论

最新同PatchWAM42960：Full10 76.20%、Refine-Off75.47%、Sidecar-Off75.00%、Write-Off75.13%、Full20 76.10%。没有消融或20步优于Full10的全套证据；Write-Off与Sidecar-Off只差4条成功，不能据此宣称二者路径引出稳定性能差异。与旧Original21480的Refine-Off75.70%不能混为同权重实验。

Full10完整100条76.02%为当前已完成完整100条最高；Original Full21480为75.32%，新权重综合+0.70pp，Clean-0.76pp、Randomized+2.16pp。各自30→100：76.20→76.02（-0.18pp），74.83→75.32（+0.49pp）。原32k与full-backward32k是不同权重。

## 待补测试与优先级

1. 已提过但未启动：PatchWAM42960 All-Token-Reset，保持Full10/cache/其余协议，仅在read_refine之后、Write之前将全部15个token置零。与完全Sidecar-Off不等价，Write的LN/MHA/bias/gate仍可能产生固定条件残差。若关心该机制，这是下一项直接对应用户问题的补测；当前不自动启动。
2. 若论文需要证明结构收益：本地无Sidecar baseline10740只有10任务×双域的完整100条，缺完整50任务结果；还须核对训练起点/预算，Sidecar-Off不能替代无Sidecar训练对照。
3. 对当前0.1–1pp小差异，优先固定有效seed、指令及配置做成对复核/独立重复，而不是将单次速测差异解释为稳定机制。推理20步当前没有提升证据，默认10步为目前速度/成功率的优先设置。

## 比较边界与归档

30+70接续100条已核对不重复seed，但历史语言RNG/候选指令池与一次性native100并非逐输入完全一致。30条与官方100条仅是参考比较，不是同seed同语言配对。早期32k编译历史及heads-only10个L20/90个4090条件的硬件差异保留。42960为microstep（21480 optimizer更新），Original21480为optimizer步；训练起点与预热计入预算方式也不同，不能仅按step数字判训练等量。

Full20最新原始100条件的native日志/退出码/30唯一seed/无renderer错误独立审计通过；其他历史指标的原验收/范围见各专用文档，不以本次汇总冒充重新运行或重新审计全部历史实验。

当前Piper按用户要求结束，67条件6700条87.09%为部分覆盖结果，不放入Aloha全50任务表。没有未完成Aloha评测排在上述完整结果里。原始路径逐行保存在同名分析目录summary.json及两个CSV中。

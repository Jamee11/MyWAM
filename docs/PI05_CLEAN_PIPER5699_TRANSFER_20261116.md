# π0.5 Clean Piper五轮最终权重回传


## 2026-11-16T15:49:57.456799+00:00：π0.5 Clean Piper5699最终评估包回传
用户指定outputs/1116-pi05-clean-piper。源1341930标准Pi05：Clean1988/35任务/291884窗、5epoch5700更新、最后原生index5699；21:47:39CST保存并标记stage complete，当前ManiSkill接续不动。4×16acc4/global256、FSDP4/BF16、LR570预热2.5e-5 cosine至2.5e-6、EMA.999，无Sidecar/Guide/PatchWAM，仅params/assets，无train_state。
复用已验Pi05导出/硬链接冻结/显式inventory/SFTP .partial续传/源目标SHA/原生CPU恢复。包含完整原生params、Clean专用quantile norm及对应manifest元数据（无训练RGB）、offline tokenizer、训练log/入口/recipe/兼容源码及版本、20维双臂绝对EEF/32步/3真实视图评估合同与load_policy助手。仅新建目标目录，远端hardlink不重复占用12GB；不删原文件/中断当前训练。CPU验收明确20维norm/all mask True，不得复用ManiSkill10维或旧full-Piper统计。尚未宣称回传/GPU或闭环验收完成。

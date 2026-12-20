# π0.5 Clean Piper最终权重回传


## 2026-11-16T15:52:29.971947+00:00：π0.5 Clean Piper最终5699回传
用户指定outputs/1116-pi05-clean-piper。源Slurm1341930标准Pi05官方pi05_base→Piper Clean1988/35任务/291884窗，4×16acc4/global256、FSDP4/BF16、5700更新/5epoch，最终index5699，EMA.999、峰值2.5e-5/570步warmup/cosine到2.5e-6。源stage.complete、最终metadata/params OCDBT完整、train_state不存在；源日志21:47:39 CST保存完成。
源端params/assets硬链接冻结，不重复占用12GB模型块；源清单39文件12,449,390,524bytes，包含原生EMA params/assets、Clean专属norm和来源证明、Clean manifest元数据、离线Paligemma tokenizer、训练log/launch/recipe/preflight、兼容源码快照和环境版本；无训练state/数据RGB/numeric。现SFTP后台3441111支持.partial续传和SHA，完成后CPU原生恢复51数组/3B以上参数、20D双臂state/actions、三相机mask全True/32horizon、Clean norm与tokenizer输入变换核验后发布LATEST_CHECKPOINT.json，尚未宣称回传/CPU验收完成。
同日23:47实查1339462 Sidecar4452/5210；1341926 Piper joint3602/5705；1341930已转Pi05 Clean Mani953/5208；GPU-8A100 1336778仍Priority，预测时间会变化。不改训练、不使用额外GPU、不删现有资产。


## 2026-11-16T16:00:52.987399+00:00：Clean Piper5699评估包完整回传验收
outputs/1116-pi05-clean-piper的39源文件共12,449,390,524bytes全部源/目标SHA256匹配，原生CPU完整恢复51数组/3,353,433,872参数；离线tokenizer、Clean训练manifest/hash专属quantile norm、双臂20D→模型32D、三相机mask全True及输入变换检查通过。LATEST_CHECKPOINT.json完成UTC2026-11-16T16:00:04.836970+00:00（CST11月17日00:00）。最终原生EMA权重5699/params及norm assets齐全，无optimizer/state。SHA256SUMS还覆盖本地README与eval/load_policy.py。GPU推理/闭环效果未测试，CPU恢复不等于闭环验收。
最近CST23:58三组仍更新：1339462 Clean Mani Sidecar4497/5210，后接独立Pi05 Clean Mani2epoch；1341926 Clean Piper joint3651/5705，warmup500已完成；1341930 Pi05 Clean Piper5700已完成、当前Clean Mani约1040/5208。没有更改任何运行训练。

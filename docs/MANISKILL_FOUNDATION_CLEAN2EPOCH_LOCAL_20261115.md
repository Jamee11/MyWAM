

## 2026-11-15T00:44:52.683767+00:00：本地Foundation→ManiSkill Clean2epoch排队预载
用户授权使用空闲GPU4/5并监督6/7，替换此前未更新的本地Piper等待任务（3018433已停止），其他作业不变。新增仅run私有resolved config/snapshot/supervise，未改共享模型或数据。原Foundation154000→新随机Sidecar，不使用midtrain或已预热权重；Clean4000/8任务666699原窗口补齐666880，4×32acc2/global256，2epoch5210updates/10420micro，无额外Sidecar预热，Guide .5/mix.5/ramp1000、PatchWAM开启，ColorJitter关闭，joint及标准LR warmup/cosine、GASmean修复保持。每5000更新完整state/权重、keep1、最终另存权重。
输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/foundation_clean_guide_patchwam_2epochs_20261115T004411Z，配置config/config.yaml；supervisor 3256979，复用原已测CPU handover流程，当前先页缓存再四rank CPU权重/数据/优化器构建。GPU4/5自有显存缓冲留8GiB给通信，6/7不预留；实际空闲四卡≥78000MiB（4/5含自有可释放缓冲）且CPU ready通知95秒后，释放自有缓冲、搬模型/DeepSpeed初始化。进程可辨认为training_memory，不冒充实际eval。
检查Clean全4000 train域、所有numeric/media存在、实际单样本action32×80/单臂mask10/有限、Foundation header长度完整且无Sidecar参数，通过；监督3mock通过。真实四卡反向/更新尚未验收，CPU ready与训练成功须分别报告；共享GPU竞争无法保证独占/零等待。保留增强颜色语义、历史GAS、无偏test边界，尤其不得以现有outcome-selected70作为无偏泛化评估。此次未改任何评估数据或远端Slurm实验。

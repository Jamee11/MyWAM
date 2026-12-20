

## 2026-11-15T23:48:40.096298+00:00：接续任务由ManiSkill Sidecar替换为Piper Clean baseline5epoch
用户明确取消先前ManiSkill Clean Guide/PatchWAM2epoch，仅停止等待coordinator3344998，不停止/重启当前ManiSkill baseline torchrun3280100和四rank，也不停止已加载CUDA的helper3279932。原monitor3280089继续暂停，新coordinator3361336接管原进度/最终保存/退出监督和显存交接。GPU仍2/3/4/5。
新实验原Foundation154000→原dual_system/joint_self_attn baseline，ColorJitter .2/.2/.2/hue0，无Sidecar/Guide/PatchWAM/辅助标签；不是接着ManiSkill权重训练。Piper原train9566中精确筛domain=Clean且selected_for_midtrain，1988条/35任务/291884窗口补齐292096，全部不含val/test/random。新只增manifest datasets/piper_train_rgb_only_20261110/manifest.clean1988_train_20261115.json，复用已有独立RGB/numeric/statistics，不复制/删除原始数据、不重算归一化。
5epoch，4×64acc1/global256，共5705optimizer更新=5705micro；fresh optimizer/scheduler、标准原WAM训练，5000更新权重/完整state、keep1，最终权重5705。独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_baseline/foundation_clean_colorjitter_5epochs_20261115T234742Z，resolved config、source_snapshot、spec/preflight固定。所有1988numeric/media存在、两个实际端点样本32×80/双臂mask20且有限/无EA、Foundation header完整且无Sidecar参数通过；6项监督/正常及不完整前任交接CPU测试通过。
新watcher先CPU权重页缓存，前任剩300更新改每秒、末5更新每0.1秒监督；四rank实际退出即复用已初始化helper hold显存，再核对前任四rank5210和final marker/header完整后立即发起Piper四rankCPU模型加载。CPU ready且实际容量足够时释放等待buffer→GPU/DeepSpeed；当前训练显存紧张时不增加新CUDA context/占位张量。共享GPU竞争仍不能保证独占/零空窗，实际交接/首更新待验收，不能把排队或CPU测试称已开训。原baseline保存和所有旧配置/日志保留。


### 2026-11-16T01:11:13.632425+00:00：交接监督实时复核
watcher3361336与预初始化CUDA helper3279932 PID/startticks均匹配且存活，当前四rank同步4883/5210、近期指标全部有限、12.623秒/更新，剩327更新约1.15h另加5000状态/最终保存时间。helper等待张量全0，没有在训练中抢显存；CPU Foundation权重24813767464字节完整预读通过。下一组实际resolved config确认原joint_self_attn、Piper Clean1988/35任务、Foundation154000、ColorJitter开/PatchWAM关/auxiliary false、5epoch/5705更新、64×4acc1、resume null，非被取消的ManiSkill Sidecar。监督仍按剩300更新每1秒、最后5更新及final保存/退出每0.1秒检查；rank退出后立刻已有helper hold显存，前任完整成功验收后才启动Piper，不提前干扰。未重启任何训练/监督/辅助进程，未新分配显存。真实交接尚未发生，报告handover_recheck_20261116.json，不将本次存活/预读检查称正式Piper启动或保证独占。

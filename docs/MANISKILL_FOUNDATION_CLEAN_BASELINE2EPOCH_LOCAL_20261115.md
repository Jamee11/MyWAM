

## 2026-11-15T00:49:14.455348+00:00：用户纠正本地Clean2epoch为原版Baseline＋ColorJitter
上一条将用户意图理解为Sidecar是错误的，现已停止仅本run未训练的Sidecar controller3256979及torchrun3257047/对应子进程，optimizer0；日志和旧snapshot保留，自有GPU4/5等待缓冲连续保留，其他作业未动。最终实验是官方Foundation154000→原dual_system/joint_self_attn，无Sidecar/Guide/EA标签、无PatchWAM；ColorJitter brightness/contrast/saturation .2、hue0。Clean train4000/8任务666699窗口补齐666880、2epoch5210参数更新，4×64acc1/global256，无额外Sidecar预热；标准LRwarmup/cosine与现有GAS修复保留。每5000更新保存完整state和权重、keep1，final另存5210权重。
独立输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_baseline/foundation_clean_colorjitter_2epochs_20261115T004844Z，resolved config/config.yaml、spec/preflight、snapshot与supervisor3259205已落地；相同待四卡容量接续逻辑，先CPU加载，GPU4/5预留、6/7不预留，ready后容量足够才放行GPU搬运。验证framework dual_system/variant joint_self_attn、配置无relational_sidecar、真实Clean样本无ea_targets且动作有限、bs64acc1、增强开关通过，监督3mock通过。尚无GPU训练更新，不能声称正式训练成功；共享卡竞争和加载间隙风险不变。上一条文档Sidecar配方被本条明确取代，不可用于报告实际Baseline配置。


2026-11-15T00:54:24.217197+00:00：按用户要求等待辅助进程入口改为startup/train_openwam.py（PID3260859），用途仍是GPU4/5显存等待及交接，日志不冒充正式训练。旧helper已退出、其他作业未动。为保证监督PID一致，重启仅本run未更新的CPU预载（新supervisor3260942）；原attempt001日志保留，新attempt002，optimizer仍0、baseline/ColorJitter/Clean2epoch配方不变。重新CPU加载会有启动耗时，不宣称无代价改名；GPU正式更新仍未验证。


2026-11-15T07:54:09.736522+00:00：用户授权立即改GPU2/3/4/5启动。实查2/3各81154MiB空闲、4/5仅自有等待缓冲，无需停其他作业。已停止本run页缓存预读监督，移交自有缓冲到2345、新supervisor3280089直接启动真实四rank CPU模型加载，跳过重复整文件预读及无前任作业意义的90秒通知（仅本run snapshot，实际显存78000MiB门槛保留）。baseline/Clean/ColorJitter/2epoch/64×4acc1配方不变；新attempt002，旧日志留存。尚待权重加载、DeepSpeed及首更新，避免将已发起误报成已更新。


## 2026-11-15T08:07:40.339702+00:00：GPU2345真实Baseline训练启动验收通过
四rank均已完成至少35次参数更新，最近20次median约12.67秒/次；逐行指标全部有限，rank最后total/video/action及gradnorm一致。DeepSpeed07:59:30 UTC就绪，首更新约08:00:25 UTC，含真实前向/反向/optimizer，不再是等待或占显存。实际CPU contract为666880windows、4卡64acc1、Foundation154000/no resume/PatchWAM false；无Sidecar/Guide，ColorJitter配方保持。
等待buffer在GPU搬运前release且四卡reserved_bytes全0；helper仅各414MiB CUDA context、0张量，不做kernel计算，四卡训练util100%，实际峰值allocated72.50GiB，首次32+更新无OOM。helper保留生命周期供原supervisor最终自动stop，未为释放414MiB重启正常训练。实际GPU训练NVML约77–78GiB，不能将allocator reserved等同activation。按当前速度余约18.2–18.5h，保存/后续共享资源影响尚不确定。
验收证据/remote-home/jinminghao/OpenWAM/outputs/maniskill_baseline/foundation_clean_colorjitter_2epochs_20261115T004844Z/gpu_training_acceptance.json和实际run metrics；supervisor3280089继续每秒追踪，模型正式log_step非有限指标会报错，异常后不静默从0覆盖。尚未产生周期checkpoint，完整state保存恢复和最终效果仍未验收，不能用启动健康证明成功率。

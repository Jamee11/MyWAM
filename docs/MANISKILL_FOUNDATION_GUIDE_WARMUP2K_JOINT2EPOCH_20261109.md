# Foundation → ManiSkill Grounding Guide：2K预热＋完整2epoch

记录：2026-11-09T10:14:04.445867+00:00。用户明确指定官方Foundation＋新初始化Sidecar，先预热2K，保存后加载做完整2epoch，两个阶段置于同一个Slurm作业。

- 作业1326551，mhan0035，单节点4GPU、32CPU、240G，QOS normal，无作业依赖/固定节点，提交时PENDING/Priority。现有1320628、1320986与1326397不修改。
- 初始化：/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors。Foundation的2089个张量与已验证midtrain的非Sidecar张量key/shape/dtype完全一致；Foundation没有Sidecar张量，新增140个Sidecar张量由现有初始化实现创建。复用foundation_warmstart，不重置原动作头，不改模型/训练器。
- 数据：/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json；仅16K训练集，2671589窗口补齐2671616。绝对EEF80维统一槽、原数据归一化不改。全局batch256=4×32×acc2，GAS mean修复沿用。
- 两阶段都Guide enabled，strength0.5/uniform_mix0.5/ramp1000，PatchWAM开启。颜色prompt与强色彩增强语义风险仍未解决，本次不擅自改变既有增强配方。

## 两阶段与计数

1. warmup：正常前向/反向、Read/Refine/Write及Action/Video/EA损失，backbone_warmup_updates=2000，仅WAM AdamW更新被跳过；不关闭梯度、不屏蔽写回。2000次optimizer更新=4000微步。沿用两epoch的cosine与5% scheduler horizon，stop_after_optimizer_updates=2000提前结束，避免将预热期LR在2K末端误衰减到底。仅保存最终checkpoint_step_2000.safetensors，保存模式weights-only。
2. joint：第一阶段正常退出后，脚本校验唯一2000权重存在、大小>20GB且config存在，然后使用该精确文件。新optimizer/scheduler/step0，backbone_warmup_updates=0，再训练完整2epoch=20872次更新/41744微步；Guide按新计数再次1000步ramp。每5000次更新及最终保存，keep2，无完整optimizer state。本次没有额外叠加WAM LR ramp。

总预算22872次optimizer更新；第一阶段额外消耗不算入第二阶段2epoch。单个sbatch内部依次执行两个srun，保持同一四卡分配，第一阶段失败则set -e停止，不能继续加载残缺权重。

## 文件与启动

本地新增：
- configs/train_maniskill_foundation_grounded_warmup2k.yaml
- configs/train_maniskill_foundation_grounded_joint2epochs.yaml
- scripts/cluster/maniskill_foundation_grounded_warmup2k_joint2epochs_mhan0035.sbatch

目标独立代码：/home/mingfeihangroup/xiaoming/projects/OpenWAM/.experiments/maniskill_foundation_grounded_warmup2k_20261109（从此前已验证ManiSkill快照复制，只加入上述三文件）。
目标输出：/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_sidecar/foundation_grounded_warmup2k_joint2ep_job1326551，warmup/runs与joint/runs各自独立。
Slurm日志项目根slurm-openwam-ms-found-guide2ep-1326551.out/.err。
目标提交与验证证据：项目transfers/maniskill_foundation_grounded_warmup2k_20261109/submission.json及validation.log。本地记录同名outputs/transfers目录。

## 已检查及边界

bash -n、本地两阶段Hydra配置断言、目标实际venv配置compose及Foundation配置merge通过；检查Guide、WAM delay、stop计数、阶段joint、batch、PatchWAM、无resume、weights-only保存以及manifest实际存在。Foundation header与已验证模型主干严格兼容。原来的Foundation warmstart、WAM skip-update、Guide实现均复用，无新核心逻辑。

提交时尚未GPU加载/参数更新，不能将排队当训练；长期显存、吞吐和闭环效果待验。未来改配置必须新输出/新作业，避免覆盖这次结果。

### 提交后启动确认

1326551已分配gnode06，Slurm RUNNING，Stage1模型实例化日志已出现；尚未验证首次参数更新。

# mhan0035原作业1331386：Midtrain56892 → 完整Piper Sidecar1epoch

用户2026-11-12UTC最新要求：保留mhan0035更早提交的1331386，将默认实验改为OpenWAM完整Piper训练，35任务/9566条/1epoch5488参数更新。起点必须midtrain checkpoint_step_56892，Guide与PatchWAM开启，不重复主干延迟预热；追加希望分配后也能修改程序/bs并重新启动而保留同作业。

## 配方

复用已审核的OpenWAM Sidecar+PatchWAM训练，新增configs/train_piper_midtrain56892_grounded_1epoch.yaml，不改模型/损失/框架源码。完整训练集 datasets/piper_train_rgb_only_20261110/manifest.ready.json，robotwin_piper/train/selected9566、35任务、1404781原始动作窗口，按原OpenWAM epoch_alignment256补齐1404928。4×每卡32×acc2=global256，1epoch5488optimizer updates/10976microsteps，梯度平均修复保留。与π0.5 drop-last计数方式不同，不用其5487替换此5488。

源 `/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors`，目录名是历史传输用途，实际文件是共同multisim midtrain56892，并非ManiSkill finetune终点，也不是Piper21952或C2R。weights-only，新optimizer/scheduler/counters；不恢复midtrain旧optimizer。包含现成Sidecar，保持联合训练stage。

Guide strength.5/uniform_mix.5/ramp1000，PatchWAM p.8沿用既有完整外观增强，ColorJitter关；backbone_warmup_updates=0、isolation_warmup_updates=0、sidecar_wam_ramp_updates=0，不做额外WAM冻结/延迟/过渡。标准LR warmup5%仍保留，LR1e-4/cosine最低ratio.01，sidecar5e-5，BF16/ZeRO2/gradient checkpointing。Guide ramp只平滑开启引导，不延迟主干更新。

5000optimizer保存使用save_steps10000micro，保留完整state与最终权重、keep_last_k2。周期10000文件对应5000updates，最终checkpoint_step_10976.safetensors对应5488updates。最终点非周期，最近完整state仍是10000micro/5000updates；不能称最终safetensors包含最终optimizer state。保留周期权重与最终权重供评估，不再只留一份导致丢掉本1epoch唯一中间点。

## 如何保留原job并改默认程序

Slurm保存的原batch脚本不修改、不取消/重提/hold，仍从openpi/setup_reports/environment.sh进入。在该外部文件新增仅SLURM_JOB_ID1331386且batch阶段的分派，exec OpenWAM scripts/cluster/piper_job1331386_slot.sh，提前接管原π0.5/JAX预检之前的控制流。其他job源环境行为不变。原环境在transfers/piper_midtrain56892_guide_1epoch_job1331386_20261112/openpi_environment.before.sh备份。

slot默认发起单独srun训练；无论这个默认step成功或普通错误退出，都记录exit_code后exec sleep infinity，继续保留原allocation到72h时限。之后可只停明确的训练step并重新srun其它程序/参数，不需要重新排队；不保证节点/驱动故障、管理员取消、到时限还能保留。用完仍需显式scancel整个job释放资源。

脚本先保存在本地scripts/cluster，再覆盖远端相同新增路径；实际代码克隆既有已审核piper_rgb_baseline_20261110，排除缓存/数据/权重，隔离为 `.experiments/piper_midtrain56892_guide_1epoch_job1331386_20261112`，只叠加新配置/脚本。原已运行训练/原快照不修改。

## 日志、手工重启与state

远端项目 `/home/mingfeihangroup/xiaoming/projects/OpenWAM`：

- 默认stdout：`outputs/piper_sidecar/midtrain56892_guide_1epoch_job1331386/launch/default_train.log`
- 默认退出码：同目录default_exit_code.txt，仅step结束后写入。
- 每次实际训练run：`outputs/piper_sidecar/midtrain56892_guide_1epoch_job1331386/runs/<timestamp>/`
- 原Slurm stdout仍可能位于openpi/logs/slurm-pi05-piper-fullft-1331386.out/.err，这是已存脚本原路径，不据此误判默认模型。

分配后可查`squeue --steps -j 1331386`，只向明确的训练步骤`scancel --signal=TERM 1331386.<训练step编号>`，不要取消整个job或.batch/.extern。默认step退出后slot保留，重启例如：

```bash
srun --jobid=1331386 -N1 -n1 -c24 --gres=gpu:4 --immediate=30 \
  bash /home/mingfeihangroup/xiaoming/projects/OpenWAM/scripts/cluster/launch_piper_midtrain56892_guide_1epoch.sh \
  training.batch_size=16 training.gradient_accumulation_steps=4 training.save_steps=20000
```

上例保持global256与每5000optimizer保存，默认生成新的时间戳run，从56892重新开始，旧run不删。恢复已有state应使用同原配置并传training.finetune_ckpt_path=null、training.resume_ckpt_path=<原run>；若在PyTorch恢复时同时改变微批/acc，必须先审计原生epoch/微步游标换算，不能直接保证总样本数和5488更新连续正确。它与π0.5按macro计数的微批切换恢复是不同实现。用户要求的“同job可改程序重启”已在slot层提供，不把它扩大为未经验证的跨batch精确恢复。

## 验证与待验

本地真实source环境入口CHECK_ONLY确认正确路由Piper Sidecar/Guide/PatchWAM/无延迟；2项slot模拟正常退出与训练错误后仍走保留路径的检查通过。目标将复验Source config merge、DeepSpeed平均修复、完整35任务9566条/5488更新、70个任务×collection真实action/EA标签窗口及checkpoint header；通过才原子切换源环境并比较job前后ID/SubmitTime/EligibleTime/AccrueTime/Priority/resources/batch字节不变。

已有PatchWAM强色变换与颜色指令语义风险、midtrain源旧GAS/混合训练历史、真实GPU首更新/显存/完整state保存恢复和闭环表现均未解决；按用户要求不额外改增强/模型。正式GPU尚未分配不能把CPU检查当开训。π0.5 ManiSkill1336778/π0.5 Piper1335509不改；后者仍实际训练标准模型。

## 已完成目标激活（UTC2026-11-12 19:48）

远端复验通过：2229张量含140个Sidecar张量，来源56892文件完整；实际merge明确把源backbone_warmup500覆盖为0，Guide/PatchWAM/无额外WAM ramp/35任务9566条/原始1404781与补齐1404928/5488参数更新均通过，70个真实task×collection的action/EA130/双臂mask窗口通过。DeepSpeed0.18.9且实际trainer源包含scale_loss_for_backward平均修复。源环境候选CHECK_ONLY实际从原入口路由新训练配置；两个π0.5 job的环境source正常返回而不被分派。

已原子切换源环境并把Slurm显示名改piper-sidecar1ep；jobID1331386、SubmitTime2026-11-11 15:31:09（北京时间）、EligibleTime/AccrueTime/Priority4293677630、4GPU/24CPU/240G、mhan0035、72h、Command和原存储batch字节前后相同，无取消/重排/重提。该job是本用户当前mhan0035更早的待排队任务，优先于本用户后提交1334951，不宣称整个分区排第一。当前PENDING，GPU正式加载/更新/完整state仍待分配后验。证明本地outputs/transfers/piper_midtrain56892_guide_1epoch_job1331386_20261112/remote_activation.json与remote_READY.json。

## 2026-11-13 GPU启动监督

1331386实际分配gnode15四A10080G，独立step1331386.0。北京时间15:57启动模型构建，15:59四rank加载56892，16:01四rank完成DeepSpeedEngine初始化，输出runs/2026-11-13_16-01-00，tokenizer和Piper normalization_stats.npy已接力保存。实际config确认bs32/acc2、1epoch、Guide strength0.5/uniform_mix0.5/ramp1000、主干/隔离预热0、save_steps10000micro（5000optimizer）；加载时源backbone_warmup500被live0覆盖。

连续观测1→5→18/10976微步（约9/5488参数更新），四rank均推进；最后loss0.2497/video0.1857/action0.0022、LR3.37e-6，日志尾无Traceback/OOM/ChildFailedError。一次GPU采样64511–65411MiB/81920MiB，四卡100%。初始编译后约6.6秒/微步，粗估约20小时，尚需较长区间确认。仅确立真实启动及早期更新健康，不代表全程稳定、完整state保存恢复或闭环性能通过；首个正式保存仍未到。未修改模型/训练配方/其他任务，1334951维持用户挂起。

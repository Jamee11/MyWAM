# Midtrain56892 → ManiSkill16K Grounding Guide2epoch（SSH/mhan0035）

记录时间：2026-11-08T09:33:30.788397+00:00。用户明确要求将指定midtrain56892作为起点，在mhan0035提交2epoch ManiSkill Grounding Guide训练。

## 已完成

- 源：outputs/midtrain/multisim_1ep_b512_warmup500_20261025T154412Z/2026-10-25_16-06-34/checkpoint_step_56892.safetensors。2229 tensors/140 Sidecar tensors，24862363126bytes，header/offset长度一致。
- 只传该权重、config、tokenizer四文件、norm、Sidecar合同和midtrain数据合同，9个regular成员。SFTP包24883845120bytes，SHA256ee3d54ea1e10e276be84ebf469bd16199123160e383a1236c6b93753e575c275；上传约10分32秒/37.5MiB/s。没有其他中间ckpt、训练state或重新复制数据。
- 目标初始化：/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors。原midtrain与ManiSkill16K的norm完全相同（204c49cb…2291f2），动作/Sidecar时序合同相容。
- 数据复用datasets/maniskill_train16k_rgb_only_20261107：16000/train、2671589windows补至2671616，无val/test/其他source；当前manifest对已验证export SHA、16000 media尺寸/mtime及numeric存在再次检查，实际两训练样本通过。既有全量SHA/64分层reader证明作为新任务独立小文件保留。
- 原Sidecar/PatchWAM+mean GAS；Guide enabled/strength=.5/uniform_mix=.5/ramp_updates1000。无新参数、不重置Sidecar、不重做2K预热；Guide旧权重加载/zero strength/梯度路径等测试与配置/GAS共31项在本地、目标均通过。
- 新配置configs/train_maniskill_midtrain56892_grounded_2epochs.yaml，继承已运行1epoch配方，仅换精确midtrain起点、Guide、2epoch预算和optimizer编号保存/输出。目标独立snapshot.experiments/maniskill_midtrain56892_grounded_20261108，现有代码/任务不热改。

## 训练计数与保存

4×batch32×acc2/global256，BF16/ZeRO2；完整2epoch20872参数更新/41744micro；weights-only起点，fresh optimizer/scheduler/counter，LR主干/Action1e-4、Sidecar5e-5，5%LRwarmup+cosine，sidecar_lr_screen=null。每5000参数更新及最终保存、keep-last2、不写optimizer/scheduler/ZeRO/RNG state。

本轮按optimizer编号，最终checkpoint_step_20872.safetensors表示2epoch/20872更新；旧ManiSkill1epoch文件同名20872按micro编号，仅10436更新。源/新目录独立，不能只看文件名比较训练量。

## 提交与当前边界

UTC2026-11-08T09:32:07.895694+00:00提交Slurm **1324248**，partition=mhan0035、QOSnormal、1节点4GPU/CPU32/mem240G、不固定节点。输出：/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_sidecar/midtrain56892_grounded_job1324248，日志项目根slurm-openwam-ms-mid-ground2ep-1324248.out/.err。

依赖afterany:1320986：复用现有ManiSkill1epoch完成后释放的总GPU预算，既有Grounding1320628保留，两组并行最多8卡。新任务从midtrain独立初始化，不读取1320986的输出，因此用afterany作资源接续，不代表训练状态续接。当前仅提交/等待依赖，未实际GPU重载或参数更新，不能称新模型已训练；2epoch按现有约6.6秒/micro估计约77小时，不含等待。

## 暂存清理与启动检查修复

第一次目标检查已完成归档/逐成员SHA，但随后引用旧transfers/maniskill_continue20872_20261107/READY.json时发现用户清理了该目录，故失败且未误提交。未恢复被清理的大包或旧目录；新任务将已验证的小证明放到自己的reused_dataset_verification.json，并重新核对当前manifest/media/norm、实际reader。重跑可复用已完整解包文件，但仍验证源包和全部成员SHA，通过后才READY/sbatch。失败日志与元数据保留，核验门槛未放宽。

清理后用户home配额实测488.1GiB/1TiB，旧扫描742.7GiB已过时；新源权重/临时tar占用需动态计入。未删除任何现有用户文件或改现有训练。

## 保留风险与下一步

颜色prompt/原PatchWAM强色偏语义风险仍未解决，按用户本轮只启用Guide的要求保持原增强，不将Aloha Guide收益自动外推ManiSkill。midtrain历史数据合同含旧各源split信息，新微调严格只读16K train；不能把此次检查当历史预训练划分纯净性证明。新完整模型GPU显存、严格重载日志、所有rank真实更新和后续闭环SR待获卡后核验，CPU和SHA检查不替代这些验收。

证据本地outputs/transfers/maniskill_midtrain56892_grounded_20261108中的source56892.ready.json、CODE_SHA256.json、latest_READY.json、latest_submission.json及验证日志；目标transfers/maniskill_midtrain56892_grounded_20261108保留独立记录。


### 2026-11-08T11:30:20.698213+00:00：按用户最新要求移除1324248的总8卡接续依赖

用户明确不再等待总同时8卡，只等待mhan0035可分配显卡。原地执行scontrol update JobId=1324248 Dependency=成功；Dependency=null、原jobid/SubmitTime北京时间11月8日17:32:07/Priority4293683858保留，Requeue=0，无取消重投。现PENDING/Priority，可独立参与mhan0035单节点4GPU/CPU32/240G调度，不再等待1320986结束；训练配方、权重、数据、epoch/保存不改，现有两组继续运行。UTC11:30实查MS1ep4085/10436（39.14%）、Grounding10ep7066/21480（32.9%），各4rank一致/近期有限，前者尚无checkpoint、后者已5000。新1324248仍未GPU重载/参数更新，资源/优先级等待不等于已开训。证据outputs/transfers/maniskill_midtrain56892_grounded_20261108/dependency_removed.json。

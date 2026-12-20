# Piper train-only RGB导出、SFTP迁移与GPU-8A100 baseline

用户授权2026-11-10从完整multisim归档独立导出Piper训练所需内容，迁移SSH集群后提交4卡baseline。原大归档和本地既有baseline监督不改、不删除；远端其他训练保留。

## 数据

源datasets/multisim_sidecar_archive_v2_20261025/manifest.ready.json，筛group=robotwin_piper/split=train/selected_for_midtrain，9566轨迹/35任务/1404781窗口（robotwin_base7964、robotwin_clutter1602）；全局batch对齐后1404928窗口。只复制camera_paths指向的head/left/right三路RGB HDF5 dataset，使用HDF5 object copy保留原压缩/像素，无JPEG有损重编码；numeric NPZ和归一化原字节保留。训练无关的depth、pointcloud、simulation replay、其他group及val/test不导出。

新目录datasets/piper_train_rgb_only_20261110。导出结果RGB71740341522bytes + numeric279704226bytes，约67.1GiB，不是把三路RGB压缩成30GB；完整保留全部轨迹和相机。源路径字段只作历史追溯，运行只依赖新相对media/numeric/norm。原数据不删。

已有ManiSkill exporter新增--group robotwin_piper，原默认ManiSkill/count/release_kind不变；两/三相机导出CPU回归2项通过。导出逐条检查RGB结构/首尾压缩chunk/numeric SHA，独立验证再比对各任务×collection实际9帧样本、动作、状态、mask、prompt和归一化；只有通过后打包。包内每文件和完整tar双层SHA。tar携带ns mtime；目标逐媒体SHA通过后恢复manifest记录的精确ns，原manifest不重写。

## Baseline训练

复用已有本地完整Piper baseline配方：官方Foundation154000初始化，原dual_system/joint_self_attn，无Sidecar/Guide/EA；ColorJitter brightness/contrast/saturation .2、hue0，PatchWAM关闭。2epoch10976 optimizer updates，4×batch64×acc1/global256，LR1e-4，5%warmup+cosine，BF16/ZeRO2/激活重计算/fused AdamW/CPU初始化。source本身无Sidecar，不使用我们midtrain或Piper微调权重；初始化、增强、数据与现Sidecar实验不完全匹配，不能单独归因模块。

新增configs/train_piper_rgb_baseline_gpu8a100_2epochs.yaml和scripts/cluster/piper_rgb_baseline_gpu8a100.sbatch，单节点4×A100/CPU32/240G/48h，GPU-8A100/QOSgpu_8a100，无固定节点/前置依赖。原本地入口依赖手工GPU交接；新Slurm薄入口只注册Piper，复用现有train_maniskill_baseline的逐rank指标与正常训练入口，不在已分配的作业里再等待本地GPU交接。

每5000更新保存权重，keep2；为1TiB配额，本远端版本不保存大optimizer/accelerator state，因而无法完整状态恢复。保留全部训练数据可在远端重复使用；数据tar和提取目录临时双份约134GiB，不擅自删除任何归档。

远端root=/home/mingfeihangroup/xiaoming/projects/OpenWAM；现有Foundation=/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors，已有配套tokenizer/config，无需再传24GB权重。

目标数据datasets/piper_train_rgb_only_20261110，独立源码.experiments/piper_rgb_baseline_20261110，交付证据transfers/piper_baseline_rgb_train_20261110。SFTP在原认证会话逐个上传，partial可续传；目标全量归档/成员SHA及真实reader、配置、模型source结构通过后才READY和sbatch，并记录真实jobid；未验证不能称已提交或已训练。

预计训练40–44小时，48h硬时限余量有限，GPU首次加载/bs64峰值、实际更新/保存、评估效果未验。color prompt与图像增强的语义风险及源旧训练/任务覆盖混杂保持，不通过更改标签或减任务默默解决。

## 当前阶段

导出完成，独立像素/reader验证和打包运行中；尚未上传完整数据，尚无远端新jobid。后续以outputs/transfers/piper_baseline_rgb_train_20261110与目标READY/submission/status为准。

独立验证于UTC2026-11-10 12:24:53通过：70个任务×collection窗口的源/精简视频像素、动作、proprio、mask及prompt一致；manifest SHA=ab4e5a77c0f872b978785690c28a52194b0ebf315d4466fa9473b561f15e1675，原norm SHA=204c49cbf3c3d494581a419c2411218097ce62b0d72ac857dd44d9dab02291f2。数据导出189.7秒。控制脚本已上传并在远端等待完整上传标记；本地打包与SFTP控制器均在独立tmux运行，全部远端校验通过后自动sbatch，不依赖聊天保持在线。当前未实际提交，勿把waiting_for_upload当训练。

2026-11-10T12:44:58.255824+00:00：数据包完成72086763520bytes、SHA41f4fcafb6bf8d2ebf7c23b00e5cc8717cd2581a87a3127809d021851f27600e；代码包因误列根train.py（实际scripts/train.py已递归包含）失败，未上传大数据/未提交。已修正打包清单，保留失败partial，不改模型/训练或原数据。重试复用完整数据tar及其inventory，只重做验证和小代码包；独立tmux上传器继续等待PACKAGES_READY。


## 2026-11-10 14:03 UTC：上传/目标校验通过并已提交1329775

约67GiB数据与代码SFTP上传成功。目标完整tar SHA和19137个数据成员SHA通过，恢复RGB精确mtime后，9566 train/35任务/1404781窗口、70实际reader窗口及原Foundation结构/tokenizer、baseline配置均通过；remote_READY.json明确gpu_startup_verified=false。作业1329775已于北京时间11月10日22:00:43提交GPU-8A100/4A100/32CPU/240G/48h，无依赖或固定节点；当前PENDING/Priority。22:03实查Slurm预测11月12日21:31:40启动，约等待47.5小时，非承诺。真实提交预测与此前test-only的17天模拟差异很大，应优先报告此实际队列预测，不能再用17天作为本作业等待时间。

远端数据datasets/piper_train_rgb_only_20261110，源码.experiments/piper_rgb_baseline_20261110，输出outputs/piper_baseline/full_train_rgb_job1329775；均相对/home/mingfeihangroup/xiaoming/projects/OpenWAM。仍是Foundation/原版WAM/ColorJitter/无Sidecar无PatchWAM/2epoch/4×64acc1，每5000更新权重，无大state。原始数据、传输归档和其他任务均保留，未擅自删除。证据本地outputs/transfers/piper_baseline_rgb_train_20261110的submission.json、remote_READY.json、upload_status.json。下一步等待调度并核验四rankGPU加载/实际optimizer更新/显存/首存；上传与CPU检查不代表GPU训练或闭环评测已验。

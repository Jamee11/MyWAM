> 当前状态更新（2026-11-12 19:48 UTC）：用户已把1331386改为OpenWAM Sidecar完整Piper1epoch；本文件保留此前π0.5部署历史。当前π0.5 Piper实际运行在1335509，π0.5 ManiSkill排队1336778。1331386新配置见[PIPER_MIDTRAIN_GUIDE_1EPOCH_JOB1331386_20261112.md](PIPER_MIDTRAIN_GUIDE_1EPOCH_JOB1331386_20261112.md)。

# π0.5 Piper 远端全参数微调（2026-11-11 UTC）

用户授权：取消重复远端OpenWAM Piper baseline1329775，保留本地原版训练与远端ManiSkill1326656；独立π0.5排队mhan0035，不固定节点。1329775已确认CANCELLED且退出队列。

## 部署与数据

本地源 `/remote-home/jinminghao/openpi`；远端 `/home/mingfeihangroup/xiaoming/projects/openpi`，与OpenWAM并列。
数据只读复用 `/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets/piper_train_rgb_only_20261110/manifest.ready.json`。
Piper9566 train episodes/35 tasks/1,404,781 action windows/三RGB视角；不上传大归档或重复训练数据，不混入val/test。
基础权重为用户已下载、CRC32C/可用MD5已验证的官方JAX `pi05_base/params`，不是OpenWAM权重。移植既有锁定Python3.11/JAX0.5.3环境和standalone Python，重定位解释器与editable pth后重新核验依赖和真实spawn数据管道。包通过SFTP续传、目标SHA256后提取；不通过验证不提交。

## 训练设置

4A100/FSDP4/单进程JAX/全参数微调，无LoRA，无梯度累积，原版OpenPI损失；不添加Sidecar、Grounding Guide或PatchWAM。沿用现有独立archive reader。
Piper物理绝对EEF20D（双臂XYZ/Rot6D/gripper）与3图输入，horizon32、padding32，末尾repeat-last、不跨episode；独立全训练集quantile norm，保留manifest SHA证明。不做未验证IK或关节角转换，不复用OpenWAM minmax。

用户指定完整2epoch。优先全局batch64（每卡16），对应2×floor(1404781/64)=43,898更新；若首次更新前明确GPU OOM，改batch32（每卡8）独立目录，对应87,798更新。使用官方drop_last，因此每epoch至多丢63/31个尾样本；shuffle顺序随epoch改变。没有已完成更新后自动重启，非OOM错误不以缩batch掩盖。64成功只证明64可用，不声称硬件最大batch。
LR1000更新warmup，峰值2.5e-5，cosine降到2.5e-6，调度跨度为各自完整2epoch。AdamW beta(.9,.95)/eps1e-8/WD1e-10/clip1、BF16计算、seed42。EMA采用原pi05_libero的.999，与用户参考.99不同；8workers。
每5000步保存，最后保存；沿用Orbax完整state与EMA、max_to_keep1（最终checkpoint目录序号为最后loop index，比完成更新数少1）。输出 `checkpoints/finetune/pi05_openwam_piper/piper_2epoch_job<JOB>_bs<BATCH>`，不与旧模型共目录。
Slurm请求24CPU/240G/4GPU/72h，stdout/stderr在logs；时限不是耗时预测。实际超过时限可用最近完整Orbax state续训，需用相同batch与配方显式resume，不从基础权重重跑。

## 审核与未决项

本地10项archive整合检查/实际两worker三视图batch/官方51数组CPU恢复已通过；新增2项budget与pre-update OOM重试测试通过，Slurm shell语法通过。迁移后须重新检查依赖、官方权重CRC、70窗口与实际tokenized batch，READY明确gpu_training_verified=false。
提交、排队、CUDA可见与实际optimizer更新是不同阶段；此前只测标量CUDA，不宣称π0.5四卡显存/前后向已验。初始batch64、三视角与EMA参数额外显存需实际分配后确定；时间用稳定更新吞吐估算并包含初次JIT开销。
远端配额本轮读数587G/1T，传输包+展开环境权重预计<80G；正式Orbax state及保存轮换峰值仍需监控，不擅自删除旧数据/归档/状态。已有1326656 full-state保存也占共享配额。

部署证据：本地openpi/setup_reports/remote_mhan0035_20261111（packages、upload_status、remote READY、submission）；远端同相对目录deploy.log/status/READY/job_id；每作业setup_reports/piper_job<JOB>保存配方与原始训练日志。当前是否已提交以实际job_id与squeue为准，不能以此说明文档推定。

## 已完成部署并提交（UTC2026-11-11 07:31）

运行时包4,235,013,235bytes、模型包12,446,054,400bytes与源码包461,986bytes均目标SHA256通过。远端uv pip check240packages兼容、29官方对象CRC32C/可用MD5通过、70真实Piper窗口通过；实际两worker的归一化/tokenized三视角batch2输出actions[2,32,32]、prompt[2,200]有限。remote_READY.json已回传，gpu_training_verified=false。

已提交1331386/mhan0035/QOSnormal/4GPU/24CPU/240G/72h，无依赖、无固定节点；SubmitTime服务器2026-11-11 15:31:09。提交后PENDING/Priority；squeue --start暂报服务器北京时间2026-11-20 14:21:09、SCHEDNODES=(null)，只是当前动态调度预测，不能当可靠开跑承诺。实际参数与stdout/stderr路径已从scontrol采集至本地openpi/setup_reports/remote_mhan0035_20261111/submission.json。1326656继续RUNNING，未中断。

尚无GPU分配/真实整模型前后向/optimizer更新，不能给出实测显存或训练耗时；64/32回退逻辑仅CPU测试。第一次稳定更新之后按43,898（或87,798）总步数与实测速率估算剩余时间，并检查72h时限是否足够。

## 当前有效方案：2026-11-12保留1331386，改为每卡16/acc4/global256

用户撤回中途提议的OpenWAM Sidecar1epoch切换，最终明确同一1331386继续π0.5：4卡/FSDP4/每卡微批16/acc4，有效batch256，RobotWin Piper9566训练轨迹/1404781窗口，2epoch=10974次optimizer更新。旧的global64无累积43898更新配方不再适用于本作业；也不自动fallback到global32。π0.5仍从官方pi05_base fresh optimizer开始，既有quantile统计/三视角/horizon32/绝对EEF20→pad32、BF16、LR2.5e-5/1000warmup/cosine到2.5e-6、EMA.999/worker8/save5000/Orbax keep1不改。

操作方式：没有scancel/requeue/resubmit/hold，也没有修改Slurm存储的batch脚本。原脚本运行前会读取外部Python入口，因此只在examples/openwam/train_piper_cluster.py增加job_id==1331386的分派，调用新train_piper_accum_cluster.py。其他job原入口默认行为保留。复用本地既有train_accum.py/gradient_accumulation.py与无门槛时直接返回的staged_preload.py；Slurm子进程禁用本地共享GPU预载/调优环境门槛，保持固定16/acc4。原入口和目标既有文件均在setup_reports/job1331386_acc4_20261112/before备份。

本地8项CPU配方/原行为/数值平均与Adam/clip/EMA检查通过，1项四虚拟CPU分片检查另行通过；实际候选入口和最终入口--check-only均解析9566/10974，目标统计manifest SHA一致。远端安装包SHA与源码SHA核对，py_compile通过。激活前后1331386的JobId/SubmitTime/EligibleTime/AccrueTime/Priority/TRES/partition/timeLimit/Command均逐字段相同，batch_before/after字节相同，仍PENDING。后续1334951/1335509调试作业未操作，原ManiSkill1326656未操作。没有部署OpenWAM Sidecar1epoch切换。

证明：本地openpi/setup_reports/job1331386_acc4_20261112/remote_activation.json，目标同目录activation.json/actual_entry_plan.txt/job_before.txt/job_after.txt/batch_before.sh/batch_after.sh。输出为远端checkpoints/finetune/pi05_openwam_piper/piper_2epoch_job1331386_pergpu16_acc4；训练原始日志仍在openpi/logs/slurm-pi05-piper-fullft-1331386.out/.err，额外逐步日志和配方在setup_reports/piper_acc4_job1331386。正式GPU初始化/真实优化器更新/显存/速度和72h是否足够均待分配后验证；CPU通过不代表GPU前后向验收。

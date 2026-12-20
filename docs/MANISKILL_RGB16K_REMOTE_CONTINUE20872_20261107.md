# ManiSkill16K精简数据迁移及20872续1epoch — GPU-8A100

记录时间：2026-11-07T10:17:05.037900+00:00。用户已授权迁移并提交训练；不是提供命令等待用户执行。

## 固定配方

源checkpoint为首轮ManiSkill最终20872micro/10436optimizer，独立新run仅weights-only加载、fresh optimizer/scheduler/counter，新增1epoch10436更新/20872micro。Sidecar/PatchWAM、Action+Video+EA、LR1e-4/Sidecar5e-5、5%LRwarmup+cosine、acc2/global256/4GPU×batch32、BF16/ZeRO2保持，梯度mean已修复；无Grounding、无重复WAM2K预热或WAM额外ramp。

原文每2K保存已由用户明确要求每5K覆盖。采用save_steps=10000micro=5000参数更新、save_optimizer_steps=null，最终仍checkpoint_step_20872.safetensors；中间10000/20000micro，保留最近2份，禁写optimizer/scheduler/ZeRO/RNG训练大state。没有将10436更新误当作文件编号20872。

## 数据与空间

只用datasets/maniskill_train16k_rgb_only_20261107/manifest.ready.json；16000train、base/hard各8000、2671589windows补27至2671616，val/test与其他数据源不参与。已核对独立validation passed/manifestSHA，原导出全16000结构+numeric哈希及32分层episode/192幅图逐像素和32真实reader窗口一致，norm与20872源checkpoint字节相同。实际必要RGB/numeric38654653723bytes=36GiB，源权重24.862GB，GPFS小文件计费可能高于内容体积。

远端mmlsquota实测599.8G/1T。只上传精简train数据、20872权重及config/tokenizer/norm/Sidecar合同；不传原700G/replay/模拟器/valtest/旧中间权重/训练state。assets目录本机141G也未打包，代码只430个openwam/configs/scripts及必要测试文档，压缩约1.2MB。以数据展开约73GiB、数据包36GiB、源包/展开约46GiB、新run保留约46GiB及并行Grounding后续保留权重估计峰值仍低于1T，不擅自删除旧实验。

## 部署与核验

新增configs/train_maniskill_continue20872_rgb16k_1epoch.yaml和scripts/cluster/maniskill_continue20872_gpu8a100.sbatch；本地15CPU检查和远端同15检查通过，代码逐文件SHA一致。远端独立.experiments/maniskill_continue20872_20261107，复用现有.venv，不安装模拟器，不修改运行中Grounding1320628。GPU-8A100分区16节点/128A100、必须QOSgpu_8a100；单节点4GPU/32CPU/mem240G/10天，不固定节点、无本地GPU空闲gate、不覆盖Slurm CUDA映射。

目标目录分别datasets/maniskill_train16k_rgb_only_20261107、checkpoints/maniskill_source20872、outputs/maniskill_sidecar/continue20872_rgb16k_job<jobid>/runs。实际包在项目transfers/maniskill_continue20872_*，验证记录项目transfers/maniskill_continue20872_20261107。

打包逐文件计算SHA并比对manifest记录，PAX保存纳秒mtime；上传先checkpoint后data。新文件首传使用SFTP put（当前SFTP put-a要求远端文件已存在，初次尝试失败后已换put，不是网络故障）。只有最后SFTP_UPLOAD_COMPLETE.json真正上传完成，远端PID3640431验证器才处理文件；不根据满size或queued记录宣称已完。

远端必须先验证两个tar的完整SHA，再提取regular成员、逐文件SHA；媒体SHA通过后用原manifest纳秒数os.utime恢复，避免Python tar浮点mtime截断导致reader拒绝；原manifest字节保持。验证全16000/train/窗口数、规范80D/单臂mask/EA目标及各task×collection×domain真实reader窗口、norm/模型结构/实际DS0.18.9 helper除2、源码调用、继承的四卡GAS证明后写READY，才sbatch；出错不提交。

## 当前边界

仍打包/上传，尚无新Slurm作业号，不能称已训练。目标源码和CPU/配置已验不代表GPU重载/四卡显存/实际更新已验；新增1epoch约40小时仅沿用旧实测速率估计，不含上传排队/不同节点差异。旧首轮sum、新轮mean且重启优化器，后续效果不能只归因多1epoch。

后续继续到全量验证、实际提交，获分配后核对四卡型号显存及所有rank真实step、loss/grad有限、2micro=1update，记录最终jobid/输出/日志及验收边界。证据outputs/transfers/maniskill_continue20872_20261107；未清理源数据、原权重或其他作业。


## 2026-11-07T10:45:31.101757+00:00：上传链路退化、保留断点并等待新SFTP认证

源checkpoint包24,883,845,120bytes已完整上传；精简train16k包38,747,197,440bytes，SHA25617b3fa179c8311d13ea773218a23f1ddbe53f7d8e4d5cd496d967b0e9e53cf11、32005 regular成员、全部源文件SHA通过。目标代码15CPU检查与Slurm --test-only/GPU-8A100/QOS权限预检通过，预估开跑时间暂较远（调度器预测不是承诺），未真正提交作业。

用户要求使用SFTP tmux直传，实际全程使用SFTP-34现有认证连接。checkpoint上传约41MiB/s/9分34秒，后续数据却降至约5MiB/s，再降约.2–.5MiB/s/stalled；源tar读64MiB实测1170MiB/s，SSH TCP拥塞窗口降至3，不能把链路退化归咎源数据或声称换协议。已中断一次put并put-a从远端约2.2GiB续传，无重新覆盖；已明确完整SHA门槛，marker只在SFTP返回后排队上传，目标不按满文件size提前提交。

尝试复用另一条认证SSH的临时私有SFTP隧道被目标SSH转发策略拒绝；已停止仅本轮临时server helper并取消3条临时forward，保留原SSH/SFTP。临时socket无数据或账号凭据对外开放，未改SSH配置/权限策略、训练或用户文件。新建SFTP-ms-continue（128requests/256KiB缓冲），当前Password提示，需用户在终端认证，不向聊天索取凭证。原链路保持续传，新窗口认证后本地helper自动清旧pane待执行marker并干净中断put、在新pane put-a同一远端partial、成功后再上传completion marker；禁止双连接同时写同一文件。

本地迁移状态migration_status.json、fresh_sftp_resume.log；远端验证helper PID3640431仍waiting_for_sftp_completion，成功后全量校验、恢复media纳秒mtime、实际reader/norm/GAS检查，通过才READY及sbatch。用户未登录新窗口前不能声称加速/传完/已提交；GPU重载/四卡显存/真实更新仍未验。


## 2026-11-07T15:33:30.218524+00:00：迁移核验完成并提交1320986

原SFTP34链路后来自行恢复，续传数据以约19.5MiB/s完成/29分42秒；没有依赖新窗口认证，新SFTP-ms-continue一直未认证的helper已超时，不再需要登录。源checkpoint和精简数据全量上传，归档SHA、32005个data成员与8个checkpoint成员逐个SHA核验全部通过，media纳秒mtime精确恢复、16000train/2671589windows/2671616padded/10436updates正确，norm与checkpoint一致，64个分层实际reader窗口和CPU GAS mean检查通过。目标READY记录明确gpu_startup_verified=false，不当作GPU验收。

UTC2026-11-07 11:16:09（北京时间19:16:09）已自动提交Slurm1320986，GPU-8A100/QOSgpu_8a100/4GPU/32CPU/240G，使用独立snapshot/source20872/rgb16k，输出/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_sidecar/continue20872_rgb16k_job1320986。截至UTC15:32仍PENDING/Priority，未分配GPU、尚未开始训练；Grounding1320628仍RUNNING，未操作。每5000更新保存、最终20872文件名/fresh optimizer/一epoch配方不变。资料已回传本地remote_READY.json、remote_submission.json、remote_status.json、remote_verify_and_submit.log。下一步等待调度后核验真实GPU显存/所有rank更新与保存；40小时仅训练速率估计，不含排队。


### 2026-11-07T15:45:57.979315+00:00：按用户授权原地缩短1320986时限，保留排队身份

执行scontrol update JobId=1320986 TimeLimit=3-00:00:00成功，现72h，原SubmitTime北京时间11月7日19:16:09、作业号1320986、Priority4293685833、CPU32/4GPU/240G与训练配方均不变，Requeue=0，无取消重投。即时调度预测由11月8日02:49变00:49（gnode03）；仅预测，当前仍PENDING。同步本地及该独立snapshot sbatch的time行到3天，不改模型、数据、保存、LR、epoch，既有初次CODE_SHA对应原10天脚本、此单行变更单独以timelimit_update_1320986.json及terminal.txt留证。72h是作业硬上限，训练40h为估计，未实际开跑验速，不保证启动/完工时刻。

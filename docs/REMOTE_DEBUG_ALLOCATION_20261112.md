# 远端4卡72小时调试分配

用户2026-11-12授权新增独立作业，待分配后再确定程序；不改变既有π0.5或ManiSkill作业。

已提交：1334951，openwam-debug72h，mhan0035，4GPU/24CPU/240G，时限3-00:00:00，不固定节点，无依赖。服务器提交时间2026-11-12 12:08:02（UTC+8）；首次scontrol/squeue确认PENDING/Priority，StartTime=Unknown，暂无排队时间预测。1331386继续排队，1326656继续运行。

本地及远端脚本均为scripts/cluster/debug_4a100_72h_mhan0035.sbatch；bash -n通过，目标SHA256=df6b899959f6c663ce578c3ea585fa452d57ec173e3ae8626d237b0840e07675。脚本在batch进程中exec sleep infinity，没有预选训练程序，也没有启动消耗显存的占用程序；Slurm72小时从实际分配启动起计，时限到达释放。该batch进程独立于后续交互式srun，避免训练子进程退出就结束整个batch；不是对任意系统故障/节点故障的存活保证。

先在SSH登录节点检查 `squeue -j 1334951`；只在状态RUNNING时进入：

```bash
srun --jobid=1334951 -N1 -n1 -c24 --gres=gpu:4 --pty bash -l
```

Slurm文档：https://slurm.schedmd.com/srun.html 。srun进入既有分配不重新申请一个独立batch。未分配时不执行进入命令，以免另一个等待步骤让状态混淆。交互shell退出不会主动停止仍在sleep的batch；用完通过 `scancel 1334951` 提前释放，不需要等满72小时。长程序建议在远端tmux内运行srun，避免登录断开结束自己的交互step。

当前只完成脚本/传输SHA/提交检查，尚无GPU分配，未实际验证此作业的交互进入和具体程序。共享1T quota及各实验保存峰值仍需遵守；本作业本身只输出少量启动日志，未上传数据/模型。

## GPU-8A100 36小时对照排队

用户继续授权另提交4卡36小时调试作业，已于服务器北京时间2026-11-12 15:04:39提交1335509/openwam-debug36h，GPU-8A100/QOSgpu_8a100/4GPU/24CPU/240G/1-12:00:00，不固定节点无依赖。沿用相同独立sleep batch，脚本scripts/cluster/debug_4a100_36h_gpu8a100.sbatch，本地/远端bash -n与SHA256=d03e85c55feb1b7225ecda31dd921d1068de9975d4900870bef7a14bd02f30a3均通过。第一次15:05查询PENDING/Priority，StartTime=Unknown，squeue --start=N/A，不能编造排队小时数。原mhan0035调试1334951和训练作业均不改。

计费核查：中心公开《中国科学技术大学超级计算中心收费标准》（2023-11-15版，2024-03-01生效）规定付费排队按[结束-开始]×申请卡数计算，排队不计机时；该条不是按请求最长时限预付全额。取消整个job `scancel 1335509` 会终止作业步骤并释放分配，但存在CG清理阶段，不保证发命令瞬间释放。最终用sacct End/Elapsed/State与中心账单核对，未查询本账户实时账单/特殊计费合同。sleep保留分配仍计运行占卡时长，不要求有GPU计算；只退出交互shell或杀训练子进程不结束sleep batch，不会释放。专用独占按月合同另有收费方式，不能把计时排队规则外推。
参考 https://slurm.schedmd.com/scancel.html 和 https://ustcnet.ustc.edu.cn/_upload/article/files/1d/fe/c3f30c9a4599b17e6f515e3cac5c/5f7107fa-0b82-4913-ae88-e5f9396e16c7.pdf 。

15:05后的下一调度周期：1335509仍PENDING/Priority，squeue --start已给出北京时间2026-11-15 22:00:51，距提交约3天7小时；SCHEDNODES仍null。此为动态预测，可能提前或延迟，不改资源请求或重排作业。

## 2026-11-12 23:16北京时间：1335509等待时间复估

提交15:04:39，实查23:16:23，已等待8.20小时；当前预测11月15日22:33:58，剩余71.29小时/总等待79.49小时。相比初次15日22:00:51仅推迟约33分钟。GPU-8A100展开数组后64个pending项，优先级高于本作业25项，其中9InvalidQOS/10Dependency暂不可运行，当前Resources/Priority共6项（请求GPU总计37张，大部分8卡整节点；不能当严格FIFO第7名）。16节点128GPU均已分配，必须在同节点获得4卡/24CPU/240G并容纳36h。15日22:33:58与gnode14当前一份4GPU/32CPU作业的时限结束一致，仅是排程依据推断，SCHEDNODES仍null，不宣称已锁定gnode14。

当前计划估计还需约2–3天、偏向3天；排队人数不能直接按固定速度折算，依赖解除/优先级/同节点碎片与backfill都影响。没有提交时完整pending快照，不能声称已实测每小时队列消减率。此次没有取消、重提或调整任何作业。依据scontrol/squeue --start/展开pending优先级统计/sinfo；Slurm调度说明https://slurm.schedmd.com/sched_config.html。

## 新增GPU-8A100 48小时调试分配

用户授权再增加同规格4卡48h、待分配后决定实验。已提交1336778/openwam-debug48h，GPU-8A100/QOSgpu_8a100/4GPU/24CPU/240G，TimeLimit2-00:00:00，无节点固定或依赖。服务器北京时间2026-11-13 00:03:58提交，首次查询PENDING/Priority，动态预测2026-11-16 10:55:19，SCHEDNODES=null。
脚本scripts/cluster/debug_4a100_48h_gpu8a100.sbatch由已有36h模板仅调整job名/时限生成，本地/目标bash -n与SHA256=33969efc9f00050c09ba2c10927535f2dd9a35691f50e79df1ecad2c4c503a8f通过。分配后仍是独立sleep batch等待手工程序；从登录节点用 `srun --jobid=1336778 -N1 -n1 -c24 --gres=gpu:4 --pty bash -l` 进入，用完 `scancel 1336778` 释放。48h自实际开始计，未运行具体实验、未验证GPU交互进入。原1335509/1334951/1331386队列及1326656训练均未修改。

## 1335509已实际分配：2026-11-13 02:58北京时间实查

36h调试1335509于11月13日00:05:36在gnode05启动，实际排队9小时00分57秒，远早于此前11月15日的动态预测；截止11月14日12:05:36，查询时剩约33小时。4张A100-SXM4-80GB/24CPU/240G，Slurm全局GPU索引0,4,6,7，step内CUDA与NVML可见索引均重映射0,1,2,3。

已实际通过srun --jobid=1335509 -N1 -n1 -c1 --gres=gpu:4 --immediate=10执行hostname与nvidia-smi，只读步骤退出后batch仍RUNNING。第二次查询四卡均81920MiB总显存、0MiB占用、0%util；UUID依次GPU-e112b90e-4f5e-c4e5-68e8-c16a8d814a7f、GPU-903de3c8-6a8d-abc9-d7ab-3297f977a253、GPU-e1a987af-e00f-29cd-7a74-00bcd7ae7219、GPU-9e20c409-7761-2d39-3ea5-baa5a2a78efd。最初用SLURM_STEP_GPUS过滤NVML只显示一张卡，是全局ID与重映射索引不同，随后查询全部step可见设备明确四张正常；不要当只有一张可用。

当前仅sleep batch等待调试，无模型训练。已验证非交互srun进入及其退出保留allocation，尚未运行具体模型或GPU forward/backward，不能声称训练已跑通。1331386/1334951/1336778仍PENDING，1326656仍运行，均未改动。用户可用文中srun --pty命令进入；36h倒计时已实际开始。

## 2026-11-14T18:04:40.379433+00:00：恢复GPU-8A100原1336778，只保留48h四卡调试分配

用户要求恢复原挂起作业，不指定训练。确认原Slurm存储batch为debug_4a100_48h_gpu8a100.sbatch且只exec sleep infinity；旧三任务watcher3574766实际OPENWAM_ABLATION_JOB_ID=1334951，不关联1336778，未停止它或其他任务。已将1336778 TimeLimit从60h设48h、JobName=openwam-debug48h并scontrol release，回读PENDING/4GPU/GPU-8A100，原ID与SubmitTime2026-11-13T00:03:58保留，无取消重提。释放hold后优先级由调度器重新计算，不能承诺保持旧排队顺位。分配GPU后仅sleep保留资源至时限或scancel，不初始化CUDA/不占模型显存，无自动训练。待获卡可用srun --jobid=1336778 -N1 -n1 -c24 --gres=gpu:4 --pty bash -l进入调试。尚未获卡，不能说已验证计算节点启动。

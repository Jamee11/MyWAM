> 当前有效任务为 **1334951 / mhan0035 / 60h**，已恢复排队。原1336778 / GPU-8A100已挂起，原监督停止。以下保留准备与迁移历史，最新路径见末节。

# Foundation预热与Midtrain：三任务ManiSkill初始化消融

## 2026-11-13：三任务ManiSkill初始化消融，复用1336778（部署中）

用户授权恢复此前GPU-8A100挂起1336778，原48h改60h，同一四卡分配顺序训练两组各2epoch：Foundation→Clean Sidecar1K权重 vs 多仿真midtrain56892。远端扫描包含outputs/maniskill_sidecar、checkpoints、transfers与ckpts；Foundation2K实验仅剩日志，无可加载权重；Clean1K备份存在，24,862,363,126bytes及自身config/tokenizer/norm/contract齐备，已在此前回传中SHA双端核验，不重复上传大文件。

增量配置train_maniskill_three_task_init_ablation_2epochs，复用既有四卡GAS mean修复/Sidecar架构/Guide.5、mix.5、ramp1000/PatchWAM与LR1e-4、Sidecar5e-5/cosine5%warmup；同bs32acc2/global256、seed42。两组fresh optimizer/scheduler/counters，不重复WAM冻结预热；同100步WAM过渡（沿用41744配方）。唯一计划差异为初始权重及输出路径。通过既有manifest过滤构造pick_cube/pull_cube/push_cube train6000，不复制RGB/numeric，不纳val/test，保留全部训练域及原train-only norm：913391原始窗口补齐913408，每组7136updates/14272micro。每5000更新完整state、保留最近1份及最终权重；输出隔离。原数据与默认配置不改。

修改范围：新增configs/train_maniskill_three_task_init_ablation_2epochs.yaml、scripts/prepare_maniskill_three_task_manifest.py、scripts/cluster/launch_maniskill_three_task_ablation.sh、scripts/cluster/maniskill_three_task_ablation_job1336778.py和tests/test_maniskill_three_task_ablation.py。准备文件先本地，再部署独立.experiments/maniskill_three_task_init_ablation_20261113；无模型核心改动。3项测试确认精确任务/train筛选/统计保持、两组先后顺序、第一组失败不跑第二组，shell语法通过。新watcher复用原sleep batch，每60秒等分配；通过远端数据/入口预检后才release，不另提job、不取消原job，其他训练不动。

解释与风险：此对照比较两个已有初始化流程，Foundation组额外经过Clean1K Sidecar预热，midtrain也有其自身训练历史，不是只改变单一数据变量的严格因果结论。按上一轮77.4h×子集窗口比例估计每组26.5h、总53h，60h约7h余量，不保证吞吐不变。当前远端quota563/1024GB，完整state写入峰值仍需观察，不清理用户产物。普通训练step退出后原batch保留分配至时限；登录节点重启会丢失后台watcher，真实GPU与完整状态恢复待验。实际激活与队列证据后续记录在专门实验文档。

## 已完成部署：2026-11-13T09:57:59UTC

远端READY与实际两种launch --cfg job --resolve均通过；6000条/913391原始/913408补齐/7136updates/14272micro、18个任务×域真实video/action80/EA130窗口、仅前10个action有效、两来源140Sidecar张量及norm一致、合并后架构字典相同、无额外WAM/隔离冻结、GAS mean源码存在均通过。源1K实际最后micro2000/opt1000。2K目录仅达到383optimizer，未保存权重；原1K目录权重已清理，但export备份仍完整，自身配套齐全。不存在把2K配置目录当作2K模型的情况。

已将原1336778 TimeLimit改2-12:00:00（60h）、JobName ms-init3task-pair并release，PENDING等待调度。JobId/SubmitTime/TRES/Partition/Command及原batch脚本字节前后相同，无取消或新sbatch；因解除hold，Priority/EligibleTime由Slurm重新计算，不承诺原优先级不变。后台watcher3433870已存活，状态Waiting for allocation。获卡同allocation先foundation_warmup1k，成功且14272权重存在才启动midtrain56892；两组结束或普通失败后原sleep batch继续保留资源至时限。当前尚无两组GPU更新，不称实验已训练。

激活证据本地outputs/transfers/maniskill_three_task_init_ablation_20261113/remote_activation.json；目标同目录activation.json、READY.json、两组实际入口yaml及warmup_scan.json。package SHA256=7f76334fd47b747385ca6e593ba6d25247f80ddf407ebbe96ca3337dd2cc2972。新代码未修改任何既有模型/训练器/reader逻辑，只新增配置/子集清单/launch及队列监督。

## 路径、日志与恢复

远端根目录`/home/mingfeihangroup/xiaoming/projects/OpenWAM`：

- 子集清单：`datasets/maniskill_train16k_rgb_only_20261107/manifest.pick_pull_push_train_20261113.json`，和原数据同目录，仅增11MB清单，不复制数据。
- 隔离代码：`.experiments/maniskill_three_task_init_ablation_20261113`。
- 监督/状态：`outputs/maniskill_sidecar/three_task_init_ablation_job1336778/{watcher.log,watcher.pid,status.json}`。
- 两组stdout：同目录`foundation_warmup1k.log`与`midtrain56892.log`。
- 各自训练产物：同目录`<组名>/runs/<timestamp>/`，最终`checkpoint_step_14272.safetensors`，最近完整state为`accel_state_step_10000`（5000optimizer）及tokenizer/norm/config/contract/各rank metrics。两组同名ckpt在不同目录，不互相覆盖。

手动恢复应先确认没有仍在运行的同组step/监督，避免重复发起；原job仍有剩余时限时可以使用相同组别launcher：

```bash
srun --jobid=1336778 -N1 -n1 -c24 --gres=gpu:4 --immediate=60 \
  bash /home/mingfeihangroup/xiaoming/projects/OpenWAM/scripts/cluster/launch_maniskill_three_task_ablation.sh foundation_warmup1k \
  training.finetune_ckpt_path=null training.resume_ckpt_path=<该组原run绝对路径>
```

保持bs32acc2和原2epoch总预算，不额外加2epoch；先前保存之外的更新不能恢复。源slot是普通sleep调试batch，停止完整job会释放分配；若只更改训练进程应停具体训练step而不是整个1336778。重启watcher之前需确认没有旧监督和在途训练，当前监督不会自动跳过已完成第一组重新恢复第二组，避免盲目重启导致重复训练。

## 2026-11-13：三任务消融转到mhan0035原1334951（部署中）

用户明确要求挂起GPU-8A100的1336778，把完全相同两组串行消融转到原mhan0035挂起的1334951并恢复排队；沿用刚确认的60h、4GPU/24CPU/240G。训练来源/6000条三任务/7136updates每组/Guide/PatchWAM/梯度平均/LR/seed/state策略均不变，复用同一冻结代码与数据，不重新上传大权重。

最小修改共享队列监督：增加OPENWAM_ABLATION_JOB_ID环境选择，默认1336778保持原行为，目标指定1334951，输出自动独立three_task_init_ablation_job1334951；未复制第二套训练逻辑。4项测试通过，新增环境选择/输出隔离测试，其余筛选、先后和失败阻断不变。部署先确认两job均PENDING，再hold旧job并仅停止cmdline已核实的旧watcher3433870；新job两种真实入口配置检查通过才启动新监督并release。保留新job原ID/SubmitTime/TRES/Partition/Command/存储batch，时限由72h降为用户指定60h。解除hold会重新计算Priority/EligibleTime，不承诺保留旧排队顺位。

未改动正在训练的1331386、其后续π0.5计划或1335509；原sleep allocation结构保留，正常训练step退出后可换程序至原deadline。正式新job GPU启动/吞吐、60h是否足够、state峰值和恢复仍待实际运行；登录节点后台监督仍有重启丢失边界。源1K额外Clean预热与midtrain历史不同的解释限制不变。激活证明后续附在原专门实验文档。

## 已完成迁移：2026-11-13T10:08:33UTC

1336778在确认PENDING后已hold为JobHeldUser，已核实cmdline后仅终止旧队列watcher3433870，没有停止任何训练或取消job。目标1334951保留原mhan0035/4GPU24CPU240G/SubmitTime2026-11-12T12:08:02/Command/存储batch字节，TimeLimit设置60h（2-12），改名ms-init3task-pair，已release/PENDING。新监督3574766带OPENWAM_ABLATION_JOB_ID=1334951，已确认存活并等待分配。目标两来源真实--cfg入口验证输出目录含新job号、2epoch/acc2/主干预热0；4项测试通过。训练数学、源模型和数据均未改变，无新GPU验收。

激活证据：outputs/transfers/maniskill_three_task_move_job1334951_20261113/remote_activation.json；目标同名transfers目录activation.json及前后job/batch。package SHA2b6e8ac1b5bd7f0664b78d06f6651517c943df8b1d067d738c161c1814def038。旧1336778仍保留作业号但不会自动获卡开训，之后release前须明确是否恢复监督，避免重复实验。新job的排队优先级随解除hold重新计算，不以较早SubmitTime保证更早开训。

当前有效输出/日志：远端OpenWAM/outputs/maniskill_sidecar/three_task_init_ablation_job1334951/，内watcher.log/watcher.pid以及foundation_warmup1k.log、midtrain56892.log和各组runs/<timestamp>。旧1336778路径仅历史，后续训练与回传以1334951为准。若手动恢复，原文中的--jobid与路径应使用1334951；launcher和两种stage参数不变。

## 2026-11-14T18:04:40.379433+00:00：恢复GPU-8A100原1336778，只保留48h四卡调试分配

用户要求恢复原挂起作业，不指定训练。确认原Slurm存储batch为debug_4a100_48h_gpu8a100.sbatch且只exec sleep infinity；旧三任务watcher3574766实际OPENWAM_ABLATION_JOB_ID=1334951，不关联1336778，未停止它或其他任务。已将1336778 TimeLimit从60h设48h、JobName=openwam-debug48h并scontrol release，回读PENDING/4GPU/GPU-8A100，原ID与SubmitTime2026-11-13T00:03:58保留，无取消重提。释放hold后优先级由调度器重新计算，不能承诺保持旧排队顺位。分配GPU后仅sleep保留资源至时限或scancel，不初始化CUDA/不占模型显存，无自动训练。待获卡可用srun --jobid=1336778 -N1 -n1 -c24 --gres=gpu:4 --pty bash -l进入调试。尚未获卡，不能说已验证计算节点启动。

## 2026-11-15 06:13 CST：第一组完成并自动接续第二组

1334951/Foundation+Clean1K预热→pick/pull/push三任务Guide+PatchWAM2epoch，4rank全部14272micro/7136updates，训练计时28:31:07，05:25:22最终14272保存日志完成。权重24862363126bytes，safetensors header与全部data_offsets长度一致，140个Sidecar参数；仅检查文件结构，未进行SHA回传或闭环评测。最终loss_total≈.12543。原10000与最终14272均存在。第二组midtrain56892于05:29:30自动启动，06:13四rank357micro/178updates，loss_total≈.16599，预计剩约28h；先保持运行，待最终与评估再比较两初始化。Pi05 ManiSkill同期约8970/20870更新，剩24h左右，尚未完成；1339462及1336778仍排队。

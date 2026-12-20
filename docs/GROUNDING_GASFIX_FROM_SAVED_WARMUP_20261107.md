# Grounding Guide：已有2K权重起点、GAS修复联合10epoch

记录时间：2026-11-07T09:15:50.305919+00:00。本轮用户明确授权使用之前Grounding目录下已有warmup2K checkpoint，在SSH A100提交完整joint10epoch，开启Grounding Guide、PatchWAM及梯度平均修复。

## 上一版实际流程

已读取本地与远端保存config、train_sidecar_grounded_two_stage.sh及源checkpoint。旧1310504：Foundation→Sidecar-only full-backward预热2000 optimizer updates→仅重新加载权重、新optimizer/scheduler/counter→joint完整10epoch21480更新/42960micro。预热额外计入，两个阶段合计23480更新，不是总10epoch包含2K。旧Grounding warmup本身未启用guided read；joint才启用指导。本轮复用完全相同的既有2K初始化，不重新预热、不恢复旧optimizer状态。

## 本次配置与提交

- 作业：1320628；分区mhan0035，单节点4×A100，CPU32，不固定节点，无依赖，独立输出。
- 预热权重：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11/checkpoint_step_2000.safetensors`；24,862,363,126 bytes，step2000完成标记/实际尺寸/header长度一致，2229 tensors、140 Sidecar tensors。
- 新配置：`configs/train_sidecar_grounded_gasfix_warmstart_4gpu_10epochs.yaml`；直接继承原Grounding joint模型/数据/训练配方，仅独立输出与keep-last2，并明确完整10ep/不resume/无max_steps或提前停止。
- 启动器：`scripts/cluster/sidecar_grounded_gasfix_warmstart_clean50.sbatch`。
- 起点：weights-only；fresh optimizer/scheduler/counters，backbone_warmup_updates=0、isolation_warmup_updates=0，从联合第0步允许WAM/Action与Sidecar更新，不重复Sidecar-only预热。
- 4×batch32×acc2=global256；BF16/ZeRO2；主干/Action峰值1e-4，Sidecar5e-5，未上调LR。
- 新联合阶段重新执行5%标准LR warmup，约1074更新/0.5epoch；后续95%cosine衰减。当前原scheduler共用eta_min=主LR×.01=1e-6，不是固定LR；此LR预热与Sidecar-only2K是两件事。
- Grounding guided read：enabled、strength=.5、uniform_mix=.5、ramp_updates1000；原PatchWAM增强、EA损失与相机/80D动作合同保持。
- 保存：每5000参数更新与最终21480，保留最近2份中间checkpoint；不保存optimizer/ZeRO/RNG等训练大状态。
- 新源码：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/.experiments/grounded_gasfix_warmstart_20261107`；从已修复GAS且正在运行的旧独立snapshot复制，排除cache，未修改原1319438、旧Grounding/Baseline代码或作业。
- 输出：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628`；日志项目根`slurm-openwam-grounded-gasfix10ep-1320628.out/.err`。

## 验证与边界

本地18项、目标18项CPU配置/GAS单测均通过，SBATCH语法通过，交付包与三个新增文件SHA256核对一致。新配置model/dataloader与旧Grounding完全相同；training仅输出/保留数不同，完整10ep、LR、标准warmup和不重复2K的契约已测试。

真实四卡GAS数值证明已在运行中的1319438通过：acc1=1.0、旧acc2=1.9988087703918338、修复acc2=0.9994043851959169、修复acc4=0.9977106933183826。新snapshot与该来源的trainer/GAS helper/probe及两个核心Sidecar文件SHA均相同；复用此证明，不在新作业重复GPU探针或10步短训，直接正式训练。该证据是小模型真实DeepSpeed/ZeRO2/BF16梯度和一步更新比较，不是本轮完整模型或成功率验证。

**旧2K本身仍为sum语义，本轮只修复之后joint的平均梯度。** 此为用户明确选择，便于与旧Grounding使用相同初始化比较；不能称整个预热+联合流程都从零使用mean。GAS修复不改变global batch或相对EA权重，不预言修复后必然提高SR。

截至`2026-11-07T09:14:30.621740+00:00`，Slurm：

```text
1320628|openwam-grounded-gasfix10ep|PENDING|gres:gpu:4|(Resources)
1319438|openwam-patchwam-gasfix10ep|RUNNING|gres:gpu:4|gnode06
```

新任务PENDING/Resources，尚未出现生产step或GPU模型重载，不能称已开始训练；既有1319438继续运行。本线程若新任务获配共8卡，无额外重复提交。

## 后续

等待Slurm分配4卡；获配后查看所有rank真实optimizer更新、有限loss/grad norm、实际配置起点与联合状态，不重复短训。10000/15000中间checkpoint可按统一Full10/Clean/Randomized任务清单评测，最终21480比较；训练loss和文件完整性不替代闭环成功率。原15000/21480历史模型和现有评测服务不改。

本地证据：`outputs/grounded_gasfix_warmstart_setup_20261107/`中的submission.json、source_validation.json、target_tests.log、job_status.json、LOCAL_SHA256.json及部署脚本。远端同名交付记录在项目transfers/grounded_gasfix_warmstart_20261107。


## 2026-11-07T09:18:11.681526+00:00：当前方案优先级复核（仅讨论，无作业变更）

当前提交方案本身就是已有2K weights-only初始化后额外完整joint10epoch；若用户所说“2K后直接续接10epoch”指不再训练Sidecar-only2K，则与当前相同。若指保留预热optimizer/scheduler/counter，则是另一变量；现有2K只作为模型权重起点，不含可精确恢复的训练状态。当前新optimizer还避免把旧sum语义的动量历史带入mean联合训练，标准5%LRwarmup仍保留。现有成功Grounding联合流程本来也重置了optimizer/scheduler，因此优先保持当前方案，不改为额外warmup或同run延续，不同步增大LR。

优先事项：使用同协议比较旧Grounding15000与21480判断最佳阶段；新mean Grounding联合训练在已有每5000更新checkpoint中优先比较10000/15000及最终，不将最终必然更好当假设。与旧Grounding相同起点/增强/LR/指南，只改变joint GAS语义；与Foundation从零修复预热的基础Sidecar实验应区分预算与起点，不能当纯Grounding开关对照。若后续表明训练后期Randomized下降，优先选择中间模型/缩短或调整后段LR，不能仅据总分上调峰值LR；LR1.25倍依然是次级独立分支。保留当前已提交任务，不启动额外分支，不承诺GAS修复必然提分。


### 2026-11-07T09:36:32.865569+00:00：用户授权停止无Guide实验，优先运行Grounding修复版

已核对squeue任务名：1319438无Guide GAS修复版RUNNING，1320628 Grounding warmstart修复版PENDING。按用户明确授权执行scancel1319438，仅停止自有此任务、不删除其输出；现1320628已获gnode06/4GPU并RUNNING，日志四rank正在从grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11构建自包含模型，尚未核验真实optimizer step。其已有2K权重/newoptimizer/joint10epoch/Guide/PatchWAM/GAS mean/LR不变，不新增重复作业。本线程现只跑这一组4卡。两份10000 checkpoint既有SFTP队列和后置校验继续，不因资源切换停止；尚未全部回传完成。证据outputs/grounded_gasfix_warmstart_setup_20261107/prioritize_grounding.json及priority_switch_terminal.txt。


### 2026-11-10T02:56:46.192045+00:00：15000更新checkpoint回传评测包

按用户要求，通过原SFTP会话回传至outputs/1110-robotwin-grounding-gradient-recovery。远端1320628仍训练，当前只保留15000；导出同文件系统硬链接保护权重，复制tokenizer/config/norm/contract及原complete marker，四rank metrics/Slurm日志按UTC2026-11-10 02:54:52起制作快照，随后逐文件SHA清单。17文件共25,036,716,054bytes，不含optimizer/state，不改训练配置/作业。先下载15000再传配套，支持.partial续传，逐文件SHA通过后正式命名；下载已启动，尚未宣称完成或本地GPU评估。进度与完整性依据目标transfer/status.json、source_inventory.json、最终SHA256SUMS。


2026-11-10 14:11 UTC：用户授权追加最新ckpt回原1110目录。实查1320628=20931/21480、1326656=6174/20872；RoboTwin当前最新20000，最终21480尚无。创建独立step20000源硬链接/日志快照与SHA清单，SFTP续传校验流水线tmux robotwin20000-transfer-1110启动；本地保留15000与原日志，新日志/launch存step20000子目录，复核共用config/tokenizer/norm。状态见transfer/step20000/status.json，未校验完成不发布权重。原训练不改。


2026-11-10 UTC：最终21480回传完成。1320628远端COMPLETED/0:0（北京时间11月11日00:12:16），最终原marker/24862363126byte权重与配套17项均SHA通过，路径outputs/1110-robotwin-grounding-gradient-recovery；新完整日志在training_logs/step21480，原15K/20K保持，根SHA清单合并三阶段。导出完成作业元数据使用sacct（scontrol完成后已无job，初次导出失败证据保留）；不放宽权重校验，不传optimizer/state。此处只证明迁移/完整性，未GPU评测最终SR。

最终21480回传验收时间UTC2026-11-10 19:45:51；累计三阶段SHA清单37个独立路径。最新权重可用于后续本地评估，本次未启动其GPU模型。并行OpenPI环境任务在独立/remote-home/jinminghao/openpi推进，未改动OpenWAM模型/训练环境。

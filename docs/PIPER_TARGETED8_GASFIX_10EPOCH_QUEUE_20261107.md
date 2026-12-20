# Piper21952：八任务定向微调与空闲四卡监督（2026-11-07）

记录时间：2026-11-07T16:05:38.772022+00:00。用户授权从已完成Piper两epoch的精确21952权重继续在指定子集微调，PatchWAM、修复GAS、5–10epoch，并等待任意4卡。最终采用10epoch，5epoch保存供对照。

## 任务与历史评估

历史结果源：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/piper21952_full100_after_patch_20261104/eval/state.json`。各任务两域各100条，均为complete条件；这是21952旧GAS模型的历史结果，不是本轮新训练成绩。

|任务|Clean|Randomized|
|---|---:|---:|
|place_container_plate|99/100|99/100|
|place_mouse_pad|92/100|79/100|
|stack_bowls_two|89/100|93/100|
|stack_blocks_two|97/100|94/100|
|shake_bottle|96/100|98/100|
|pick_dual_bottles|99/100|95/100|
|pick_diverse_bottles|76/100|77/100|
|click_bell|100/100|100/100|

助手初拟排除76/77的pick_diverse_bottles，用户指出该成功率不算低后保留全部原7项，再加入click_bell，共8项；shake_bottle原已存在，不重复加入。没有任务被排除。不依据评测成绩剔除单条训练数据；训练仍只用原train，不能将定向选择后的成绩外推全35/50任务或作为未经选择的标准总体结果。

## 数据与训练

- 原归档：datasets/multisim_sidecar_archive_v2_20261025；独立子集manifest：`/remote-home/jinminghao/OpenWAM/datasets/multisim_sidecar_archive_v2_20261025/manifest.piper_targeted8_train_20261107.json`。
- 只引用原train且selected_for_midtrain记录，2153条，271149窗口，补211至271360；原文件不复制不重建，不含val/test。
- 每卡bs32×4×acc2=global256，每epoch1060updates/2120micro，10epoch10600updates/21200micro。
- 源：`/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_21952.safetensors`。weights-only初始化，fresh optimizer/scheduler/counters，不恢复旧GAS optimizer。
- 源模型与数据合同保持：完整Sidecar、三tap7/15/23、主任务Action+Video权重1，EA scale.5/原分项权重、双臂80D槽0:10/34:44、原next-achieved absolute EEF、三视图、原归一化；没有引入Grounding-guided Read、额外增强或速度kernel。
- 完整PatchWAM开启，普通ColorJitter关闭；WAM/Action1e-4，Sidecar5e-5，5%LR warmup+cosine，无2K WAM延迟更新/隔离、无额外WAM LR ramp/EA退火/head-only。
- Shared trainer使用版本条件GAS mean修复。旧源模型是sum语义，本轮修复+新增训练，不能将效果变化单因果归为一个trick。
- save_steps10600micro，分别第5epoch更新5300、micro10600，以及最终第10epoch10600updates/micro21200；完整state按现有save策略保留，独立输出。
- 预计GPU训练约39–40h，按近期约13–13.6秒/更新外推，不含等待/启动/探针/保存；不是已测本轮吞吐。

## 监督程序与提前准备

- 监督器scripts/supervise_piper_subset.py，PID1273023，start_ticks=3415867085。
- 输出：`/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_patchwam_gasfix_10epochs_20261107T160207Z`；pointer：outputs/piper_sidecar/current_targeted8_10epochs.json；实时以根status.json为准。
- 先对21952完整权重做SHA256和顺序读取，预热CPU文件页缓存；子集索引、配置和真实增强样本已提前CPU验证。cpu_ready.json明确范围：不是已建立四rank模型，模型重建在选卡后执行。
- 每10秒查8卡，选择任意4张A100≥75GiB总显存、free≥70000MiB、util≤10%，连续两次选中相同卡后才启动。不会停止其他作业或抢占已有GPU。
- 选卡后先用同runtime运行现有四卡ZeRO2/BF16 GAS1/旧2/修复2/4梯度及一步更新探针，失败不启动正式训练。probe后再检查空闲，若变动返回等待；CPU权重缓存不代表GPU资源已预留。
- 成功后用动态CUDA_VISIBLE_DEVICES直接torchrun四进程现有Piper入口；新PIPER_DIRECT_START=1选择原通用finite metrics writer，保留Piper.save_assets部署合同。原默认仍formal/固定0–3路径不变。
- 不设置本机旧EA_HANDOVER_DIR/前序marker，避免固定GPU0–3或旧等待条件误用；probe输出gradient_check/verification.json，正式train.log/runs/*/metrics_rank*.jsonl。
- 新根唯一supervisor_launch.json与launch.json记身份；当前队列只启动一次，不操作已经搬往另一台服务器的ManiSkill续训。

## 已完成检查与未验范围

21项CPU测试通过（3.05秒）：任意4空闲选卡、busy/小显存拒绝、连续观察、probe失败不训练、默认/直启入口分流、GAS版本范围/平均/不重复缩放、既有接续。真实8任务×base/fresh共16个增强窗口读取成功，动作32×80两臂mask、9帧/EA/finite/norm一致，dataset长度和原train归属通过。源checkpoint2229tensor含140Sidecar，header长度完整；源cfg保持。

尚未实际拿到四卡，新的GPU probe/完整模型首步/完整保存/闭环效果待验。模型加载阶段仍可能因并发占卡失败，程序失败会记录日志，不会擅自停止外部任务。


### 2026-11-08T09:00:07.467440+00:00：用户授权重新等待，修复pre-update OOM重试并核查Guide兼容性

此前1273023首次四卡probe passed：旧acc2范数1.998809、修复2 .999404、修复4 .997711；随后GPU4–7正式VAE前向OOM且未记录任何optimizer更新，进程退出后没有重试。原日志保留，未将其解释为GAS数值失败。

本轮supervise_piper_subset新增独立attemptNNN目录保存各次config/trainlog/launch/probe/runs；仅训练日志明确OOM且所有metrics无正optimizer_step时重新等待，probe资源OOM也等待。数值或配置失败、已更新后的失败仍终止，不悄悄从21952重置已有进度。空闲门槛改76000MiB/util<=10%连续两次（总显存仍A10080G），不停止任何已有任务；无资源预留能力，检查后仍可能被其他作业占用，重试处理该竞态。38CPU测试通过（9.01s），含完整OOM返回等待再启动路径、独立日志/默认入口/GAS/Guided strict加载/梯度路径。

新监督器1316194，根/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_patchwam_gasfix_10epochs_retry_20261108T085934Z；原8任务/2153train/10epoch10600updates/PatchWAM/GAS mean/LR/统计/保存不变，source21952不变，当前waiting_for_four_idle_gpus，不是正式开训。source_snapshot/preflight与旧失败目录保持。

Grounding Guide分析：guided_read_enabled/strength/uniform_mix/ramp均为配置属性，grounding_read_bias由现有预测grounding生成，不新增学习参数；既有测试严格加载旧→新且strength0时forward/loss/RNG/梯度一致（FP32/BF16），active时后两tap关系/plan读取受前tap grounding引导，保留uniform mix，Action梯度可到grounding head。故可加载当前Piper21952开启Guide做weights-only微调，无需重做Sidecar；推荐既有strength.5/uniform_mix.5/ramp1000从0平滑接入，不能保证Piper闭环提升或照搬Aloha收益。当前排队实验未启用Guide，本轮用户仅询问可行性，未擅自叠加。若后续授权，须在新实验明确修改配置并保持数据/预算等对照，推理配置也需保留Guide。


### 2026-11-08T09:02:01.713065+00:00：用户明确授权八任务Piper21952开启Grounding Guide微调

只停止尚无attempt/无GPU更新的旧等待监督1316194（命令与startticks核对），保留旧目录，替换为独立/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z。新监督PID1317213，same 8tasks/2153train/1060updates每epoch/10epoch/10600updates，bs32×4×acc2/global256，PatchWAM、GAS mean、LR/5%标准warmup/归一化/动作/三视图、5&10epoch保存保持；精确21952 weights-only/fresh optimizer，不重复2K预热。唯一算法配置新增grounding_guided_read enabled=true/strength.5/uniform_mix.5/ramp_updates1000，从0平滑启用，推理保存相同Guide配置。

配置对照断言除Guide和输出路径外完全相同，实际CHECK_ONLY解析通过；16项Guide CPU回归通过9.56s，含旧权重严格加载/零strength forward/RNG/梯度等价及active关系/Plan Read梯度路径。不新增训练参数、不重初始化Sidecar，不用GT做推理输入。新队列先CPU文件预热，再等任意4卡≥76000MiB且低利用，四卡GAS probe先验后才launch；pre-update OOM保留attempt返回等待。当前新GPU模型/实测更新/Guide长期Piper闭环收益仍待验，不能把Aloha收益外推，颜色prompt与强增强语义风险仍未解决，本轮不擅自同时改变增强。

### 2026-11-08 18:33 UTC：GPU7 遗留占用清理

GPU7 空闲利用率0%但占用45182MiB，NVML报告已不可见的父PID1276635。扫描当前容器设备句柄发现PID1277158/1277163，均PPID=1，命令精确属于已于2026-11-07失败退出的 targeted8_patchwam_gasfix_10epochs_20261107T160207Z 训练；旧status.json为failed/returncode1。仅对这两个孤儿数据加载进程发送SIGTERM，随后两PID退出，GPU4–7各降为1MiB，占用释放；未重置GPU、未停止现有训练/模型服务。说明本次残留是孤儿worker持有设备句柄，而非必须重启驱动的证据。既有Guide四卡监督1317213已识别4/5/6/7均可用，沿用原配置自动排队启动；此刻尚未以optimizer更新验收训练成功。

### 2026-11-09T12:36:40.235017+00:00：续训进度与明显降速

四rank约micro9219/optimizer4609，43.48%，未到5epoch/5300更新首存；最新loss有限、Guide strength0.5。近100微步均值约16.04秒（近20/50同约16秒，非单次异常），此前稳定约6.6秒，约慢2.43倍。GPU4–7总占用约74.3/74.4/74.4/73.4GB，而本训练NVML PID2424961–2424964占用仍约65.4/65.4/65.4/64.5GB，各卡有约8.9GB额外占用，当前NVML进程列表未显示其归属。额外占用与降速相伴，不据此确认具体作业或唯一瓶颈；未终止其他进程。按新速度剩余约53小时，若恢复原速度约22小时；原结束预测须更新，首存按当前速度约6小时后。下一步继续观察资源/步速，未经归属核实不清理未知作业。

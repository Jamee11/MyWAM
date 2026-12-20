# 原始midtrain后1epoch20872 GPU7/5901部署

用户2026-11-12明确指定原始checkpoint，不是1109续训noguide。源outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors，本次独立重算SHA62d66aea890035c98acd20728f6ff134e9bd6ea0368c8bd460f3934cfefc8eb8。复用11月4日已验证单臂部署目录，samefile确认源权重硬链接，原训练配置和统计不改。部署副本EEF10/front+wrist/80槽位网络/原token，10步BF16、CFG1、无compile/cache，完整GPU7单卡、0.0.0.0:5901。

独立目录outputs/real_robot/maniskill_original1epoch20872_gpu7_20261112T070736Z。start.sh可重启，supervise.py保持Popen父进程并记录exit.json的returncode/signal，不自动重启；process.json记录实际PID1030883/父1030872。独立验收acceptance.py后台等待最多24h，服务ready后检查SHA/GPU7/401与3次原始HTTP回放/有限32x10/重复一致/原图请求响应准确落盘，结果见deployment_acceptance.json和acceptance.log。验收失败保留堆栈，不伪报ready。不连硬件。

启动时GPU7空闲37313MiB，5901未监听。CPU加载期间另一项外部多卡作业GPU7占用约20GiB，空闲降至约16GiB；NVML独立进程归属核实，非本模型GPU加载。当前CPU已完整loaded，等待30GiB门槛，每15秒重查，容量恢复后自动继续。此刻未监听/未验收，不能称已部署成功。未终止其他作业，未更换GPU。当前显存看nvidia-smi，服务ready看实际health/manifest和验收，waiting_status为07:14快照并非实时监控。

手眼未使用、物理TCP/实际推面/视觉域差和失败恢复等问题仍未解决；此次只切回旧模型部署，不改模型/客户端/坐标变换，不作真机成功率结论。公网映射未验证。

## 07:28 UTC 更新：用户授权分卡，实际验收通过
单卡等待服务1030883与其验收进程已TERM，仅本实验；退出证据保留。新独立目录outputs/real_robot/maniskill_original1epoch20872_split7_0_20261112T072126Z，模型1036667/常驻父1036662，GPU7主体/GPU0 T5、5901真实监听。GPU_IDS=7,0，model_device cuda:0、text_encoder_device cuda:1逻辑映射已核。复用原分卡实现，min-free15/max15.25GiB/T5门槛11GiB；原权重SHA62d66aea…c8eb8、原单臂stats/token/10BF16/CFG1/eager/no cache保持。
三次真实HTTP回放输出有限32x10，原11月4日push/pick输出逐元素一致（maxabs0），重复输入一致，认证401/200及双图/请求/响应准确落盘通过。首5.93秒、暖1.78/1.67秒。部署验收deployment_acceptance.json、进程process.json、重启start.sh、运行server.log。其他作业未停，未向硬件发送动作，公网映射未复验，真机成功率和TCP/视觉问题仍未决。probe默认期待1109续训SHA，切回本权重须显式--expect-sha 62d66aea890035c98acd20728f6ff134e9bd6ea0368c8bd460f3934cfefc8eb8。

## 2026-11-23 在 L20 恢复原始 20872

复用此前真机验证的原始 Midtrain → 1 epoch Sidecar 权重及配套归一化文件。部署使用 L20 GPU 6 单卡，沿用 5901、原认证及单臂 EEF10 接口。服务使用双图输入、32 步动作块和 10 步 BF16 去噪，CFG 为 1，关闭 compile 与 DiT cache。

本轮目录为 `outputs/real_robot/maniskill_original1epoch20872_gpu6_20261123`。启动时 GPU 6 上的 Full No-PatchWAM 仿真仍在收尾，监督程序等待其 2,000 条结果验收后接续。`status.json` 记录服务阶段，`server.log` 记录模型加载，`deployment_acceptance.json` 记录本机 HTTP 回放验收。回放使用历史请求，服务端不接入机器人执行动作。

16:42 UTC 按用户要求取消这台 L20 上的 ManiSkill 等待项，监督程序在启动模型前退出。部署副本重新计算的 SHA256 与 11 月 12 日记录一致。L20 改排队部署 Piper 21952，ManiSkill 由用户在另一台共享盘机器启动。

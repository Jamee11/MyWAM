# ManiSkill 20872 → Grounding Guide 续训1epoch（2026-11-09）

用户授权从之前ManiSkill首轮1epoch最终20872权重开启Guide再训练1epoch，申请GPU-8A100单节点4卡、48小时；不是从刚取消的midtrain56892实验续训，也不是等待当前无Guide续训完成后加载其最终权重。

- 作业：1326397，提交UTC 2026-11-09 09:15:37（北京时间17:15:37）。当前PENDING/Priority，Dependency=null，未绑定节点。
- 来源：`/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_source20872/checkpoint_step_20872.safetensors`。
- 独立源码：`.experiments/maniskill_continue20872_grounded_20261109`，从已验证midtrain56892 Guide快照复制（排除outputs/cache），只新增配置和sbatch，模型/trainer/helper与旧快照逐字节一致，trainer仍调用scale_loss_for_backward。
- 配置：`configs/train_maniskill_continue20872_grounded_1epoch.yaml`。原Sidecar + PatchWAM，Guide strength0.5 / uniform_mix0.5 / ramp1000，4×batch32×acc2/global256，GAS mean修复，学习率主干1e-4、Sidecar5e-5，5%LR warmup + cosine。
- 沿用已完整校验的RGB-only train16K数据，不重复上传数据/源权重。原数据颜色指令与强外观增强可能冲突的风险保持未决，本次不同时改变增强。
- weights-only初始化，新建optimizer/scheduler/counter，无重复Sidecar-only warmup。新增10436次更新（20872 microsteps），约39–40小时训练估计，48小时为硬时限，余量约8小时，不保证无超时。
- 每5000 optimizer updates保存（文件名10000/20000为microsteps），最终checkpoint_step_20872.safetensors；keep_last_k_ckpts=2，不保存完整optimizer训练state。
- 独立输出：`outputs/maniskill_sidecar/continue20872_grounded_job1326397/runs`。
- 日志：`slurm-openwam-ms-guide1ep-1326397.out/.err`。
- 本地Hydra继承配置解析与bash -n通过；远端解析结果/新增文件SHA和核心源码一致性断言通过。第一次部署验证脚本因系统python3缺yaml而在提交前退出；改为venv内解析并输出JSON后成功，仅提交一次。没有改动训练环境或核心代码。
- 证据：远端`transfers/maniskill_continue20872_grounded_20261109/submission.json`与`resolved.json`；本地同名outputs/transfers目录保存部署脚本。

截至2026-11-09T09:16:25.703166+00:00：新实验尚未GPU启动，实际显存、更新、保存和成功率未验证；不影响1320628/1320986，1324248保持取消。下一步等待调度时间并在开跑后检查四rank更新、有限loss和保存。

北京时间2026-11-09 17:16:33再次查询：Slurm预测StartTime=2026-11-11 01:09:02（北京时间），约31小时52分钟后；当前仍PENDING/Priority。该预测会随提前结束、资源预约和队列变化调整，不保证准点。

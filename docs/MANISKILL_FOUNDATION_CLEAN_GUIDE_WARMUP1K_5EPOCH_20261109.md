# Foundation → Clean ManiSkill：1K预热＋5epoch Grounding Guide

记录：2026-11-09T11:40:53.955034+00:00。用户授权两阶段只使用Clean，在mhan0035单个Slurm作业顺序执行；先提交新作业、核对队列顺位，再决定是否结束旧1326551。

- Foundation checkpoint_step_154000，新Sidecar；不加载旧含Random预热权重。
- manifest：datasets/maniskill_train16k_rgb_only_20261107/manifest.clean4000_train_20261109.json。从已验证train16K清单筛group=maniskill_franka/split=train/domain=Clean/selected_for_midtrain；8任务各500条，总4000，666699窗口，补齐666880。所有4000条media/numeric存在、norm SHA通过，无复制图片/动作，无val/test。
- 保持之前训练方案：4×32×acc2/global256、GAS mean、PatchWAM、Guide strength.5/mix.5/ramp1000、原绝对EEF与归一化。归一化沿用完整训练集统计（包含Random的统计），不称所有数据派生信息均未见Random。增强改变颜色而不更新prompt的未决风险仍保留。
- warmup：正常前向/反向/Read-Refine-Write，只跳过WAM optimizer step，1000次更新/2000微步；stop_after_optimizer_updates1000、save_optimizer_steps1000。scheduler保留Clean5epoch horizon13025及5% warmup，不在1K提前衰减到底。
- joint：warmup成功保存唯一checkpoint_step_1000后精确加载，fresh optimizer/scheduler/step0，不重复WAM延迟；完整5epoch，13025更新/26050微步；Guide仍开启并按新计数ramp1000。
- 总14025更新，按约13.2秒/更新粗估51.4小时，含启动/保存约52–55小时。仅第二阶段每5000更新及final保存，keep2/无完整state，warmup与joint输出分开。
- 新增两个Clean继承配置和独立Slurm脚本，复用原核心实现，原文件/实验输出保留。

目标代码：/home/mingfeihangroup/xiaoming/projects/OpenWAM/.experiments/maniskill_foundation_clean_5epochs_20261109。目标提交证据：transfers/maniskill_foundation_clean_5epochs_20261109/submission.json与validation.log。本地证据：outputs/transfers/maniskill_foundation_clean_5epochs_20261109。

调度处理须记录实际队列/条件判断及最终jobid；不能保证未来调度顺位，不使用管理员权限提升优先级，不停止其他作业。首次GPU更新与最终评测待验。

## 提交与替换结果

新作业1326656，mhan0035；本地与目标实际Hydra compose/Foundation model merge、实际ManiSkillArchiveDataset读取验证通过：4000条、666880 padded窗口、全部Clean/train、两阶段Guide/PatchWAM开启、bs32×4×acc2。

提交后再次查询：新1326656是mhan0035唯一PENDING作业，旧1326551仍RUNNING在gnode06且资源相同；保存queue/job详情后，仅scancel1326551。旧作业进入COMPLETING，新作业继续等待资源释放。未停止1320628/1320986/1326397或其他用户作业；旧训练日志和输出保留，不重用其权重，确保训练样本仅Clean。目标switch_before.json、old_cancel_requested.json留证。队列瞬时首位不是管理员预留，最终启动必须另查RUNNING和日志。

独立输出：/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_sidecar/foundation_clean_grounded_warmup1k_joint5ep_job1326656；warmup/runs和joint/runs分开。项目根日志slurm-openwam-ms-clean-guide5ep-1326656.out/.err。

启动确认：1326656已在gnode06进入RUNNING，Stage1日志明确Foundation＋新Sidecar/1000 optimizer updates/WAM更新延迟/Guide enabled；目前处于启动加载，首次optimizer更新待验。

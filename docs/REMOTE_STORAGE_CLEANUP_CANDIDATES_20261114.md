# SSH远端存储清理候选（2026-11-14）

仅列候选，未执行删除。目标是xiaoming的A100 SSH服务器，不包含H100共享目录。检查时间约UTC15:12。用户自行选择删除；以下大小为du显示值，硬链接不能直接相加计算实际释放量。

## 必须保留：新任务1339462

- `/home/mingfeihangroup/xiaoming/projects/OpenWAM/checkpoints/maniskill_foundation_clean_warmup1k/`：1K预热权重及config/tokenizer/norm/contract。权重与本地SHA一致：`c446aa6aef34ed4bbaa8cc6522ae5b9df8a03568e04e587391dde63347c51fef`。已从远端现有相同权重固定硬链接，无需重新上传。
- `/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/`：第二组baseline的Foundation154000源。
- `/home/mingfeihangroup/xiaoming/projects/OpenWAM/.experiments/maniskill_baseline_foundation_1epoch_20261114/`：原Slurm存储batch仍通过此入口分派新实验，目录名旧不代表可删。
- `/home/mingfeihangroup/xiaoming/projects/OpenWAM/.experiments/maniskill_clean_pair_20261114/`：新两组实际冻结代码。
- `/home/mingfeihangroup/xiaoming/projects/OpenWAM/datasets/maniskill_train16k_rgb_only_20261107/`：Clean4000清单引用该训练数据。
- 正在运行的three_task_init_ablation_job1334951、Pi05 ManiSkill权重/state，以及被时限中断但未导出恢复点的pull_push_midtrain_1epoch_job1335509，均不列为可删。

1339462维持原ID、48小时、mhan0035/4GPU及排队身份；当前PENDING(Resources)。先Clean4000 Guide+PatchWAM 2epoch，再独立Foundation ColorJitter baseline 2epoch，各5210更新。已部署及CPU检查通过，GPU首步尚待分配。

## 已回传的Pi05 Piper导出副本：可清理候选

每个约12G，总显示约35G；本地5000、10000、10973各自全文件SHA和CPU参数/tokenizer/norm恢复验证通过。

```text
/home/mingfeihangroup/xiaoming/projects/openpi/setup_reports/exports/pi05_piper_job1335509_step5000
/home/mingfeihangroup/xiaoming/projects/openpi/setup_reports/exports/pi05_piper_job1335509_step10000
/home/mingfeihangroup/xiaoming/projects/openpi/setup_reports/exports/pi05_piper_job1335509_step10973
```

本地对应 `/remote-home/jinminghao/OpenWAM/outputs/1113-pi05-piper/{5000,10000,10973}/`。10973导出params可能与训练目录硬链接，单删导出不一定释放这12G；不要因此删除正在跑的Pi05 ManiSkill目录或官方pi05_base。

## OpenWAM transfers现有内容

`/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/`当前约48G。其中最大的是：

| 相对目录 | 大小 | 处理条件 |
|---|---:|---|
| `1114-piper-sidecar-guide-1epoch/` | 47G | UTC15:16:54确认10976及10000均已回传全SHA、10000 header140个Sidecar参数及共享eval配套检查通过，现可清理整目录 |
| `1110-robotwin-grounding-gradient-recovery/` | 557M | 旧导出配套日志/清单，本地15K/20K/21480均有完整传输记录，可清理候选 |
| `1112-maniskill-2epoch-guide/` | 193M | 原导出大权重已被清理，剩配套文件；本地30000、41744、unused_clean_warmup1k已回传，可清理候选；新任务用专用checkpoints路径 |
| `piper_baseline_rgb_train_20261110/` | 5.1M | 数据转换/部署记录，保留也几乎不占空间；本次不建议为几MB删审计证据 |
| 其余部署目录 | 各小于1M | 多为脚本、清单、预检/安装记录，无大权重；不是空间主要来源 |

可清理的两个旧导出路径：

```text
/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/1110-robotwin-grounding-gradient-recovery
/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/1112-maniskill-2epoch-guide
```

补传完成后新增可清理：

```text
/home/mingfeihangroup/xiaoming/projects/OpenWAM/transfers/1114-piper-sidecar-guide-1epoch
/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/piper_sidecar/midtrain56892_guide_1epoch_job1331386/runs/2026-11-13_16-01-00/checkpoint_step_10000.safetensors
```

1114导出中的最终10976只有一个链接，约23.2GiB；10000仍与上列源文件硬链接，须删两处才释放另外约23.2GiB。两份及tokenizer/norm/训练日志均保存在本地`outputs/1114-piper-sidecar-guide-1epoch/`，补传证明为`transfer/step10000/verification_summary.json`。

不要直接删除整个transfers目录；保留当前补传源及新部署审计更容易追溯。曾有103G的已完成Piper optimizer state在本次du中已不再显示，不重复把旧数字计入可释放空间。

## 其他尚不能确认已备份的权重

已完成的Robotwin梯度修复Guide实验，以下两份在本地`outputs/1110-robotwin-grounding-gradient-recovery/`均有同名权重及17文件完整SHA传输记录，也是清理候选：

```text
/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628/runs/2026-11-07_17-38-56/checkpoint_step_20000.safetensors
/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/sidecar/grounded_gasfix_warmstart_job1320628/runs/2026-11-07_17-38-56/checkpoint_step_21480.safetensors
```

两份各约23.2GiB，当前各只有一个硬链接，不是当前运行训练的初始化源。20000本次源端重算SHA亦与本地传输清单一致；21480原完成记录SHA为`1f915c23ffaa0acc4dc30cb7c4f9e312e68a638d463a0b340ae03243d7701027`。

`outputs/sidecar/aloha50_isolated2k_20261021T082433Z/.../checkpoint_step_40000.safetensors`、`checkpoint_step_42960.safetensors`，以及`grounded_read_job1310504/warmup/.../checkpoint_step_2000.safetensors`仍在远端。本次未完成这些文件的本地逐SHA对照，不能仅据实验已结束建议删除。

本报告不修改任务、训练、数据或任何删除动作；CPU/传输验证不代表闭环评估或GPU启动通过。

## 2026-11-15 18:30 CST：当前正式GPFS配额核对

使用`/usr/lpp/mmfs/bin/mmlsquota -u xiaoming --block-size G`实际回读：gpfs/home USR已用677G，soft quota1024G、hard limit1024G、in_doubt0，约66.1%，余347G；文件319362/300000000，未超限。全home的`du -s -B1`（跨目录硬链接只计一次）726803466240bytes=676.888GiB，与quota一致。`df`是整个共享文件系统，不能当本用户1T配额。

当前projects/OpenWAM目录du约484G、openpi90G；OpenWAM outputs243G，其中ManiSkill输出127G。子树独立du可能重计跨树硬链接，不将这些数字直接相加。旧pull/push恢复用accel_state_step_4000仍103G，后续1331386需要完整state，必须保留。当前还有约347G额度，尚未接近1T，但保存新全state+权重有约100–130G峰值。未删除任何文件；旧候选清单为历史快照，不保证其中每条路径仍存在。
